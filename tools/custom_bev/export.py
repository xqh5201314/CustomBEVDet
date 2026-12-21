"""Export the single-frame CustomBEVDet models, preserving this repo's pool plugin."""
import argparse
import json
from pathlib import Path

import mmcv
import torch
from torch import nn
from mmdet3d.models import build_detector

from custom_bev.model import detector_config


RANKS = ['ranks_depth', 'ranks_feat', 'ranks_bev', 'interval_starts', 'interval_lengths']
HEADS = ['reg', 'height', 'dim', 'rot', 'vel', 'heatmap']


class Pool(torch.autograd.Function):
    """The TRT plugin consumes sorted depth/pixel/cell indices. Batch is one."""
    @staticmethod
    def forward(ctx, depth, feat, rd, rf, rb, starts, lengths, ny, nx):
        channels = feat.size(-1)
        values = depth.reshape(-1)[rd.long(), None] * feat.reshape(-1, channels)[rf.long()]
        out = feat.new_zeros((ny * nx, channels))
        return out.index_add_(0, rb.long(), values).view(1, ny, nx, channels)

    @staticmethod
    def symbolic(g, depth, feat, rd, rf, rb, starts, lengths, ny, nx):
        return g.op('custom::bev_pool_v2', depth, feat, rd, rf, rb, starts, lengths,
                    output_height_i=ny, output_width_i=nx, output_z_i=1)


class Graph(nn.Module):
    def __init__(self, model, task):
        super().__init__()
        self.model = model
        self.task = task

    def forward(self, img, rd, rf, rb, starts, lengths):
        model = self.model
        image_features = model.img_neck(model.img_backbone(img))[0]
        view = model.view
        x = view.depth_net(image_features)
        depth = x[:, :view.bins].softmax(1)
        context = x[:, view.bins:view.depth_net.out_channels].permute(0, 2, 3, 1).contiguous()
        bev = Pool.apply(depth, context, rd, rf, rb, starts, lengths, view.ny, view.nx)
        bev = bev.reshape(1, view.ny, view.nx, view.depth_net.out_channels - view.bins)
        encoded = model.bev_encoder(bev.permute(0, 3, 1, 2).contiguous())
        if self.task == 'occ':
            return model.voxel_head(encoded).sigmoid()
        outputs = model.pts_bbox_head([encoded])[0][0]
        return tuple(outputs[name] for name in HEADS)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    state = torch.load(str(args.checkpoint), map_location='cpu')
    cfg = mmcv.Config(state['config'])
    task = cfg.get('task', 'det')
    if task not in ('det', 'occ'):
        raise ValueError(task)
    params = detector_config(cfg)
    model = build_detector(params)
    model.load_state_dict(state['state_dict'], strict=True)
    graph = Graph(model, task).eval()
    cameras = state['cameras']
    if not cameras or len(set(cameras)) != len(cameras):
        raise ValueError('Expected a nonempty ordered list of distinct cameras')
    img = torch.zeros(len(cameras), 3, *cfg.input_size)
    indices = [torch.arange(4, dtype=torch.int32) for _ in range(4)]
    indices.append(torch.ones(4, dtype=torch.int32))
    args.output.mkdir(parents=True, exist_ok=True)
    names = HEADS if task == 'det' else ['probability']
    # Preserve torch.linspace rounding at the frustum boundaries, independently
    # of camera calibration. These are model constants, not per-frame ranks.
    model.view.frustum.contiguous().numpy().tofile(str(args.output / 'frustum.f32'))
    torch.onnx.export(graph, (img, *indices), str(args.output / 'trace.onnx'),
                      input_names=['img'] + RANKS, output_names=names,
                      dynamic_axes={k: {0: 'points' if i < 3 else 'cells'}
                                    for i, k in enumerate(RANKS)},
                      opset_version=13, custom_opsets={'custom': 1})
    info = dict(task=task, epoch=state['epoch'], cameras=cameras, classes=cfg.classes,
                input_size=cfg.input_size, pc_range=cfg.pc_range, step=cfg.bev_step,
                dims=[model.view.nx, model.view.ny, cfg.z_bins],
                depth=cfg.depth, bins=model.view.bins, output_names=names,
                supervised=state['supervised'])
    if task == 'det':
        test = params.test_cfg.pts
        if test.nms_type != 'circle' or len(params.pts_bbox_head.tasks) != 1:
            raise ValueError('The reference decoder requires one task and circle NMS')
        info.update(single_class=cfg.single_class,
                    threshold=cfg.score_threshold, topk=params.pts_bbox_head.bbox_coder.max_num,
                    max_boxes=test.post_max_size, nms_distance_squared=test.min_radius[0])
    else:
        info['threshold'] = 0.5
    (args.output / 'model.json').write_text(json.dumps(info, indent=2) + '\n')
    print(task, 'epoch', state['epoch'], '->', args.output)


if __name__ == '__main__':
    main()
