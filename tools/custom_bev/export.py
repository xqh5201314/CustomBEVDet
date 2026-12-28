"""Export the single-frame CustomBEVDet models, preserving this repo's pool plugin."""
import argparse
import json
from pathlib import Path

import mmcv
import torch
from torch import nn
from mmdet3d.models import build_detector

from custom_bev.model import detector_config
from custom_bev.occ_metrics import THREE_CLASSES
from custom_bev.taxonomy import SEMANTIC_CLASSES


RANKS = ['ranks_depth', 'ranks_feat', 'ranks_bev', 'interval_starts', 'interval_lengths']
HEADS = ['reg', 'height', 'dim', 'rot', 'vel', 'heatmap']


class ConvName(torch.autograd.Function):
    """Temporary marker, removed by portable.py after Conv/BN folding."""
    @staticmethod
    def forward(ctx, x, name):
        return x

    @staticmethod
    def symbolic(g, x, name):
        return g.op('custom::ConvName', x, module_s=name).setType(x.type())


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
        observe = getattr(self, 'observe', None)
        model = self.model
        image_features = model.img_neck(model.img_backbone(img))[0]
        view = model.view
        x = view.depth_net(image_features)
        depth_logits = x[:, :view.bins]
        depth = depth_logits.softmax(1)
        context_nchw = x[:, view.bins:view.depth_net.out_channels]
        context = context_nchw.permute(0, 2, 3, 1).contiguous()
        bev = Pool.apply(depth, context, rd, rf, rb, starts, lengths, view.ny, view.nx)
        if observe is not None:
            observe('Slice', depth_logits)
            observe('Softmax', depth)
            observe('Slice', context_nchw)
            observe('Transpose', context)
            observe('bev_pool_v2', bev)
        bev = bev.reshape(1, view.ny, view.nx, view.depth_net.out_channels - view.bins)
        bev_nchw = bev.permute(0, 3, 1, 2).contiguous()
        if observe is not None:
            observe('Reshape', bev)
            observe('Transpose', bev_nchw)
        encoded = model.bev_encoder(bev_nchw)
        if self.task == 'occ':
            logits = model.voxel_logits(encoded)
            result = logits.sigmoid() if model.channels == 1 else logits.softmax(1)
            if observe is not None:
                if model.channels != 1:
                    observe('Reshape', logits)
                observe('Sigmoid' if model.channels == 1 else 'Softmax', result)
            return result
        outputs = model.pts_bbox_head([encoded])[0][0]
        return tuple(outputs[name] for name in HEADS)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--name-convs', action='store_true')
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
    if args.name_convs:
        for name, layer in model.named_modules():
            if isinstance(layer, nn.Conv2d):
                layer.register_forward_pre_hook(
                    lambda layer, inputs, tag=name: (ConvName.apply(inputs[0], tag),))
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
                coordinate_frame=cfg.get('coordinate_frame', 'lidar'),
                input_size=cfg.input_size, pc_range=cfg.pc_range, step=cfg.bev_step,
                dims=[model.view.nx, model.view.ny, cfg.z_bins],
                depth=cfg.depth, bins=model.view.bins, output_names=names,
                supervised=state['supervised'])
    if cfg.get('supervision_cameras'):
        info['supervision_cameras'] = cfg.supervision_cameras
    if 'selection' in state:
        info['selection'] = state['selection']
    if task == 'det':
        test = params.test_cfg.pts
        if test.nms_type != 'circle' or len(params.pts_bbox_head.tasks) != 1:
            raise ValueError('The reference decoder requires one task and circle NMS')
        info.update(single_class=cfg.single_class,
                    threshold=cfg.score_threshold, topk=params.pts_bbox_head.bbox_coder.max_num,
                    max_boxes=test.post_max_size, nms_distance_squared=test.min_radius[0])
    elif model.channels == 18:
        if tuple(cfg.occ_classes) != SEMANTIC_CLASSES:
            raise ValueError('Inconsistent semantic class order')
        info.update(occ_mode='semantic', occ_classes=list(SEMANTIC_CLASSES), occ_mask=cfg.occ_mask,
                    layout='BCZYX', free_id=17)
    elif model.channels == 3:
        info.update(occ_mode='three', occ_classes=list(THREE_CLASSES), layout='BCZYX')
    else:
        info.update(occ_mode='binary', threshold=.5, layout='BZYX')
    (args.output / 'model.json').write_text(json.dumps(info, indent=2) + '\n')
    print(task, 'epoch', state['epoch'], '->', args.output)


if __name__ == '__main__':
    main()
