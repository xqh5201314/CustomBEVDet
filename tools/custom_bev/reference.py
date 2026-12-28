"""Capture Python model inputs, raw heads and normal MMDet3D predictions."""
import argparse
import json
import os
from pathlib import Path

import cv2
import mmcv
import numpy as np
import torch
from mmdet3d.models import build_detector

from custom_bev.views import view_options
from custom_bev.dataset import LidarFrameDataset, collate, public_boxes, to_device
from custom_bev.model import configure_occ_inference, detector_config
from custom_bev.occupancy import RayOccupancyDataset
from custom_bev.semantic_dataset import SemanticOccupancyDataset
from custom_bev.taxonomy import SEMANTIC_CLASSES


def sorted_ranks(view, batch):
    valid, cells = view.indices(batch['intrinsics'], batch['cam2lidar'])
    rd = torch.nonzero(valid.flatten(), as_tuple=True)[0].cpu().numpy()
    rb = cells.cpu().numpy()
    _, d, pixels = valid.shape
    rf = (rd // (d * pixels)) * pixels + rd % pixels
    order = np.argsort(rb, kind='stable')
    starts = np.r_[0, np.nonzero(np.diff(rb[order]))[0] + 1]
    lengths = np.diff(np.r_[starts, len(rd)])
    return dict(ranks_depth=rd[order].astype('i4'), ranks_feat=rf[order].astype('i4'),
                ranks_bev=rb[order].astype('i4'), interval_starts=starts.astype('i4'),
                interval_lengths=lengths.astype('i4'))


@torch.no_grad()
def capture(task, args):
    directory = args.build / task
    meta = json.loads((directory / 'model.json').read_text())
    output = directory / 'torch'
    output.mkdir(exist_ok=True)
    s = torch.load(str(args.study / task / args.weights), map_location='cpu')
    cfg = mmcv.Config(s['config'])
    if task == 'occ' and cfg.get('occ_mode') in ('three', 'semantic'):
        configure_occ_inference()
    if (s['cameras'] != meta['cameras'] or cfg.classes != meta['classes']
            or cfg.get('supervision_cameras') != meta.get('supervision_cameras')
            or s['epoch'] != meta['epoch'] or cfg.task != task):
        raise ValueError('Check model, class list and camera order')
    model = build_detector(detector_config(cfg))
    model.load_state_dict(s['state_dict'], strict=True)
    model.eval().to(args.device)
    dataset = dict(root=args.data, split=args.split, classes=cfg.classes,
                   cameras=s['cameras'], input_size=cfg.input_size, pc_range=cfg.pc_range,
                   max_objs=cfg.max_objs, single_class=cfg.single_class, inference=not args.labels,
                   **view_options(cfg))
    heads = {}
    if task == 'occ':
        if meta.get('occ_mode', 'binary') != cfg.get('occ_mode', 'binary'):
            raise ValueError('Different OCC modes in model.json and checkpoint')
        if cfg.get('occ_mode') == 'semantic':
            if (tuple(meta['occ_classes']) != SEMANTIC_CLASSES or meta['occ_mask'] != cfg.occ_mask
                    or tuple(cfg.occ_classes) != SEMANTIC_CLASSES):
                raise ValueError('Different semantic class order or mask')
            ds = SemanticOccupancyDataset(bev_step=cfg.bev_step, z_bins=cfg.z_bins,
                                          occ_mask=cfg.occ_mask, lidar_dim=args.lidar_dim, **dataset)
        else:
            ds = RayOccupancyDataset(bev_step=cfg.bev_step, z_bins=cfg.z_bins,
                                     occ_mode=cfg.get('occ_mode', 'binary'),
                                     sensor_height=cfg.get('sensor_height'),
                                     ground_tolerance=cfg.get('ground_tolerance', .18),
                                     lidar_dim=args.lidar_dim, **dataset)
    else:
        ds = LidarFrameDataset(**dataset)

        def capture_heads(module, inputs, outputs):
            for name in meta['output_names']:
                heads[name] = outputs[0][0][name].detach().cpu().numpy().copy()

        model.pts_bbox_head.register_forward_hook(capture_heads)
    if not len(ds):
        raise ValueError('Empty split')
    if (ds.coordinate_frame != cfg.get('coordinate_frame', 'lidar')
            or ds.coordinate_frame != meta.get('coordinate_frame', 'lidar')):
        raise ValueError('Checkpoint, export and dataset must use the same grid frame')
    for i, (frame, _, gt, labels) in enumerate(ds.records):
        item = ds[i]
        # Labels are used exclusively for scoring, never as inference inputs.
        keys = ('img', 'intrinsics', 'cam2lidar', 'img_metas')
        batch = to_device(collate([{k: item[k] for k in keys}]), args.device)
        inputs = sorted_ranks(model.view, batch)
        inputs['img'] = item['img'].numpy()
        results = model(return_loss=False, **batch)
        if task == 'occ':
            outputs = dict(probability=results.cpu().numpy())
            if args.labels:
                outputs['target'] = item['occ'].numpy()
        else:
            detections = results[0]
            boxes = public_boxes(detections['boxes_3d'])
            pred = np.column_stack((detections['labels_3d'].cpu().numpy(),
                                    detections['scores_3d'].cpu().numpy(), boxes))
            outputs = dict(heads, boxes=pred)
            if args.labels:
                outputs.update(gt=gt, labels=labels)
        np.savez(str(output / f'{i}.npz'), timestamp=frame['timestamp'], **inputs, **outputs)
    (output / 'count.txt').write_text(str(len(ds)))
    print(f'{task}: {len(ds)} reference frames (FP32, TF32 off)')


if __name__ == '__main__':
    # Set the cuBLAS option before CUDA initialization in a combined det + OCC run.
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    p = argparse.ArgumentParser()
    p.add_argument('build', type=Path)
    p.add_argument('study', type=Path)
    p.add_argument('data', type=Path)
    p.add_argument('split')
    p.add_argument('--weights', default='best.pth')
    p.add_argument('--device', default='cuda')
    p.add_argument('--labels', action='store_true')
    p.add_argument('--lidar-dim', type=int, default=5)
    p.add_argument('--tasks', choices=['det','occ'], nargs='+', default=['det','occ'])
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    for task in args.tasks:
        capture(task, args)
