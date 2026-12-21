"""Command line for the JSON dataset, training, evaluation and inference."""
import argparse
import random
from pathlib import Path

import cv2
import mmcv
import mmdet
import mmdet3d
import numpy as np
import torch
from mmdet3d.datasets import build_dataset

from .geometry import write_json
from .train import train


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['check', 'train', 'eval', 'predict'])
    p.add_argument('--config', default='configs/bevdet_r50.py')
    p.add_argument('--data', type=Path, default=Path('data/mini'))
    p.add_argument('--work-dir', type=Path)
    p.add_argument('--task', choices=['det', 'occ'], default='det',
                   help='det: 3D boxes, occ: binary occupancy supervised by LiDAR')

    p.add_argument('--device', choices=['cpu', 'cuda', 'auto'], default='auto')
    p.add_argument('--epochs', type=int)
    p.add_argument('--record-val', action='store_true',
                   help='save decoded predictions and validation metrics after each epoch')
    p.add_argument('--batch-size', type=int)
    p.add_argument('--workers', type=int)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--checkpoint', type=Path, help='eval/predict weights, defaults to WORK_DIR/latest.pth')
    p.add_argument('--resume', type=Path, help='continue training to --epochs total epochs')
    p.add_argument('--from-scratch', action='store_true')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--classes', nargs='+', help='ordered list of categories in labels')
    group.add_argument('--single-class', action='store_true', help='all objects -> obstacle')
    p.add_argument('--score-threshold', type=float)
    p.add_argument('--split', choices=['all', 'train', 'val', 'test'],
                   help='eval defaults to val, check/predict default to all')
    p.add_argument('--index', type=int, default=0, help='frame to preview in selected split')
    p.add_argument('--lidar-dim', type=int, default=5, help='float32 columns in optional .bin')
    args = p.parse_args()
    if args.work_dir is None:
        args.work_dir = Path('work_dirs/occ' if args.task == 'occ' else 'work_dirs/mini')
    if args.command == 'train' and args.checkpoint:
        p.error('Use --resume for training')
    if args.command != 'train' and args.resume:
        p.error('--resume is for train only')
    return args


def configured(args):
    checkpoint = None
    path = args.resume
    if args.command in ('eval', 'predict'):
        path = args.checkpoint or args.work_dir / 'latest.pth'
    if path:
        print(f'Loading {path}')
        checkpoint = torch.load(str(path), map_location='cpu')
        cfg = mmcv.Config(checkpoint['config'])
        if cfg.get('task', 'det') != args.task:
            raise ValueError('Set --task to match the checkpoint')
        if ((args.classes and args.classes != cfg.classes)
                or (args.single_class and not cfg.single_class)):
            raise ValueError('Class order must match checkpoint')
    else:
        cfg = mmcv.Config.fromfile(args.config)
        cfg.task = args.task
        cfg.single_class = args.single_class
        if args.classes:
            cfg.classes = args.classes
        if args.single_class:
            cfg.classes = ['obstacle']
        if args.from_scratch:
            cfg.frozen_stages = -1
            cfg.backbone_weights = None
    for name in ('epochs', 'batch_size', 'workers', 'score_threshold'):
        if getattr(args, name) is not None:
            cfg[name] = getattr(args, name)
    if not cfg.classes or len(set(cfg.classes)) != len(cfg.classes):
        raise ValueError('Specify unique categories')
    if min(cfg.batch_size, cfg.epochs) < 1 or cfg.workers < 0 or not 0 <= cfg.score_threshold <= 1:
        raise ValueError('Invalid batch-size, epochs, workers or score-threshold')
    return cfg, checkpoint


def main():
    args = arguments()
    cv2.setNumThreads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if mmdet3d.__version__ != '0.17.1':
        raise RuntimeError('This adapter targets mmdet3d 0.17.1 box conventions. Use bash run.sh.')
    cfg, state = configured(args)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu')
                          if args.device == 'auto' else args.device)
    print(f'torch={torch.__version__} mmcv={mmcv.__version__} mmdet={mmdet.__version__} '
          f'mmdet3d={mmdet3d.__version__} device={device}')
    if device.type == 'cuda':
        print(torch.cuda.get_device_name())
    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    camera_order = state['cameras'] if state else None

    def dataset(split, cameras=camera_order):
        extra = dict(type='LidarFrameDataset')
        if args.task == 'occ':
            from .occupancy import RayOccupancyDataset
            extra = dict(type=RayOccupancyDataset, z_bins=cfg.z_bins,
                         lidar_dim=args.lidar_dim, bev_step=cfg.bev_step)
        ds = build_dataset(dict(**extra, root=args.data, split=split,
                                classes=cfg.classes, single_class=cfg.single_class,
                                cameras=cameras, pc_range=cfg.pc_range, max_objs=cfg.max_objs,
                                input_size=cfg.input_size, inference=args.command == 'predict'))
        print(f'{split}: {dict(ds.stats)} {dict(ds.categories)}')
        return ds

    if args.command == 'train':
        train_set = dataset('train')
        val_set = dataset('val', train_set.cameras)
        if args.record_val and not len(val_set):
            raise ValueError('--record-val requires a nonempty validation split')
        cfg.record_val = args.record_val
        write_json(work / 'settings.json', dict(config=dict(cfg), cameras=train_set.cameras,
                   seed=args.seed, data=str(args.data.resolve()),
                   train=dict(train_set.stats), val=dict(val_set.stats)))
        train(cfg, train_set, val_set, work, device, state)
    else:
        split = args.split or ('val' if args.command == 'eval' else 'all')
        ds = dataset(split)
        if not 0 <= args.index < len(ds):
            raise ValueError(f'No --index {args.index} in split {split} ({len(ds)} frames)')
        if args.task == 'occ':
            from .occupancy import check_occupancy, evaluate_occupancy
            if args.command == 'check':
                check_occupancy(ds, args)
            else:
                evaluate_occupancy(ds, cfg, args, device, state)
        elif args.command == 'check':
            from .preview import check
            check(ds, cfg, args)
        else:
            from .evaluate import evaluate
            evaluate(ds, cfg, args, device, state)


if __name__ == '__main__':
    main()
