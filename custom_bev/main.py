"""Command line for the JSON dataset, training, evaluation and inference."""
import argparse
import os
import random
from pathlib import Path

import cv2
import mmcv
import mmdet
import mmdet3d
import numpy as np
import torch
from mmdet3d.datasets import build_dataset

from . import strategy
from .views import camera_names, view_options
from .augmentation import select_profile
from .geometry import write_json
from .resume import (resume_defaults, validate_resume_checkpoint, validate_resume_config,
                     verify_data)
from .train import train


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['check', 'train', 'eval', 'predict'])
    p.add_argument('--cameras', nargs='+', help='ordered subset of camera names in frames.json')
    p.add_argument('--supervision-cameras', nargs='+',
                   help='restrict GT, depth and scoring to these input views (default: selected views)')
    p.add_argument('--config', help='new run configuration, default configs/bevdet_r50.py')
    p.add_argument('--data', type=Path, help='default data/mini or saved training data on resume')
    p.add_argument('--work-dir', type=Path)
    p.add_argument('--task', choices=['det', 'occ'],
                   help='det (default) or occ, inferred from --resume')
    p.add_argument('--occ-mode', choices=['binary', 'three', 'semantic'],
                   help='binary (default), three, or 18-class semantic. Auto from checkpoint')
    p.add_argument('--occ-mask', choices=['camera', 'lidar', 'current', 'all'],
                   help='supervised voxels for semantic OCC, default camera')
    p.add_argument('--sensor-height', type=float, help='LiDAR height above ground in metres')
    p.add_argument('--ground-tolerance', type=float, help='ground fit tolerance in metres')

    p.add_argument('--device', choices=['cpu', 'cuda', 'auto'], default='auto')
    p.add_argument('--epochs', type=int)
    p.add_argument('--record-val', action='store_true',
                   help='save decoded predictions and validation metrics after each epoch')
    p.add_argument('--batch-size', type=int)
    p.add_argument('--workers', type=int)
    p.add_argument('--seed', type=int, help='default 42 or the original seed on resume')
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
    p.add_argument('--lidar-dim', type=int, help='float32 columns in optional .bin (default 5)')
    p.add_argument('--training-preview', action='store_true', help='check train-time inputs and labels')
    p.add_argument('--aug-profile', help='bevdet, bevdepth, flashocc, surroundocc or legacy')
    p.add_argument('--no-augment', action='store_true', help='disable image and BEV augmentation')
    p.add_argument('--no-image-aug', action='store_true')
    p.add_argument('--no-bev-aug', action='store_true')
    p.add_argument('--depth-weight', type=float, help='camera depth loss coefficient, 0 to disable')
    p.add_argument('--occ-sweeps', type=int, help='maximum number of past scans per training frame')
    p.add_argument('--no-occ-fill', action='store_true', help='disable local surface gap filling')
    training = strategy.add_arguments(p)
    args = p.parse_args()
    if args.command != 'train' and any(getattr(args, option.dest) is not None
                                       for option in training._group_actions):
        p.error('Training strategy options require train')
    if args.training_preview and (args.command != 'check' or args.split not in (None, 'train')):
        p.error('--training-preview requires check on the train split')
    if (args.command != 'train' and not args.training_preview and
            (args.aug_profile or args.no_augment or args.no_image_aug or args.no_bev_aug or args.no_occ_fill
             or args.depth_weight is not None or args.occ_sweeps is not None)):
        p.error('Training options require train or check --training-preview')
    if args.command == 'train' and args.checkpoint:
        p.error('Use --resume for training')
    if args.command != 'train' and args.resume:
        p.error('--resume is for train only')
    if args.resume and (args.config or args.from_scratch):
        p.error('--resume uses saved weights and configuration. Omit --config and --from-scratch')
    args.config = args.config or 'configs/bevdet_r50.py'
    if not args.resume:
        args.task = args.task or 'det'
        args.data = args.data or Path('data/mini')
    return args


def default_work(task, mode):
    if task == 'det':
        return Path('work_dirs/mini')
    if mode == 'semantic':
        return Path('work_dirs/occ18/occ')
    return Path('work_dirs/occ3/occ' if mode == 'three' else 'work_dirs/occ')


def configured(args):
    checkpoint = None
    path = args.resume
    if args.command in ('eval', 'predict'):
        path = args.checkpoint or (args.work_dir or default_work(args.task, args.occ_mode)) / 'latest.pth'
    if path:
        print(f'Loading {path}')
        checkpoint = torch.load(str(path), map_location='cpu')
        cfg = mmcv.Config(checkpoint['config'])
        if args.resume:
            args.task = args.task or cfg.get('task', 'det')
            resume_defaults(args, checkpoint)
        if args.task not in ('det', 'occ') or cfg.get('task', 'det') != args.task:
            raise ValueError('Set --task to match the checkpoint')
        cfg.task = args.task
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
    if args.task != 'occ' and (args.occ_mode or args.occ_mask or args.sensor_height is not None
                               or args.ground_tolerance is not None):
        raise ValueError('OCC label options require --task occ')
    if args.task == 'occ':
        mode = cfg.get('occ_mode', 'binary')
        if checkpoint is not None and args.occ_mode and args.occ_mode != mode:
            raise ValueError('OCC mode must match the checkpoint')
        cfg.occ_mode = args.occ_mode or mode
        if cfg.occ_mode in ('three', 'semantic') and args.score_threshold is not None:
            raise ValueError('Categorical OCC uses argmax, remove --score-threshold')
        if cfg.occ_mode == 'semantic':
            from .taxonomy import SEMANTIC_CLASSES
            if args.occ_sweeps is not None or args.no_occ_fill:
                raise ValueError('Set semantic fusion options in prepare-occ')
            if args.classes or args.single_class:
                raise ValueError('Semantic OCC has a fixed 18-class order')
            if tuple(cfg.get('occ_classes', SEMANTIC_CLASSES)) != SEMANTIC_CLASSES:
                raise ValueError('Wrong semantic checkpoint class order')
            cfg.occ_classes = list(SEMANTIC_CLASSES)
            if args.resume and args.occ_mask and args.occ_mask != cfg.get('occ_mask', 'camera'):
                raise ValueError('Cannot change the validation mask on resume')
            cfg.occ_mask = args.occ_mask or cfg.get('occ_mask', 'camera')
        elif args.occ_mask:
            raise ValueError('--occ-mask requires semantic OCC')
        if cfg.occ_mode != 'three' and (args.sensor_height is not None or args.ground_tolerance is not None):
            raise ValueError('Ground settings require --occ-mode three')
        for key in ('sensor_height', 'ground_tolerance'):
            value = getattr(args, key)
            if value is not None:
                if checkpoint is not None and cfg.get(key) != value:
                    raise ValueError(f'{key} must match the checkpoint for comparable labels')
                cfg[key] = value
    for key in ('cameras', 'supervision_cameras'):
        requested = getattr(args, key, None)
        if requested is not None:
            if checkpoint is not None and requested != cfg.get(key):
                raise ValueError(f'{key} must match the checkpoint')
            cfg[key] = camera_names(requested)
    if cfg.get('cameras') is not None:
        cfg.cameras = camera_names(cfg.cameras)
        cfg.supervision_cameras = camera_names(cfg.get('supervision_cameras', cfg.cameras))
        if checkpoint is not None and cfg.cameras != list(checkpoint['cameras']):
            raise ValueError('Input camera order differs from the checkpoint')
    args.work_dir = args.work_dir or default_work(args.task, cfg.get('occ_mode'))
    for name in ('epochs', 'batch_size', 'workers', 'score_threshold', 'depth_weight',
                 'occ_sweeps', 'lidar_dim'):
        if getattr(args, name) is not None:
            cfg[name] = getattr(args, name)
    args.lidar_dim = cfg.get('lidar_dim', 5)
    if args.seed is None:
        args.seed = cfg.get('seed', 42)
    if type(args.seed) is not int or not 0 <= args.seed < 2**32:
        raise ValueError('--seed must be an integer in [0, 2**32)')
    if args.command == 'train' or args.training_preview:
        change_profile = args.aug_profile and args.aug_profile != cfg.get('aug_profile')
        if checkpoint is None or (change_profile and 'data_fingerprint' not in cfg):
            if args.aug_profile and not cfg.get('aug_profiles'):
                cfg.aug_profiles = mmcv.Config.fromfile(args.config).get('aug_profiles', {})
            select_profile(cfg, args.aug_profile)
        elif change_profile:
            raise ValueError('--aug-profile must match the checkpoint on resume')
    if args.no_augment or args.no_image_aug:
        cfg.image_aug = None
        cfg.grid_mask = None
    if args.no_augment or args.no_bev_aug:
        cfg.bev_aug = None
    if args.no_occ_fill:
        cfg.fill_weight = 0.
    if (type(args.lidar_dim) is not int or args.lidar_dim < 3
            or type(cfg.get('occ_sweeps', 0)) is not int or cfg.get('occ_sweeps', 0) < 0
            or not np.isfinite(cfg.get('depth_weight', 0.)) or cfg.get('depth_weight', 0.) < 0):
        raise ValueError('Invalid --lidar-dim, --depth-weight or --occ-sweeps')
    if not cfg.classes or len(set(cfg.classes)) != len(cfg.classes):
        raise ValueError('Specify unique categories')
    if (any(type(value) is not int for value in (cfg.batch_size, cfg.epochs, cfg.workers))
            or min(cfg.batch_size, cfg.epochs) < 1 or cfg.workers < 0
            or not 0 <= cfg.score_threshold <= 1):
        raise ValueError('Invalid batch-size, epochs, workers or score-threshold')
    if args.command == 'train':
        for name, default in dict(lidar_dim=5, depth_weight=0., occ_sweeps=0, fill_weight=0.).items():
            if name not in cfg:
                cfg[name] = default
        if not np.isfinite(cfg.grad_clip) or cfg.grad_clip <= 0:
            raise ValueError('Expected a positive finite grad_clip')
        cfg.seed = args.seed
        cfg.record_val = args.record_val = args.record_val or cfg.get('record_val', False)
        strategy.configure(args, cfg)
        if args.resume:
            validate_resume_config(cfg, checkpoint)
    return cfg, checkpoint


def make_dataset(cfg, root, split, cameras, training=False, inference=False):
    """Share the exact same input selection and target options with offline scoring."""
    extra = dict(type='LidarFrameDataset')
    if cfg.task == 'occ' and cfg.occ_mode == 'semantic':
        from .semantic_dataset import SemanticOccupancyDataset
        extra = dict(type=SemanticOccupancyDataset, z_bins=cfg.z_bins, bev_step=cfg.bev_step,
                     occ_mask=cfg.occ_mask, history_weight=cfg.get('history_weight', .5),
                     mesh_weight=cfg.get('mesh_weight', .25))
    elif cfg.task == 'occ':
        from .occupancy import RayOccupancyDataset
        extra = dict(type=RayOccupancyDataset, z_bins=cfg.z_bins, bev_step=cfg.bev_step,
                     occ_mode=cfg.occ_mode, sensor_height=cfg.get('sensor_height'),
                     ground_tolerance=cfg.get('ground_tolerance', .18),
                     occ_sweeps=cfg.get('occ_sweeps', 0), dense_occ=cfg.get('dense_occ', False),
                     max_age_us=cfg.get('max_age_us', 2000000), ground_radius=cfg.get('ground_radius', 1.6),
                     history_weight=cfg.get('history_weight', .5),
                     fill_weight=cfg.get('fill_weight', 0.))
    return build_dataset(dict(**extra, root=root, split=split,
                            training=training, train_limit=cfg.get('overfit_frames', 0) if training else 0,
                            image_aug=cfg.get('image_aug'),
                            grid_mask=cfg.get('grid_mask'),
                            bev_aug=cfg.get('bev_aug'), lidar_dim=cfg.get('lidar_dim', 5),
                            depth=cfg.depth if cfg.get('depth_weight', 0.) else None,
                            classes=cfg.classes, single_class=cfg.single_class,
                            cameras=cameras, pc_range=cfg.pc_range, max_objs=cfg.max_objs,
                            **view_options(cfg),
                            input_size=cfg.input_size, inference=inference))


def main():
    args = arguments()
    cv2.setNumThreads(1)
    if mmdet3d.__version__ != '0.17.1':
        raise RuntimeError('This adapter targets mmdet3d 0.17.1 box conventions. Use bash run.sh.')
    cfg, state = configured(args)
    if args.resume:
        validate_resume_checkpoint(args, cfg, state)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.task == 'occ' and cfg.occ_mode in ('three', 'semantic'):
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        if args.command in ('eval', 'predict'):
            from .model import configure_occ_inference
            configure_occ_inference()
            if args.batch_size is None:
                cfg.batch_size = 1
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu')
                          if args.device == 'auto' else args.device)
    print(f'torch={torch.__version__} mmcv={mmcv.__version__} mmdet={mmdet.__version__} '
          f'mmdet3d={mmdet3d.__version__} device={device}')
    if device.type == 'cuda':
        print(torch.cuda.get_device_name())
    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    camera_order = state['cameras'] if state else cfg.get('cameras')

    def dataset(split, cameras=camera_order):
        training = split == 'train' and (args.command == 'train' or args.training_preview)
        if training:
            print('Augmentation', cfg.get('aug_profile', 'custom'), 'image', cfg.get('image_aug'),
                  'BEV', cfg.get('bev_aug'), 'GridMask', cfg.get('grid_mask'))
        ds = make_dataset(cfg, args.data, split, cameras, training, args.command == 'predict')
        if len(ds):
            expected = cfg.get('coordinate_frame', 'lidar' if state is not None else ds.coordinate_frame)
            if ds.coordinate_frame != expected:
                raise ValueError(f'Expected {expected} grid, got {ds.coordinate_frame}. Check lidar2ego and config.')
            cfg.coordinate_frame = ds.coordinate_frame
        print(f'{split}: grid={ds.coordinate_frame} {dict(ds.stats)} {dict(ds.categories)}')
        if training and cfg.get('depth_weight', 0.) and not ds.depth:
            if args.depth_weight:
                raise ValueError('Explicit depth supervision requires lidar paths in frames.json')
            print('No LiDAR in train frames. Skipping depth supervision.')
        return ds

    if args.command == 'train':
        train_set = dataset('train')
        val_set = dataset('val', train_set.cameras)
        if args.record_val and not len(val_set):
            raise ValueError('--record-val requires a nonempty validation split')
        verify_data(cfg, state, train_set, val_set)
        print(f'data={cfg.data_root} sha256={cfg.data_fingerprint}')
        write_json(work / 'settings.json', dict(config=dict(cfg), cameras=train_set.cameras,
                   seed=args.seed, data=cfg.data_root,
                   train=dict(train_set.stats), val=dict(val_set.stats)))
        train(cfg, train_set, val_set, work, device, state, stop_after=args.stop_after,
              resume_dir=args.resume.parent if args.resume else None)
    else:
        split = 'train' if args.training_preview else args.split or ('val' if args.command == 'eval' else 'all')
        ds = dataset(split)
        if not 0 <= args.index < len(ds):
            raise ValueError(f'No --index {args.index} in split {split} ({len(ds)} frames)')
        if args.training_preview:
            from .preview import check_training
            check_training(ds, cfg, args)
        elif args.task == 'occ':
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
