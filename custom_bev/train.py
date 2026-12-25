"""Single-device training using MMDetection3D train_step and val_step."""
import json
import logging
import time
from pathlib import Path

import mmcv
import numpy as np
import torch
from mmcv.runner import build_optimizer
from mmdet3d.models import build_detector
from torch import nn
from torch.utils.data import DataLoader

from .dataset import collate, to_device
from .geometry import write_json
from .model import detector_config, validation_precision


def seed_worker(worker_id):
    np.random.seed(torch.initial_seed() % 2**32)


def loader(dataset, cfg, training=False, batch_size=None):
    return DataLoader(dataset, batch_size=batch_size or cfg.batch_size, shuffle=training,
                      collate_fn=collate, num_workers=cfg.workers,
                      persistent_workers=cfg.workers > 0, worker_init_fn=seed_worker)


def init_model(model, cfg):
    mmcv.utils.get_logger('mmcv', log_level=logging.WARNING)
    model.init_weights()
    # In 0.17.1 the subheads live in torch.nn.ModuleList. MMCV's recursive
    # init does not reach their heatmap prior. Initialize final convs explicitly.
    tasks = model.pts_bbox_head.task_heads if model.with_pts_bbox else []
    for task in tasks:
        for key in task.heads:
            last = getattr(task, key)[-1]
            nn.init.normal_(last.weight, std=0.01)
            nn.init.constant_(last.bias, task.init_bias if key == 'heatmap' else 0.)
    path = Path(cfg.backbone_weights).expanduser() if cfg.backbone_weights else None
    if path and path.is_file():
        weights = torch.load(str(path), map_location='cpu')
        state = {k: v for k, v in weights.items() if not k.startswith('fc.')}
        model.img_backbone.load_state_dict(state, strict=True)
        print(f'Loaded ImageNet backbone: {path}')
    elif cfg.frozen_stages >= 0:
        raise FileNotFoundError(f'Backbone weights missing: {path}. Use --from-scratch to train all stages.')
    else:
        print('Training all layers from scratch')


def run_epoch(model, batches, device, cfg, epoch, optimizer=None, recorder=None):
    training = optimizer is not None
    model.train(training)
    sums, count = {}, 0
    with torch.set_grad_enabled(training):
        for i, batch in enumerate(batches, start=1):
            batch = to_device(batch, device)
            if training:
                optimizer.zero_grad(set_to_none=True)
                result = model.train_step(batch, optimizer)
            else:
                result = model.val_step(batch, None)
                if recorder is not None:
                    recorder.update(model, batch)
            loss, values, size = result['loss'], result['log_vars'], result['num_samples']
            if not torch.isfinite(loss):
                raise FloatingPointError(f'epoch={epoch} batch={i} {values}')
            if training:
                loss.backward()
                grad = nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip,
                                                error_if_nonfinite=True)
                optimizer.step()
                if i == 1 or i % 10 == 0 or i == len(batches):
                    detail = ' '.join(f'{k}={v:.4f}' for k, v in values.items())
                    print(f'epoch={epoch} step={i}/{len(batches)} {detail} grad_norm={float(grad):.3f}')
            count += size
            for key, value in values.items():
                sums[key] = sums.get(key, 0.) + value * size
    return {k: v / count for k, v in sums.items()}


def save_weights(work, name, state):
    tmp = work / (name + '.tmp')
    torch.save(state, str(tmp))
    tmp.replace(work / name)


def train(cfg, train_set, val_set, work, device, checkpoint):
    if not len(train_set):
        raise ValueError('No train frames')
    supervised = {}
    if cfg.get('task', 'det') == 'det':
        if not train_set.stats['boxes']:
            raise ValueError('No training boxes inside pc_range. Check labels and units.')
        supervised = {key: train_set.stats['missing_' + key] < train_set.stats['boxes']
                      for key in ('yaw', 'velocity')}
        print(f'Supervision: {supervised}')
    model = build_detector(detector_config(cfg))
    if checkpoint is None:
        init_model(model, cfg)
    else:
        model.load_state_dict(checkpoint['state_dict'])
    model.to(device)
    optimizer = build_optimizer(model, dict(type='AdamW', lr=cfg.lr, weight_decay=1e-4))
    history = []
    if checkpoint is not None:
        if 'optimizer' not in checkpoint:
            raise ValueError('Use latest.pth for --resume. best.pth only includes inference weights.')
        optimizer.load_state_dict(checkpoint['optimizer'])
        history = checkpoint['history']
        if cfg.epochs <= len(history):
            raise ValueError(f'--epochs must exceed {len(history)} to resume')
        if supervised != checkpoint['supervised']:
            raise ValueError('Resume requires the same yaw and velocity supervision')
    train_batches = loader(train_set, cfg, training=True)
    categorical = cfg.get('task') == 'occ' and cfg.get('occ_mode') in ('three','semantic')
    val_batches = loader(val_set, cfg, batch_size=1 if categorical else None) if len(val_set) else None
    if val_batches is None:
        print('No val frames. Training only.')
    print(f'parameters={sum(p.numel() for p in model.parameters()):,} '
          f'trainable={sum(p.numel() for p in model.parameters() if p.requires_grad):,}')
    for epoch in range(len(history) + 1, cfg.epochs + 1):
        start = time.monotonic()
        record = dict(epoch=epoch, train=run_epoch(
            model, train_batches, device, cfg, epoch, optimizer))
        if val_batches is not None:
            recorder = None
            if cfg.get('record_val', False):
                from .record import ValidationRecorder
                recorder = ValidationRecorder(work, epoch, val_set, supervised)
            with validation_precision(categorical):
                record['val'] = run_epoch(model, val_batches, device, cfg, epoch, recorder=recorder)
            if recorder is not None:
                record['metrics'] = recorder.save()
        record['seconds'] = round(time.monotonic() - start, 2)
        if device.type == 'cuda':
            record['peak_allocated_mib'] = round(torch.cuda.max_memory_allocated() / 2**20)
        history.append(record)
        print(json.dumps(record, allow_nan=False))
        state = dict(epoch=epoch, config=dict(cfg), cameras=train_set.cameras,
                     supervised=supervised, history=history, state_dict=model.state_dict(),
                     optimizer=optimizer.state_dict())
        if val_batches is not None and record['val']['loss'] == min(
                r['val']['loss'] for r in history if 'val' in r):
            save_weights(work, 'best.pth', {k: v for k, v in state.items() if k != 'optimizer'})
            print(f'Saved {work / "best.pth"}')
        miou = record.get('metrics', {}).get('miou')
        if miou is not None and miou == max(
                r['metrics']['miou'] for r in history if r.get('metrics', {}).get('miou') is not None):
            save_weights(work, 'best_miou.pth', {k: v for k, v in state.items() if k != 'optimizer'})
            print(f'Saved {work / "best_miou.pth"}')
        save_weights(work, 'latest.pth', state)
        write_json(work / 'history.json', history)
        print(f'Saved {work / "latest.pth"}')
