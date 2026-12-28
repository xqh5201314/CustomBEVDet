"""Single-device training using MMDetection3D train_step and val_step."""

import json
import logging
import os
import shutil
import tempfile
import time
import warnings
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
from .resume import capture_rng_state, restore_rng_state
from .strategy import learning_rate, metrics_for, selection
from .model import detector_config, validation_precision


def seed_worker(worker_id):
    np.random.seed(torch.initial_seed() % 2**32)


def loader(dataset, cfg, training=False, batch_size=None):
    return DataLoader(
        dataset,
        batch_size=batch_size or cfg.batch_size,
        shuffle=training,
        collate_fn=collate,
        num_workers=cfg.workers,
        persistent_workers=False,
        worker_init_fn=seed_worker,
    )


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
            nn.init.constant_(last.bias, task.init_bias if key == 'heatmap' else 0.0)
    path = Path(cfg.backbone_weights).expanduser() if cfg.backbone_weights else None
    if path and path.is_file():
        weights = torch.load(str(path), map_location='cpu')
        state = {k: v for k, v in weights.items() if not k.startswith('fc.')}
        model.img_backbone.load_state_dict(state, strict=True)
        print(f'Loaded ImageNet backbone: {path}')
    elif cfg.frozen_stages >= 0:
        raise FileNotFoundError(
            f'Backbone weights missing: {path}. Use --from-scratch to train all stages.'
        )
    else:
        print('Training all layers from scratch')


def run_epoch(
    model, batches, device, cfg, epoch, optimizer=None, recorder=None, scaler=None, progress=None
):
    training = optimizer is not None
    model.train(training)
    sums, count = {}, 0
    if training:
        accum = cfg.get('accum_steps', 1)
        total = ((len(batches) + accum - 1) // accum) * cfg.epochs
        progress = progress if progress is not None else dict(updates=0)
        start = progress['updates']
        skipped = 0
        scaler = scaler or torch.cuda.amp.GradScaler(enabled=False)
        amp = scaler.is_enabled()
        optimizer.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(training):
        for i, batch in enumerate(batches, start=1):
            batch = to_device(batch, device)
            if training:
                if (i - 1) % accum == 0:
                    # Weight each micro-batch by its true sample count, including a short tail.
                    window = min(accum * batches.batch_size, len(batches.dataset) - count)
                    lr = learning_rate(cfg, progress['updates'], total)
                    if i == 1:
                        initial_lr = lr
                    for group in optimizer.param_groups:
                        group['lr'] = lr
                with torch.cuda.amp.autocast(enabled=amp):
                    result = model.train_step(batch, optimizer)
            else:
                result = model.val_step(batch, None)
                if recorder is not None:
                    recorder.update(model, batch)
            loss, values, size = result['loss'], result['log_vars'], result['num_samples']
            if not torch.isfinite(loss):
                raise FloatingPointError(f'epoch={epoch} batch={i} {values}')
            if training:
                scaler.scale(loss * (size / window)).backward()
                if i % accum == 0 or i == len(batches):
                    scaler.unscale_(optimizer)
                    grad = nn.utils.clip_grad_norm_(
                        model.parameters(), cfg.grad_clip, error_if_nonfinite=not amp
                    )
                    before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() < before:
                        skipped += 1
                    else:
                        progress['updates'] += 1
                    optimizer.zero_grad(set_to_none=True)
                    if i == accum or i % 10 == 0 or i == len(batches):
                        detail = ' '.join(f'{k}={v:.4f}' for k, v in values.items())
                        print(
                            f'epoch={epoch} step={i}/{len(batches)} lr={lr:.7g} '
                            f'{detail} grad_norm={float(grad):.3f}'
                        )
            count += size
            for key, value in values.items():
                sums[key] = sums.get(key, 0.0) + value * size
    if training:
        progress.update(
            lr_start=initial_lr,
            lr_end=lr,
            epoch_updates=progress['updates'] - start,
            skipped=skipped,
            grad_scale=scaler.get_scale(),
        )
        if progress['epoch_updates'] == 0:
            raise FloatingPointError('AMP skipped all optimizer updates. Check loss and gradients.')
    return {k: v / count for k, v in sums.items()}


def save_weights(work, name, state):
    tmp = work / (name + '.tmp')
    torch.save(state, str(tmp))
    tmp.replace(work / name)


def link_weights(source, target):
    if target.exists() and source.samefile(target):
        return
    with tempfile.TemporaryDirectory(dir=str(target.parent)) as folder:
        link = Path(folder) / target.name
        try:
            os.link(source, link)
        except OSError:
            shutil.copyfile(source, link)
        link.replace(target)


def carry_best(source, work, checkpoint, best, primary):
    """Keep earlier winners available even when resuming into another directory."""
    recover = []
    if source.resolve() != work.resolve() and (source / 'epochs').is_dir():
        for epoch in range(1, checkpoint['epoch'] + 1):
            for suffix in ('.json', '.metrics.json', '.npz'):
                snapshot = source / 'epochs' / (f'{epoch:03d}' + suffix)
                if snapshot.is_file():
                    (work / 'epochs').mkdir(exist_ok=True)
                    shutil.copy2(snapshot, work / 'epochs' / snapshot.name)
    for metric, item in best.items():
        name = 'best_' + metric.lower() + '.pth'
        if metric not in ('loss', *metrics_for(checkpoint['config'])) or item['path'] not in (
            None,
            name,
        ):
            raise ValueError('Unexpected checkpoint selection path')
        if item['epoch'] == checkpoint['epoch']:
            # latest.pth may have been written just before interrupted alias updates.
            item['path'] = name
            recover.append(metric)
            continue
        old = source / name
        if metric == primary and (not old.exists() or 'selection' not in checkpoint):
            old = source / 'best.pth'
        if not old.exists():
            item['path'] = None
            warnings.warn(
                f'Missing {old}. Best {metric} score retained without weights.', RuntimeWarning
            )
            continue
        previous = torch.load(str(old), map_location='cpu')
        fingerprint = previous['config'].get('data_fingerprint')
        legacy = fingerprint is None and 'optimization' not in previous['history'][-1]
        if (
            previous['epoch'] != item['epoch']
            or (not legacy and fingerprint != checkpoint['config'].get('data_fingerprint'))
            or previous['history'] != checkpoint['history'][: item['epoch']]
        ):
            raise ValueError(f'Best weights disagree with resume history: {old}')
        del previous
        item['path'] = name
        link_weights(old, work / name)
        if metric == primary:
            link_weights(work / name, work / 'best.pth')
    if recover:
        chosen = dict(primary=primary, best=best, improved=recover)
        save_best(work, dict(checkpoint, selection=chosen), recover)


def save_best(work, state, improved):
    if not improved:
        return
    primary = state['selection']['primary']
    names = [state['selection']['best'][metric]['path'] for metric in improved]
    if primary in improved:
        names.append('best.pth')
    weights = {
        k: state[k]
        for k in ('epoch', 'cameras', 'supervised', 'history', 'state_dict', 'selection')
    }
    weights['config'] = {k: v for k, v in state['config'].items() if k != 'data_root'}
    save_weights(work, names[0], weights)
    # Aliases from one epoch share storage. Replacing one alias never changes the other.
    for name in names[1:]:
        link_weights(work / names[0], work / name)
    print('Saved', ', '.join(names))


def log_scalars(writer, record):
    for group in ('train', 'val', 'metrics', 'optimization', 'overfit'):
        for key, value in record.get(group, {}).items():
            if isinstance(value, (float, int)):
                writer.add_scalar(group + '/' + key, value, record['epoch'])
    writer.flush()


@torch.no_grad()
def score_overfit(model, train_set, cfg, device, work, epoch, supervised):
    """Measure the exact training prefix separately. Never feed it into selection."""
    from .record import ValidationRecorder

    model.eval()
    recorder = ValidationRecorder(work, epoch, train_set, supervised, persist=False)
    for batch in loader(train_set, cfg, batch_size=1):
        recorder.update(model, to_device(batch, device))
    return recorder.save()


def train(cfg, train_set, val_set, work, device, checkpoint, stop_after=None, resume_dir=None):
    if not len(train_set):
        raise ValueError('No train frames')
    amp = cfg.get('amp', False)
    if amp and device.type != 'cuda':
        raise ValueError('--amp requires CUDA')
    supervised = {}
    if cfg.get('task', 'det') == 'det':
        if not train_set.stats['boxes']:
            raise ValueError('No training boxes inside pc_range. Check labels and units.')
        supervised = {
            key: train_set.stats['missing_' + key] < train_set.stats['boxes']
            for key in ('yaw', 'velocity')
        }
        print(f'Supervision: {supervised}')
    model = build_detector(detector_config(cfg))
    if checkpoint is None:
        init_model(model, cfg)
    else:
        model.load_state_dict(checkpoint['state_dict'])
    model.to(device)
    optimizer = build_optimizer(model, dict(type='AdamW', lr=cfg.lr, weight_decay=1e-4))
    scaler = torch.cuda.amp.GradScaler(enabled=amp, init_scale=256.0)
    history, best = [], {}
    progress = dict(updates=0)
    last = stop_after or cfg.epochs
    primary = cfg.get('best_metric', 'loss')
    if checkpoint is not None:
        if 'optimizer' not in checkpoint:
            raise ValueError('Use latest.pth for --resume. Best weights are inference-only.')
        optimizer.load_state_dict(checkpoint['optimizer'])
        history = list(checkpoint['history'])
        if last <= len(history):
            raise ValueError(f'--epochs and --stop-after must exceed {len(history)} to resume')
        if supervised != checkpoint['supervised']:
            raise ValueError('Resume requires the same yaw and velocity supervision')
        if 'selection' in checkpoint:
            best = dict(checkpoint['selection']['best'])
            progress['updates'] = checkpoint['updates']
            if amp:
                scaler.load_state_dict(checkpoint['scaler'])
        else:
            # Old experiments may have logged metrics without saving their best weights.
            for record in history:
                if 'val' in record:
                    selection(cfg, dict(record), best)
            best = {k: v for k, v in best.items() if k in ('loss', 'miou')}
        carry_best(resume_dir or work, work, checkpoint, best, primary)
    train_batches = loader(train_set, cfg, training=True)
    if checkpoint and 'updates' not in checkpoint:
        progress['updates'] = len(history) * len(train_batches)
    categorical = cfg.get('task') == 'occ' and cfg.get('occ_mode') in ('three', 'semantic')
    val_batches = (
        loader(val_set, cfg, batch_size=1 if categorical else None) if len(val_set) else None
    )
    if val_batches is None:
        print('No val frames. Training only.')
    print(
        f'parameters={sum(p.numel() for p in model.parameters()):,} '
        f'trainable={sum(p.numel() for p in model.parameters() if p.requires_grad):,} '
        f'train_frames={len(train_set)} best_metric={primary} amp={amp}'
    )
    writer = None
    if cfg.get('tensorboard'):
        import distutils.version  # noqa: F401  # Required by torch 1.9 SummaryWriter.
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(work / 'events'), purge_step=len(history) + 1)
    try:
        if checkpoint is not None:
            restore_rng_state(checkpoint)
        for epoch in range(len(history) + 1, last + 1):
            start = time.monotonic()
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats()
            record = dict(
                epoch=epoch,
                train=run_epoch(
                    model,
                    train_batches,
                    device,
                    cfg,
                    epoch,
                    optimizer,
                    scaler=scaler,
                    progress=progress,
                ),
                optimization=dict(progress),
            )
            if cfg.get('overfit_frames'):
                with validation_precision(categorical):
                    record['overfit'] = score_overfit(
                        model, train_set, cfg, device, work, epoch, supervised
                    )
            if val_batches is not None:
                from .record import ValidationRecorder

                recorder = ValidationRecorder(
                    work, epoch, val_set, supervised, persist=cfg.get('record_val', False)
                )
                with validation_precision(categorical):
                    record['val'] = run_epoch(
                        model, val_batches, device, cfg, epoch, recorder=recorder
                    )
                record['metrics'] = recorder.save()
            record['seconds'] = round(time.monotonic() - start, 2)
            if device.type == 'cuda':
                record['peak_allocated_mib'] = round(torch.cuda.max_memory_allocated() / 2**20)
            improved = selection(cfg, record, best)
            history.append(record)
            print(json.dumps(record, allow_nan=False))
            if writer:
                log_scalars(writer, record)
            chosen = dict(primary=primary, best=best, improved=improved)
            state = dict(
                epoch=epoch,
                config=dict(cfg),
                cameras=train_set.cameras,
                supervised=supervised,
                history=history,
                state_dict=model.state_dict(),
                selection=chosen,
                optimizer=optimizer.state_dict(),
                updates=progress['updates'],
                scaler=scaler.state_dict(),
                rng_state=capture_rng_state(),
            )
            save_weights(work, 'latest.pth', state)
            save_best(work, state, improved)
            write_json(work / 'history.json', history)
            write_json(work / 'selection.json', chosen)
            print(f'Saved {work / "latest.pth"}')
    finally:
        if writer:
            writer.close()
