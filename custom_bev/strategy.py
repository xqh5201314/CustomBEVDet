"""Task-aware checkpoint selection and update-based learning rates."""

import math


METRICS = {
    'det': ('mAP', 'NDS', 'NDS_custom'),
    'binary': ('occupied_iou',),
    'three': ('miou', 'occupied_iou', 'obstacle_iou'),
    'semantic': ('miou', 'occupied_iou'),
}


def add_arguments(p):
    group = p.add_argument_group('training strategy')
    options = sorted({metric for metrics in METRICS.values() for metric in metrics})
    group.add_argument('--best-metric', choices=['auto', 'loss'] + options)
    group.add_argument('--lr', type=float)
    group.add_argument('--lr-schedule', choices=('constant', 'cosine'))
    group.add_argument('--warmup-steps', type=int, help='Linear warmup in optimizer updates')
    group.add_argument('--min-lr-ratio', type=float, help='Final cosine LR divided by base LR')
    group.add_argument('--accum-steps', type=int, help='Mini-batches per optimizer update')
    group.add_argument(
        '--amp', action='store_true', default=None, help='CUDA FP16 autocast and loss scaling'
    )
    group.add_argument('--tensorboard', action='store_true', default=None)
    group.add_argument(
        '--overfit-frames', type=int, help='Train on a fixed prefix without augmentation'
    )
    group.add_argument(
        '--stop-after', type=int, help='Pause after this epoch without changing the LR horizon'
    )

    return group


def metrics_for(cfg):
    kind = cfg.get('occ_mode', 'binary') if cfg.get('task') == 'occ' else 'det'
    return METRICS[kind]


def configure(args, cfg):
    defaults = dict(
        best_metric='auto',
        lr_schedule='constant',
        warmup_steps=0,
        min_lr_ratio=0.01,
        accum_steps=1,
        amp=False,
        tensorboard=False,
        overfit_frames=0,
        lr=cfg.lr,
    )
    for name, default in defaults.items():
        supplied = getattr(args, name, None)
        cfg[name] = cfg.get(name, default) if supplied is None else supplied
    supported = metrics_for(cfg)
    if cfg.best_metric == 'auto':
        cfg.best_metric = (
            'loss' if args.resume and not cfg.get('data_fingerprint') else supported[0]
        )
    if cfg.best_metric not in ('loss', *supported):
        raise ValueError('Invalid --best-metric for task. Choose loss or ' + ', '.join(supported))
    if cfg.lr_schedule not in ('constant', 'cosine') or not math.isfinite(cfg.lr) or cfg.lr <= 0:
        raise ValueError('Expected a valid LR schedule and positive finite --lr')
    if any(
        type(cfg[k]) is not int or cfg[k] < 0
        for k in ('warmup_steps', 'overfit_frames', 'accum_steps')
    ):
        raise ValueError('Invalid warmup, accumulation or overfit count')
    if not cfg.accum_steps or not 0 <= cfg.min_lr_ratio <= 1:
        raise ValueError('Expected positive --accum-steps and --min-lr-ratio within [0, 1]')
    if getattr(args, 'stop_after', None) is not None and not 1 <= args.stop_after <= cfg.epochs:
        raise ValueError('--stop-after must be a planned epoch')
    if getattr(args, 'overfit_frames', None) == 0:
        raise ValueError('--overfit-frames must be positive')
    if cfg.overfit_frames:
        cfg.image_aug = cfg.grid_mask = cfg.bev_aug = None
    if cfg.lr_schedule == 'cosine':
        if cfg.get('schedule_epochs', cfg.epochs) != cfg.epochs:
            raise ValueError(
                'Cosine resume requires the original --epochs horizon. Use --stop-after to pause.'
            )
        cfg.schedule_epochs = cfg.epochs


def learning_rate(cfg, step, total):
    """Zero-based optimizer update. Warmup ends at base LR, cosine ends at its floor."""
    warmup = cfg.get('warmup_steps', 0)
    if not 0 <= step < total:
        raise ValueError('Optimizer step outside the planned training horizon')
    if warmup > total:
        raise ValueError('Warmup exceeds the number of planned optimizer updates')
    if step < warmup:
        return cfg.lr * (step + 1) / warmup
    if cfg.get('lr_schedule') != 'cosine' or total == 1:
        return cfg.lr
    start = max(warmup - 1, 0)
    pos = min(1.0, (step - start) / (total - 1 - start))
    floor = cfg.min_lr_ratio
    return cfg.lr * (floor + (1 - floor) * (1 + math.cos(math.pi * pos)) / 2)


def selection_label(rows):
    """Describe the saved choice, including the historical report defaults."""
    legacy = 'miou' if rows[-1].get('metrics', {}).get('miou') is not None else 'loss'
    key = rows[-1].get('best_metric', legacy)
    if key == 'loss':
        return '验证损失最低'
    name = {'miou': 'mIoU', 'occupied_iou': '占用 IoU', 'obstacle_iou': '障碍物 IoU'}
    return '验证 ' + name.get(key, key) + ' 最高'


def selection(cfg, record, best):
    """Retain the latest epoch on a tie. Never silently change the primary metric."""
    if 'val' not in record:
        return []
    primary = cfg.get('best_metric', 'loss')
    values = dict(record.get('metrics', {}), loss=record['val']['loss'])
    if values.get(primary) is None:
        raise ValueError(
            f'Missing validation metric {primary}. Check GT coverage and --best-metric.'
        )
    improved = []
    for name in ('loss', *metrics_for(cfg)):
        value = values.get(name)
        if value is None:
            continue
        if not math.isfinite(value):
            raise FloatingPointError('Non-finite validation metric ' + name)
        old = best.get(name)
        if old and (value > old['value'] if name == 'loss' else value < old['value']):
            continue
        best[name] = dict(epoch=record['epoch'], value=value, path='best_' + name.lower() + '.pth')
        improved.append(name)
    record['best_metric'] = primary
    record['best_epoch'] = best[primary]['epoch']
    return improved
