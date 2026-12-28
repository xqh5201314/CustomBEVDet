"""Epoch-boundary random state and training data checks."""

import hashlib
import json
import random
import warnings
from pathlib import Path

import numpy as np
import torch

from .geometry import read_json
from .strategy import selection
from .taxonomy import label_path


def capture_rng_state():
    """Capture all streams used by sampling, transforms and model execution."""
    # get_rng_state_all eagerly initializes CUDA, even in a CPU-only run.
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
    )


def _rng_state(checkpoint):
    if 'rng_state' not in checkpoint:
        if 'data_fingerprint' in checkpoint.get('config', {}):
            raise ValueError('Missing RNG state in training checkpoint')
        return None
    state = checkpoint['rng_state']
    if not isinstance(state, dict) or not {'python', 'numpy', 'torch', 'cuda'} <= state.keys():
        raise ValueError('Incomplete RNG state in training checkpoint')
    return state


def restore_rng_state(checkpoint):
    """Call after model construction, immediately before the next loader iterator."""
    state = _rng_state(checkpoint)
    if state is None:
        warnings.warn(
            'Legacy checkpoint has no RNG state. Sampling and augmentation may differ.',
            RuntimeWarning,
        )
        return
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    count = torch.cuda.device_count() if torch.cuda.is_initialized() else 0
    if len(state['cuda']) != count:
        warnings.warn(
            'CUDA device count changed. Only matching RNG streams can be restored.', RuntimeWarning
        )
    if count and state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'][:count])


def _inputs(dataset, index, frame):
    """Mirror the files read by the detection, semantic and ray-based datasets."""
    root = dataset.root
    yield root / frame.get('calib', 'calib.json')
    for camera in dataset.cameras:
        yield root / frame['cams'][camera]
    if (dataset.with_boxes or dataset.semantic) and dataset.depth and frame.get('lidar'):
        yield root / frame['lidar']
    if dataset.with_boxes:
        yield root / frame['anns']
    elif dataset.semantic:
        yield label_path(root, frame)
    else:
        history = dataset.history.get(index, [])
        for scan in [frame] + [sweep for sweep, _ in history]:
            yield root / scan['lidar']
            if dataset.three and scan.get('point_labels'):
                yield root / scan['point_labels']
            if getattr(dataset, 'dense_occ', False):
                boxes = scan.get('occ_boxes') or scan.get('anns')
                if boxes:
                    yield root / boxes
            elif history and scan.get('anns'):
                yield root / scan['anns']


def _file_digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.digest()


def data_fingerprint(train_set, val_set):
    """Hash ordered records and their inputs, independent of the dataset root."""
    digest = hashlib.sha256()
    files = {}
    for dataset in (train_set, val_set):
        digest.update(json.dumps([dataset.split, dataset.cameras]).encode())
        for index, (frame, *_) in enumerate(dataset.records):
            digest.update(json.dumps(frame, sort_keys=True).encode())
            for path in _inputs(dataset, index, frame):
                if path not in files:
                    files[path] = _file_digest(path)
                digest.update(files[path])
    return digest.hexdigest()


def resume_defaults(args, checkpoint):
    """Use the original run directory, seed and data unless explicitly supplied."""
    saved = checkpoint['config']
    args.work_dir = args.work_dir or args.resume.parent
    legacy = {}
    if 'data_fingerprint' not in saved:
        if 'rng_state' in checkpoint:
            raise ValueError('Missing data fingerprint in training checkpoint')
        settings = args.resume.with_name('settings.json')
        if settings.is_file() and (args.data is None or args.seed is None):
            legacy = read_json(settings)
    root = saved.get('data_root', legacy.get('data'))
    if args.data is None and root:
        args.data = Path(root)
    if args.seed is None:
        args.seed = saved.get('seed', legacy.get('seed', 42))
    if 'data_fingerprint' not in saved:
        warnings.warn(
            f'Legacy checkpoint has no data fingerprint. Verify --data {args.data} '
            f'and --seed {args.seed} before continuing.',
            RuntimeWarning,
        )


def validate_resume_config(cfg, checkpoint):
    """Compare resolved settings so even indirect changes to transforms are caught."""
    saved = dict(
        dict(lidar_dim=5, depth_weight=0.0, occ_sweeps=0, fill_weight=0.0), **checkpoint['config']
    )
    mutable = {'epochs', 'record_val', 'tensorboard'}
    if 'data_fingerprint' not in saved:
        # Old optimizers always stepped once per batch at a constant learning rate.
        saved = dict(
            dict(
                lr_schedule='constant',
                warmup_steps=0,
                accum_steps=1,
                amp=False,
                overfit_frames=0,
                best_metric='loss',
            ),
            **saved,
        )
        # Legacy runs allowed an explicit switch of augmentation preset.
        mutable.update(('aug_profiles', 'aug_profile', 'image_aug', 'grid_mask', 'bev_aug'))
    for name, value in saved.items():
        if name not in mutable and cfg.get(name) != value:
            option = '--' + name.replace('_', '-')
            raise ValueError(f'{option} must match the checkpoint on resume (saved {value!r})')


def validate_resume_checkpoint(args, cfg, checkpoint):
    if 'optimizer' not in checkpoint:
        raise ValueError('Use latest.pth for --resume. Best checkpoints are for inference.')
    if args.data is None:
        raise ValueError('Specify --data for a checkpoint without the original dataset path')
    required = {'cameras', 'state_dict', 'supervised'}
    if 'data_fingerprint' in checkpoint['config']:
        required.update(('selection', 'updates'))
        if cfg.amp and not checkpoint.get('scaler'):
            raise ValueError('Missing AMP scaler in training checkpoint')
    if not required <= checkpoint.keys():
        missing = ', '.join(sorted(required - checkpoint.keys()))
        raise ValueError(f'Missing {missing} in training checkpoint')
    _rng_state(checkpoint)
    history = checkpoint.get('history', [])
    if (
        not history
        or checkpoint.get('epoch') != len(history)
        or any(row.get('epoch') != i for i, row in enumerate(history, 1))
    ):
        raise ValueError('Checkpoint epoch and training history disagree')
    if (args.stop_after or cfg.epochs) <= len(history):
        raise ValueError(f'--epochs and --stop-after must exceed {len(history)} to resume')
    if 'selection' not in checkpoint:
        return
    chosen = checkpoint['selection']
    if chosen.get('primary') != cfg.best_metric:
        raise ValueError('Checkpoint selection disagrees with --best-metric')
    updates = checkpoint.get('updates')
    if (
        type(updates) is not int
        or updates < 1
        or updates != history[-1].get('optimization', {}).get('updates', updates)
    ):
        raise ValueError('Optimizer update count disagrees with training history')
    # Recompute the ranking using only weights that the historical trainer saved.
    expected = {}
    for record in history:
        selection(cfg, dict(record), expected)
        if 'optimization' not in record:
            expected = {k: v for k, v in expected.items() if k in ('loss', 'miou')}
    actual = chosen.get('best', {})
    if set(expected) != set(actual) or any(
        best['epoch'] != actual[name]['epoch'] or best['value'] != actual[name]['value']
        for name, best in expected.items()
    ):
        raise ValueError('Checkpoint selection disagrees with validation history')


def verify_data(cfg, checkpoint, train_set, val_set):
    fingerprint = data_fingerprint(train_set, val_set)
    if checkpoint is not None and 'data_fingerprint' in checkpoint['config']:
        if fingerprint != checkpoint['config']['data_fingerprint']:
            raise ValueError(
                'Data fingerprint differs from the checkpoint. Check --data, train '
                'and validation splits, images, calibration and supervision files.'
            )
    cfg.data_root = str(train_set.root.resolve())
    cfg.data_fingerprint = fingerprint
