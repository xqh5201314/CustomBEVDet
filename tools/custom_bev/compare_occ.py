"""Compare two three-class Ego runs and optional historical checkpoints on the same frames."""
import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import mmcv
import numpy as np
import torch
from mmdet3d.models import build_detector

from custom_bev.augmentation import transform_points
from custom_bev.cloud import read_scan
from custom_bev.dataset import collate, to_device
from custom_bev.geometry import read_json, write_json
from custom_bev.model import configure_occ_inference, detector_config
from custom_bev.occ_metrics import confusion, decode_occupancy, occ_summary
from custom_bev.occupancy import RayOccupancyDataset, ray_labels
from custom_bev.resume import data_fingerprint
from custom_bev.taxonomy import UNKNOWN
from custom_bev.views import mask_voxels, view_options


def assert_common_grid(reference, cfg):
    if cfg.get('task') != 'occ' or cfg.get('occ_mode') != 'three' or cfg.get('coordinate_frame') != 'ego':
        raise ValueError('Expected a three-class Ego OCC checkpoint')
    for name in ('pc_range', 'bev_step', 'z_bins', 'input_size', 'lidar_dim',
                 'sensor_height', 'ground_tolerance'):
        if not np.array_equal(reference.get(name), cfg.get(name)):
            raise ValueError(f'Incompatible validation setting: {name}')


def check_pair(a, b):
    """Allow changed targets and fingerprints, but no changed optimizer or model recipe."""
    if a.get('occ_sweeps', 0) or a.get('fill_weight', 0) or a.get('dense_occ') or not b.get('dense_occ'):
        raise ValueError('Expected a pure single-scan baseline and a dense run')
    if not b.get('occ_sweeps') or not b.get('fill_weight'):
        raise ValueError('Both history and ground interpolation must be enabled')
    allowed = {'data_root', 'data_fingerprint', 'dense_occ', 'occ_sweeps', 'fill_weight',
               'ground_radius', 'max_age_us', 'history_weight'}
    drift = [k for k in set(a).union(b) - allowed if a.get(k) != b.get(k)]
    if drift:
        raise ValueError(f'Paired training settings differ: {sorted(drift)}')


def point_truth(ds, i, frame):
    """Use projected flat classes from measured lidarseg instead of a fitted ground plane."""
    points, sem = read_scan(ds.root / frame['lidar'], ds.lidar_dim,
                            ds.root / frame['point_semantics'], semantic=True)
    labels = np.where(sem == UNKNOWN, UNKNOWN, np.where(np.isin(sem, (11, 12, 13)), 1, 2)).astype('u1')
    transform = ds.lidar_transforms[i]
    target = ray_labels(transform_points(points, transform), ds.lower, ds.step, ds.shape,
                        transform[:3, 3], hit_classes=labels)
    if getattr(ds, 'supervision_cameras', None):
        mask_voxels(target, ds.lower, ds.step, ds.views[i])
    return target


def load_runs(args):
    paths = {name: args.runs / name for name in ('single', 'dense')}
    if args.previous:
        paths.update(old_single=args.previous / 'ego_three', old_dense=args.previous / 'ego_dense')
    models, info, configs = {}, {}, {}
    cameras = None
    for name, folder in paths.items():
        state = torch.load(str(folder / 'best.pth'), map_location='cpu')
        cfg = mmcv.Config(state['config'])
        configs[name] = cfg
        assert_common_grid(configs['single'], cfg)
        if cameras is None:
            cameras = state['cameras']
        elif cameras != state['cameras']:
            raise ValueError('Camera order mismatch')
        settings = read_json(folder / 'settings.json')
        history = read_json(folder / 'history.json')
        epoch = state['epoch']
        if (not history or len(history) != cfg.epochs or history[:epoch] != state['history']
                or settings['config']['data_fingerprint'] != cfg.data_fingerprint
                or cfg.best_metric != 'miou' or epoch != history[-1]['best_epoch']):
            raise ValueError(f'Run incomplete or checkpoint disagrees with history in {folder}')
        info[name] = dict(epoch=epoch, train_frames=settings['train']['frames'],
                          sweeps=settings['train'].get('sweeps', 0), history=history,
                          updates=history[-1]['optimization']['updates'],
                          skipped=sum(h['optimization']['skipped'] for h in history))
        model = build_detector(detector_config(cfg))
        model.load_state_dict(state['state_dict'], strict=True)
        models[name] = model.eval().to(args.device)
        del state
    check_pair(configs['single'], configs['dense'])
    if info['single']['train_frames'] != info['dense']['train_frames'] or not info['dense']['sweeps']:
        raise ValueError('Paired training splits must match and dense training needs history')
    cfg = configs['single']
    common = dict(root=args.data, classes=cfg.classes, cameras=cameras, input_size=cfg.input_size,
                  pc_range=cfg.pc_range, lidar_dim=cfg.lidar_dim, bev_step=cfg.bev_step,
                  z_bins=cfg.z_bins, occ_mode='three', sensor_height=cfg.sensor_height,
                  ground_tolerance=cfg.ground_tolerance, **view_options(cfg))
    ds = RayOccupancyDataset(split='val', **common)
    # The dense group also reads historical scans and boxes, so its fingerprint
    # legitimately differs. Rebuild both against this one ordered manifest.
    for name in ('single', 'dense'):
        cfg = configs[name]
        train = RayOccupancyDataset(split='train', training=True, occ_sweeps=cfg.occ_sweeps,
                                    dense_occ=cfg.get('dense_occ', False),
                                    max_age_us=cfg.get('max_age_us', 2000000), **common)
        if data_fingerprint(train, ds) != cfg.data_fingerprint:
            raise ValueError(f'{name}: training and validation files do not match the checkpoint')
        info[name]['data_fingerprint'] = cfg.data_fingerprint
    if not len(ds) or ds.coordinate_frame != 'ego':
        raise ValueError('Missing Ego validation frames')
    return ds, models, info


def aggregate(rows, key, group=None):
    sums = defaultdict(lambda: np.zeros((3, 3), dtype=np.int64))
    for row in rows:
        sums[row[group] if group else 'all'] += row['counts'][key]
    return {name: occ_summary(counts) for name, counts in sums.items()}


RANGES = ('0-10', '10-20', '20-40', '40+')


def distance_bands(ds):
    # Horizontal range from the vehicle origin, evaluated at voxel centres.
    nx, ny = ds.shape[:2]
    x = ds.lower[0] + (np.arange(nx) + .5) * ds.step[0]
    y = ds.lower[1] + (np.arange(ny) + .5) * ds.step[1]
    return np.digitize(np.hypot(y[:, None], x), [10, 20, 40])


def band_counts(target, pred, bands):
    z, y, x = np.nonzero(target != UNKNOWN)
    code = bands[y, x] * 9 + target[z, y, x] * 3 + pred[z, y, x]
    return np.bincount(code, minlength=len(RANGES) * 9).reshape(-1, 3, 3)


def projection(grid):
    # Ego +X forward at the top, +Y left. An obstacle wins over ground or free.
    projected = np.where(grid == UNKNOWN, -1, grid.astype(np.int16)).max(axis=0)
    return (projected[::-1, ::-1] + 1).astype('u1')


@torch.no_grad()
def compare(args):
    cv2.setNumThreads(1)
    configure_occ_inference()
    ds, models, info = load_runs(args)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    points = [bool(f.get('point_semantics')) for f, *_ in ds.records]
    if any(points) and not all(points):
        raise ValueError('Partial point semantics would change the comparison population')
    data = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=args.workers,
                                       collate_fn=collate)
    rows, views = [], defaultdict(list)
    groups = defaultdict(lambda: np.zeros((len(RANGES), 3, 3), dtype=np.int64))
    bands = distance_bands(ds)
    for i, batch in enumerate(data):
        f = ds.records[i][0]
        truth = dict(geometry=batch['occ'][0].numpy())
        if all(points):
            truth['lidarseg'] = point_truth(ds, i, f)
        if batch['img_metas'][0]['index'] != i:
            raise ValueError('Validation loader out of order')
        inputs = to_device({k: batch[k] for k in ('img', 'intrinsics', 'cam2lidar', 'img_metas')},
                           args.device)
        preds = {name: decode_occupancy(model(return_loss=False, **inputs)[0].cpu().numpy())
                 for name, model in models.items()}
        counts = {}
        for kind, y in truth.items():
            views[kind].append(projection(y))
            for name, pred in preds.items():
                key = kind + '/' + name
                counts[key] = confusion(y, pred, 3).tolist()
                groups[key] += band_counts(y, pred, bands)
                views[key].append(projection(np.where(y == UNKNOWN, UNKNOWN, pred)))
        rows.append(dict(timestamp=f['timestamp'], scene=f.get('scene') or 'all', counts=counts))
        if i % 20 == 0:
            print(f'Compared {i+1}/{len(ds)} frames', flush=True)
    for name, result in info.items():
        result['scores'] = {}
        for kind in truth:
            key = kind + '/' + name
            total = aggregate(rows, key)['all']
            if not np.array_equal(groups[key].sum(0), total['confusion_matrix']):
                raise ValueError('Range bands do not partition the evaluation')
            result['scores'][kind] = dict(total=total, scenes=aggregate(rows, key, 'scene'),
                                          distance_m={r: occ_summary(g) for r, g in zip(RANGES, groups[key])})
        scores = result['scores']['geometry']['total']
        if name in ('single', 'dense'):
            saved = result['history'][result['epoch'] - 1]['metrics']
            if scores['confusion_matrix'] != saved['confusion_matrix']:
                raise ValueError(f'{name}: rescored confusion differs from saved validation')
        print(name, {k: round(v['total']['miou'], 6) for k, v in result['scores'].items()})
    write_json(args.work_dir / 'comparison.json', dict(runs=info, frames=rows))
    np.savez_compressed(str(args.work_dir / 'bev.npz'), **{k: np.stack(v) for k, v in views.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/mini_full_ego'))
    parser.add_argument('--runs', type=Path, default=Path('work_dirs/mini_full'))
    parser.add_argument('--previous', type=Path, help='Also rescore ego_three and ego_dense under this path')
    parser.add_argument('--work-dir', type=Path, default=Path('build/mini_full/comparison'))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--render-only', action='store_true')
    args = parser.parse_args()
    if not args.render_only:
        compare(args)
    from .occ_comparison_report import render
    render(args.work_dir)


if __name__ == '__main__':
    main()
