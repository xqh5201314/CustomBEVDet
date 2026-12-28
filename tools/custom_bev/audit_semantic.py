"""Recount raw lidarseg supervision, visible semantic IoUs and prediction parity."""

import argparse
from pathlib import Path

import numpy as np

from custom_bev.cloud import read_scan
from custom_bev.augmentation import transform_points
from custom_bev.geometry import (calibration_for, check_grid_frame, grid_frame,
                                 lidar_to_grid, read_json, write_json)
from custom_bev.taxonomy import SEMANTIC_CLASSES, FREE, UNKNOWN, label_path, lidarseg_lut


def require(condition, name):
    if not condition:
        raise ValueError(f'Semantic audit failed: {name}')


def audit(data, work, build=None):
    frames = read_json(data / 'frames.json')
    settings = read_json(work / 'settings.json')['config']
    scores = read_json(work / 'metrics.json')
    mask = scores['mask']
    require(mask == settings['occ_mask'], 'validation snapshot and evaluation must use the same mask')
    scans = data / 'occ_scans.json'
    raw_count = 0
    if (data / 'lidarseg_classes.json').exists():
        metadata = read_json(data / 'lidarseg_classes.json')
        lut = lidarseg_lut({int(i): name for i, name in metadata['raw'].items()})
        for f in read_json(scans) if scans.exists() else frames:
            raw = np.fromfile(str(data / f['lidarseg']), 'u1')
            actual = np.load(str(data / f['point_semantics']), allow_pickle=False)
            require(
                len(raw) * 20 == (data / f['lidar']).stat().st_size and np.array_equal(lut[raw], actual),
                f'lidarseg {f["timestamp"]}',
            )
            raw_count += len(raw)
    hits = 0
    for f in frames:
        with np.load(str(label_path(data, f)), allow_pickle=False) as z:
            y, origin = z['semantics'], z['source']
            require(np.array_equal(y == UNKNOWN, origin == 0), 'unknown IDs')
            require(not z['mask_camera'][origin == 0].any(), 'unknown included in camera mask')
            require(np.array_equal(z['mask_lidar'], np.isin(origin, [1, 2])), 'LiDAR mask')
            require(np.array_equal(z['mask_current'], origin == 1), 'current mask')
            pts, cls = read_scan(
                data / f['lidar'],
                settings.get('lidar_dim', 5),
                data / f['point_semantics'],
                semantic=True,
            )
            calibration = calibration_for(data, f, optional=True)
            matrix = lidar_to_grid(calibration)
            check_grid_frame(z, grid_frame(calibration), label_path(data, f), matrix)
            xyz = transform_points(pts, matrix)
            idx = np.floor((xyz - z['lower_xyz']) / z['step_xyz']).astype(int)
            valid = (
                ((idx >= 0) & (idx < y.shape[::-1])).all(1)
                & (np.linalg.norm(pts, axis=1) >= 1.0)
                & (cls != UNKNOWN)
            )
            endpoints = np.zeros_like(origin, bool)
            endpoints[tuple(idx[valid, ::-1].T)] = True
            require(
                np.array_equal(endpoints, (origin == 1) & (y < FREE)),
                f'current returns {f["timestamp"]}',
            )
            hits += int(endpoints.sum())
    val = [f for f in frames if f.get('split') == 'val']
    with np.load(str(work / 'epochs' / ('{:03d}.npz'.format(scores['epoch'])))) as z:
        target, predicted = z['target'], z['pred']
        require(z['timestamp'].tolist() == [f['timestamp'] for f in val], 'wrong frame order')
    counts = np.zeros((18, 18), np.int64)
    voxels = 0
    for i, f in enumerate(val):
        name = f'{i:06d}.npz'
        with np.load(str(label_path(data, f))) as z:
            keep = z['source'] > 0 if mask == 'all' else z['mask_' + mask]
            require(np.array_equal(target[i], np.where(keep, z['semantics'], UNKNOWN)), 'wrong mask')
        with np.load(str(work / 'eval_voxels' / name)) as ev, np.load(
            str(work / 'predict_voxels' / name)
        ) as inf:
            require(ev['timestamp'].item() == inf['timestamp'].item() == f['timestamp'], 'timestamps')
            require(tuple(ev['class_names'].tolist()) == SEMANTIC_CLASSES, 'class names')
            prob = ev['probability']
            require(
                prob.shape == (18,) + target[i].shape and np.allclose(prob.sum(0), 1, atol=1e-6),
                'softmax',
            )
            require(np.array_equal(prob, inf['probability']), 'predict vs eval')
            pred = prob.argmax(0)
            require(
                np.array_equal(pred, ev['prediction']) and np.array_equal(pred, inf['prediction']),
                'argmax',
            )
            require(np.array_equal(pred[keep], predicted[i][keep]), 'epoch snapshot')
        if build:
            folder = build / 'occ/cpp' / str(i)
            require(
                np.array_equal(np.fromfile(str(folder / 'occupied.u8'), 'u1'), pred.ravel()),
                'C++ categories',
            )
            with np.load(str(build / 'occ/torch' / f'{i}.npz')) as z:
                require(np.array_equal(prob, z['probability'][0]), 'deployment reference')
        np.add.at(counts, (target[i][keep], pred[keep]), 1)
        voxels += pred.size
    require(counts.tolist() == scores['confusion_matrix'], 'recounted confusion matrix')
    diag = np.diag(counts)
    union = counts.sum(0) + counts.sum(1) - diag
    valid = (union > 0) & (np.arange(18) != FREE)
    require(np.isclose((diag[valid] / union[valid]).mean(), scores['miou']), 'mean semantic IoU')
    if build:
        alignment = read_json(build / 'alignment.json')
        require(alignment['passed'] and alignment['occ']['epoch'] == scores['epoch'], 'alignment')
        for m in alignment['occ']['metrics'].values():
            require(m['confusion_matrix'] == counts.tolist(), 'backend metrics')
    return dict(
        passed=True,
        frames=len(frames),
        val_frames=len(val),
        epoch=scores['epoch'],
        raw_points=raw_count,
        verified_current_endpoints=hits,
        mask=mask,
        observed=int(counts.sum()),
        all_voxels=voxels,
        verified_cpp=bool(build),
        frequency=dict(zip(SEMANTIC_CLASSES, counts.sum(1).tolist())),
        miou=scores['miou'],
        occupied_iou=scores['occupied_iou'],
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--build', type=Path)
    args = parser.parse_args()
    result = audit(args.data, args.work_dir, args.build)
    write_json(args.work_dir / 'audit.json', result)
    print(result)
