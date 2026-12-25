"""Offline semantic occupancy labels from synchronized LiDAR, tracks and cameras."""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import mmcv
import numpy as np

from .geometry import camera, read_json, write_json
from .poisson_surface import reconstruct
from .semantic_fusion import accumulate, labelled_history
from .taxonomy import FREE, UNKNOWN, SEMANTIC_CLASSES, grid_params, label_path
from .voxel_geometry import current_grid, add_returns, camera_visibility


def make_target(root, frame, history, cfg, dim, mesh_step, radius):
    lo, hi, step, shape = grid_params(cfg)
    xyz, sem, origins, groups, stats = accumulate(root, frame, history, dim)
    n = stats['current_points']
    grid = current_grid(xyz[:n], sem[:n], shape, lo, step)
    source = (grid != UNKNOWN).astype(np.uint8)
    if not (grid < FREE).any():
        raise ValueError(f'{frame["timestamp"]}: no in-range semantic hits')
    past = add_returns(grid, xyz[n:], sem[n:], lo, step)
    source.flat[past] = 2
    triangles = 0
    if mesh_step:
        new, values, triangles = reconstruct(xyz, origins, sem, groups, lo, hi, mesh_step, radius)
        filled = add_returns(grid, new, values, lo, step)
        source.flat[filled] = 3
    calib = read_json(root / frame.get('calib', 'calib.json'))
    cameras = []
    for name, image in frame['cams'].items():
        img = cv2.imread(str(root / image), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if img is None:
            raise ValueError(f'Cannot read {image}')
        cameras.append((*camera(calib, name), *img.shape[:2]))
    if not cameras:
        raise ValueError('No camera views')
    visible = camera_visibility(grid, lo, step, cameras)
    if not visible.any():
        raise ValueError(f'{frame["timestamp"]}: no visible labels, check calibration')
    stats.update(
        current_voxels=int((source == 1).sum()),
        history_voxels=int((source == 2).sum()),
        mesh_voxels=int((source == 3).sum()),
        mesh_triangles=triangles,
        visible_voxels=int(visible.sum()),
        observed_voxels=int((source > 0).sum()),
        visible_mesh=int((visible & (source == 3)).sum()),
    )
    packed = dict(
        semantics=grid,
        source=source,
        mask_camera=visible,
        mask_lidar=(source == 1) | (source == 2),
        mask_current=source == 1,
        lower_xyz=lo,
        step_xyz=step,
        layout='ZYX',
        timestamp=frame['timestamp'],
        class_names=SEMANTIC_CLASSES,
        scene=frame.get('scene', ''),
        split=frame.get('split', 'train'),
    )
    return packed, stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--config', default='configs/bevdet_r50.py')
    p.add_argument('--lidar-dim', type=int)
    p.add_argument(
        '--history', type=int, default=3, help='previous labelled keyframes, zero for single-frame'
    )
    p.add_argument('--max-age-us', type=int, default=2000000)
    p.add_argument('--mesh-step', type=float, default=0.4)
    p.add_argument('--no-poisson', action='store_true')
    p.add_argument('--radius', type=float, default=1.2, help='semantic propagation radius in metres')
    p.add_argument('--overwrite', action='store_true', help='replace existing generated targets')
    args = p.parse_args()
    if args.mesh_step <= 0 or args.radius <= 0 or not np.isfinite([args.mesh_step, args.radius]).all():
        p.error('Expected positive mesh step and radius')
    root = args.data
    cfg = mmcv.Config.fromfile(args.config)
    frames = read_json(root / 'frames.json')
    if not frames:
        p.error('No frames')
    dim = args.lidar_dim or cfg.lidar_dim
    paths = [label_path(root, f) for f in frames]
    if len(set(path.resolve() for path in paths)) != len(paths):
        p.error('Repeated target path. Provide unique occ18 paths for repeated timestamps')
    for path in paths:
        if root.resolve() not in path.resolve().parents or path.suffix != '.npz':
            p.error(f'Expected a target .npz inside --data, got {path}')
        if path.exists() and not args.overwrite:
            p.error(f'Target already exists: {path}. Use --overwrite to regenerate')
    stats = {}
    records = []
    hist = labelled_history(root, frames, args.history, args.max_age_us)
    for i, (frame, path, scans) in enumerate(zip(frames, paths, hist), 1):
        labels, counts = make_target(
            root, frame, scans, cfg, dim, 0.0 if args.no_poisson else args.mesh_step, args.radius
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix('.tmp.npz')
        np.savez_compressed(str(temp), **labels)
        temp.replace(path)
        split = frame.get('split', 'train')
        stats.setdefault(split, Counter()).update(counts)
        records.append(
            dict(
                timestamp=frame['timestamp'],
                scene=frame.get('scene'),
                split=split,
                past=[s['timestamp'] for s in scans],
                **counts,
            )
        )
        print(
            f'{i}/{len(frames)} {split} measured={counts["current_voxels"]} '
            f'past=+{counts["history_voxels"]} mesh=+{counts["mesh_voxels"]} visible={counts["visible_voxels"]}'
        )
    write_json(
        root / 'occ18' / 'summary.json',
        dict(
            class_names=SEMANTIC_CLASSES,
            stats=stats,
            frames=records,
            history=args.history,
            max_age_us=args.max_age_us,
            mesh_step=None if args.no_poisson else args.mesh_step,
            radius=args.radius,
            lidar_dim=dim,
            pc_range=cfg.pc_range,
        ),
    )
    print(stats)


if __name__ == '__main__':
    main()
