"""Offline semantic occupancy labels from synchronized LiDAR, tracks and cameras."""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import mmcv
import numpy as np

from .augmentation import transform_points
from .dense_history import training_history
from .dense_occ import boxes, footprint
from .geometry import calibration_for, camera, grid_frame, lidar_to_grid, manifest, write_json
from .ground_surface import fill_ground
from .poisson_surface import reconstruct
from .semantic_fusion import accumulate, labelled_history
from .taxonomy import FREE, UNKNOWN, SEMANTIC_CLASSES, grid_params, label_path
from .voxel_geometry import current_grid, add_returns, camera_visibility


def make_target(root, frame, history, cfg, dim, mesh_step, radius):
    lo, hi, step, shape = grid_params(cfg)
    enabled = getattr(cfg, 'dense_occ', False)
    dense = enabled and frame.get('split', 'train') == 'train'
    if enabled and not dense:
        history, mesh_step = [], 0.
    xyz, sem, origins, groups, stats = accumulate(root, frame, history, dim)
    # Tracking and fusion operate in the reference raw LiDAR frame. Move
    # endpoints AND sensor origins together, before voxelization and meshing.
    calib = calibration_for(root, frame)
    to_grid = lidar_to_grid(calib)
    if 'lidar2ego' in calib:
        xyz = transform_points(xyz, to_grid)
        origins = transform_points(origins, to_grid)
    n = stats['current_points']
    grid = current_grid(xyz[:n], sem[:n], shape, lo, step, to_grid[:3, 3])
    source = (grid != UNKNOWN).astype(np.uint8)
    if not (grid < FREE).any():
        raise ValueError(f'{frame["timestamp"]}: no in-range semantic hits')
    ground = np.zeros_like(grid, bool)
    history_points, history_classes = xyz[n:], sem[n:]
    if dense:
        blocked = footprint(boxes(root, frame), to_grid, grid.shape[1:], lo, step)
        xy = np.floor((history_points[:, :2] - lo[:2]) / step[:2]).astype(int)
        valid = np.flatnonzero(((xy >= 0) & (xy < (shape[2], shape[1]))).all(1))
        x, y = xy[valid].T
        take = valid[(groups[n:][valid] > 0) | ~blocked[y, x]]
        history_points, history_classes = history_points[take], history_classes[take]
    past = add_returns(grid, history_points, history_classes, lo, step)
    source.flat[past] = 2
    if dense:
        ground = fill_ground(grid, xyz, sem, lo, step, cfg.ground_radius, FREE, blocked)
        source[ground] = 3
    triangles = 0
    if mesh_step:
        new, values, triangles = reconstruct(xyz, origins, sem, groups, lo, hi, mesh_step, radius)
        filled = add_returns(grid, new, values, lo, step)
        source.flat[filled] = 3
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
        mesh_voxels=int(((source == 3) & ~ground).sum()),
        ground_filled=int(ground.sum()),
        visible_ground_filled=int((visible & ground).sum()),
        mesh_triangles=triangles,
        visible_voxels=int(visible.sum()),
        observed_voxels=int((source > 0).sum()),
        visible_mesh=int((visible & (source == 3) & ~ground).sum()),
    )
    packed = dict(
        semantics=grid,
        source=source,
        mask_camera=visible,
        mask_lidar=(source == 1) | (source == 2),
        mask_current=source == 1,
        mask_ground_fill=ground,
        lower_xyz=lo,
        step_xyz=step,
        layout='ZYX',
        coordinate_frame=grid_frame(calib),
        lidar_to_grid=to_grid,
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
        '--history', type=int, help='previous labelled keyframes, zero for single-frame'
    )
    p.add_argument('--max-age-us', type=int)
    p.add_argument('--mesh-step', type=float, help='Poisson step in metres. Dense Ego defaults to ground fill alone.')
    p.add_argument('--no-poisson', action='store_true')
    p.add_argument('--radius', type=float, default=1.2, help='semantic propagation radius in metres')
    p.add_argument('--overwrite', action='store_true', help='replace existing generated targets')
    args = p.parse_args()
    root = args.data
    cfg = mmcv.Config.fromfile(args.config)
    dense = cfg.get('dense_occ', False)
    if args.mesh_step is None:
        args.mesh_step = .4
        args.no_poisson = args.no_poisson or dense
    if args.mesh_step <= 0 or args.radius <= 0 or not np.isfinite([args.mesh_step, args.radius]).all():
        p.error('Expected positive mesh step and radius')
    frames = manifest(root)
    coord = {grid_frame(calibration_for(root, frame)) for frame in frames}
    if len(coord) != 1:
        p.error('Cannot mix LiDAR and Ego grids in the same dataset')
    if cfg.get('coordinate_frame') and cfg.coordinate_frame not in coord:
        p.error('Dataset calibration does not match the configured grid. Check lidar2ego.')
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
    if args.history is None:
        args.history = cfg.occ_sweeps if dense else 3
    if args.max_age_us is None:
        args.max_age_us = cfg.get('max_age_us', 2000000)
    if dense:
        timeline = training_history(root, frames, args.history, args.max_age_us)
        if args.history and not any(timeline.values()):
            print('WARNING: no history within time window. Only current measurements support ground fill.')

        def scans_for(f):
            key = f.get('scene'), int(f['timestamp'])
            return [dict(row, scene=key[0], split='train', sweep2lidar=pose)
                    for row, pose in timeline.get(key, ())]

        hist = map(scans_for, frames)
    else:
        hist = labelled_history(root, frames, args.history, args.max_age_us)
    for i, (frame, path, scans) in enumerate(zip(frames, paths, hist), 1):
        mesh = 0.0 if args.no_poisson else args.mesh_step
        labels, counts = make_target(root, frame, scans, cfg, dim, mesh, args.radius)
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
            f'past=+{counts["history_voxels"]} ground=+{counts["ground_filled"]} '
            f'mesh=+{counts["mesh_voxels"]} visible={counts["visible_voxels"]}'
        )
    write_json(
        (paths[0].parent if all(path.parent == paths[0].parent for path in paths)
         else root / 'occ18') / 'summary.json',
        dict(
            class_names=SEMANTIC_CLASSES,
            coordinate_frame=coord.pop(),
            stats=stats,
            frames=records,
            history=args.history,
            dense_training_only=dense,
            ground_radius=cfg.ground_radius if dense else None,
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
