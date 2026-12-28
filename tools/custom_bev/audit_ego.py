"""Measure height clipping on identical points before and after LiDAR -> Ego."""
import argparse
from pathlib import Path

import mmcv
import numpy as np

from custom_bev.augmentation import transform_points
from custom_bev.cloud import read_scan
from custom_bev.geometry import (calibration_for, camera, check_grid_frame, lidar_to_grid,
                                 manifest, write_json)
from custom_bev.ground import ground_hits
from custom_bev.taxonomy import SEMANTIC_CLASSES, label_path


ROAD = SEMANTIC_CLASSES.index('driveable_surface')


def heights(raw, ego, lo, hi):
    # Keep the same XY population. An offset or rotation may change XY coverage.
    keep = np.ones(len(raw), bool)
    for pts in (raw, ego):
        keep &= ((pts[:, :2] >= lo[:2]) & (pts[:, :2] < hi[:2])).all(1)
    return np.column_stack((raw[keep, 2], ego[keep, 2]))


def retention(z, bottom, top):
    if not len(z):
        raise ValueError('No road points in the common XY footprint')
    keep = (z >= bottom) & (z < top)
    return dict(count=len(z), retained=int(keep.sum()), fraction=float(keep.mean()),
                below=int((z < bottom).sum()), median_z_m=float(np.median(z)))


def reference_check(root, frame, new, raw, ego, lo, hi):
    """Independent check against a matching legacy LiDAR calibration and visible labels."""
    old = calibration_for(root, frame)
    error = 0.
    count = 0
    for name in frame['cams']:
        pixels = []
        for pts, calib in ((raw, old), (ego, new)):
            k, pose = camera(calib, name)
            uvz = ((pts.astype(float) - pose[:3, 3]) @ pose[:3, :3]) @ k.T
            pixels.append(uvz)
        a, b = pixels
        valid = a[:, 2] > 1.
        if valid.any():
            delta = a[valid, :2] / a[valid, 2:] - b[valid, :2] / b[valid, 2:]
            error = max(error, float(np.abs(delta).max()))
            count += int(valid.sum())
    path = label_path(root, frame)
    with np.load(str(path)) as labels:
        check_grid_frame(labels, 'lidar', path)
        valid = labels['mask_camera'] & (labels['semantics'] == ROAD)
        centres = labels['lower_xyz'] + (np.argwhere(valid)[:, ::-1] + .5) * labels['step_xyz']
    return heights(centres, transform_points(centres, lidar_to_grid(new)), lo, hi), error, count


def report(args):
    cfg = mmcv.Config.fromfile(args.config)
    lo, hi = np.array(cfg.pc_range).reshape(2, 3)
    frames = [f for f in manifest(args.data)
              if args.split == 'all' or f.get('split', 'train') == args.split]
    if not frames:
        raise ValueError('Empty split')
    semantic = all(f.get('point_semantics') for f in frames)
    old = {(f.get('scene'), f['timestamp']): f for f in manifest(args.reference)} if args.reference else {}
    arrays, centres = [], []
    max_error, projections = 0., 0
    for frame in frames:
        calib = calibration_for(args.data, frame)
        if 'lidar2ego' not in calib:
            raise ValueError('Expected lidar2ego in calib.json')
        matrix = lidar_to_grid(calib)
        xyz, labels = read_scan(args.data / frame['lidar'], args.lidar_dim or cfg.lidar_dim,
                                args.data / frame['point_semantics'] if semantic else None, semantic=True)
        ego = transform_points(xyz, matrix)
        road = (labels == ROAD if semantic else
                ground_hits(xyz @ matrix[:3, :3].T, cfg.get('sensor_height'), cfg.get('ground_tolerance', .18)) == 1)
        road &= np.linalg.norm(xyz, axis=1) >= 1.
        arrays.append(heights(xyz[road], ego[road], lo, hi))
        if args.reference:
            reference = old[frame.get('scene'), frame['timestamp']]
            pair, error, size = reference_check(args.reference, reference, calib, xyz, ego, lo, hi)
            centres.append(pair)
            max_error = max(max_error, error)
            projections += size

    def compare(points):
        return {key: retention(z, lo[2], hi[2]) for key, z in zip(('lidar', 'ego'), points.T)}

    values = np.concatenate(arrays)
    summary = dict(split=args.split, frames=len(frames), pc_range=cfg.pc_range,
                   source='driveable_surface' if semantic else 'estimated_ground', points=compare(values))
    if args.reference:
        summary.update(legacy_visible_road_centres=compare(np.concatenate(centres)),
                       camera_projections=projections, max_abs_pixel_error=max_error)
    write_json(args.work_dir / 'ground.json', summary)
    print(summary)
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(9, 3.9), dpi=150, tight_layout=True)
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    left, right = min(lo[2] - 1, values.min() - .1), max(1., values.max() + .1)
    ax.axvspan(left, lo[2], color='#fbece6')
    ax.axvline(lo[2], color='#aa452c', linestyle='--', label=f'Grid floor {lo[2]:g} m')
    for name, series, color in zip(('lidar', 'ego'), values.T, ('#a24029', '#007766')):
        fraction = summary['points'][name]['fraction']
        ax.hist(series, bins=np.linspace(left, right, 130), color=color,
                label=f'{name.upper()}    {fraction:.3%} retained', alpha=.9)
    ax.set(xlim=(left, right), xlabel='Height above frame origin (m)', ylabel='Point count',
           title=f"{summary['source'].replace('_', ' ').title()}    /    {len(values):,} points in common XY area")
    ax.legend(frameon=False)
    fig.savefig(str(args.work_dir / 'ground.png'))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/my_car'))
    parser.add_argument('--config', default='configs/occ_ego.py')
    parser.add_argument('--lidar-dim', type=int, help='float32 columns in a binary cloud')
    parser.add_argument('--split', default='val', choices=('train', 'val', 'test', 'all'))
    parser.add_argument('--work-dir', type=Path, default=Path('build/ego/audit'))
    parser.add_argument('--reference', type=Path, help='Optional matching legacy LiDAR OCC18 dataset')
    report(parser.parse_args())
