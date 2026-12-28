"""Audit added training labels and independently withhold a past LiDAR scan."""
import argparse
from collections import Counter
from pathlib import Path

import mmcv
import numpy as np

from custom_bev.augmentation import transform_points
from custom_bev.geometry import write_json
from custom_bev.occupancy import RayOccupancyDataset
from custom_bev.semantic_fusion import accumulate
from custom_bev.voxel_geometry import add_returns


def holdout(ds, index, frame):
    """Compare only voxels where the withheld scan has a classified endpoint.

    The closest scan supplies no observations to the reduced training target.
    Its semantic endpoints are registered using the same odometry and tracks.
    """
    history = ds.history.get(index)
    if not history or not frame.get('point_semantics') or not history[0][0].get('point_semantics'):
        return Counter()
    scan, pose = history[0]
    held = dict(scan, scene=frame.get('scene'), split='train', sweep2lidar=pose)
    xyz, sem, _, _, stats = accumulate(ds.root, frame, [held], ds.lidar_dim)
    n = stats['current_points']
    truth = np.full(ds.shape[::-1], 255, np.uint8)
    points = transform_points(xyz[n:], ds.lidar_transforms[index])
    hits = np.where(np.isin(sem[n:], [11, 12, 13]), 1, 2).astype('u1')
    add_returns(truth, points, hits, ds.lower, ds.step)
    try:
        ds.history[index] = history[1:]
        item = ds.training_preview(index)
    finally:
        ds.history[index] = history
    counts = Counter(held_scans=1)
    for kind, name in enumerate(('static', 'dynamic', 'surface'), 2):
        overlap = (item['occ_source'] == kind) & (truth != 255)
        counts[name + '_checked'] = int(overlap.sum())
        counts[name + '_matched'] = int((item['occ'].numpy()[overlap] == truth[overlap]).sum())
    return counts


def render(path, reference, target, source, ds):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    fig = Figure(figsize=(12, 4.9), dpi=150)
    FigureCanvasAgg(fig)
    colors = np.array([[243, 246, 249], [25, 147, 114], [35, 65, 103],
                       [64, 122, 196], [211, 84, 37], [26, 166, 136]], 'u1')

    def project(grid):
        return np.where((grid == 2).any(0), 2, (grid == 1).any(0).astype(int))

    additions = np.where((source == 3).any(0), 4,
                         np.where((source == 4).any(0), 5, 3 * (source == 2).any(0)))
    axes = fig.subplots(1, 3)
    lo, hi = np.asarray(ds.pc_range).reshape(2, 3)
    for ax, pixels, title in zip(axes, (project(reference), project(target), additions),
                                 ('Current scan', 'Training target', 'Added supervision')):
        ax.imshow(colors[pixels[::-1, ::-1]], extent=(-hi[1], -lo[1], lo[0], hi[0]), interpolation='nearest')
        ax.set_title(title, loc='left', weight='bold')
        ax.set_xlabel('Right (m)')
        ax.scatter([0], [0], color='#111111', marker='^', s=20)
    axes[0].set_ylabel('Forward (m)')
    for ax, ids, names in ((axes[0], (1, 2), ('Ground', 'Obstacle')),
                           (axes[2], (3, 4, 5), ('Static', 'Tracked', 'Ground fill'))):
        ax.legend(handles=[Patch(color=colors[i] / 255., label=label) for i, label in zip(ids, names)],
                  loc='upper center', bbox_to_anchor=(.5, -.17), frameon=False, ncol=len(names), fontsize=9)
    fig.tight_layout()
    fig.savefig(str(path), bbox_inches='tight')


def audit(args):
    cfg = mmcv.Config.fromfile(args.config)
    ds = RayOccupancyDataset(
        root=args.data, split='train', classes=cfg.classes, input_size=cfg.input_size, training=True,
        pc_range=cfg.pc_range, bev_step=cfg.bev_step, z_bins=cfg.z_bins, lidar_dim=cfg.lidar_dim,
        occ_mode='three', dense_occ=True, occ_sweeps=cfg.occ_sweeps, max_age_us=cfg.max_age_us,
        sensor_height=cfg.sensor_height, ground_tolerance=cfg.ground_tolerance,
        ground_radius=cfg.ground_radius, history_weight=cfg.history_weight, fill_weight=cfg.fill_weight)
    totals, held, rows = Counter(), Counter(), []
    if not 0 <= args.index < len(ds):
        raise ValueError('Select an index inside the train split')
    args.work_dir.mkdir(parents=True, exist_ok=True)
    for i, (frame, *_) in enumerate(ds.records):
        item = ds.training_preview(i)
        old, target, src = item['occ_reference'], item['occ'].numpy(), item['occ_source']
        if (not np.array_equal(target[old != 255], old[old != 255])
                or not np.array_equal(old == 0, target == 0)
                or not np.array_equal(src == 1, old != 255)
                or not np.array_equal(src == 0, target == 255)):
            raise ValueError(f'Changed a measured voxel or added unsupported free space at {i}')
        stats = dict(item['img_metas']['occ_stats'])
        for k, name in ((1, 'ground'), (2, 'obstacle')):
            stats['current_' + name] = int((old == k).sum())
            stats['dense_' + name] = int((target == k).sum())
        totals.update(stats)
        held.update(holdout(ds, i, frame))
        rows.append(dict(index=i, timestamp=frame['timestamp'], scene=frame.get('scene'), **stats))
        if i == args.index:
            render(args.work_dir / 'comparison.png', old, target, src, ds)
            np.savez_compressed(str(args.work_dir / 'example.npz'), reference=old, target=target,
                                source=src, weight=item['occ_weight'].numpy(), coordinate_frame='ego',
                                layout='ZYX', timestamp=frame['timestamp'], lower_xyz=ds.lower,
                                step_xyz=ds.step, lidar_to_grid=ds.lidar_transforms[i])
    summary = dict(train_frames=len(ds), counts=totals, held_out_endpoint_check=held,
                   preview_index=args.index, measured_changes=0, rows=rows)
    write_json(args.work_dir / 'dense.json', summary)
    print(dict(totals))
    print(dict(held))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/my_car_dense'))
    parser.add_argument('--config', default='configs/occ_ego_dense.py')
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--work-dir', type=Path, default=Path('build/dense/audit'))
    audit(parser.parse_args())
