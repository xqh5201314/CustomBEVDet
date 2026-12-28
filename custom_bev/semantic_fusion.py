"""Align measured background and tracked instances in the reference LiDAR frame."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from .cloud import read_scan
from .geometry import read_box, read_json, rigid_matrix
from .taxonomy import DYNAMIC, SEMANTIC_CLASSES, UNKNOWN


def _key(frame):
    return frame.get('scene'), frame.get('split', 'train'), int(frame['timestamp'])


def labelled_history(root, frames, limit, max_age_us):
    """Use only earlier, distinct scans in the same scene and split."""
    if limit < 0 or max_age_us <= 0:
        raise ValueError('Invalid history window')
    path = Path(root) / 'occ_scans.json'
    scans = read_json(path) if path.is_file() else frames
    scenes, paths, records = {}, {}, {}
    buckets = defaultdict(list)
    for row in scans + frames:
        key = _key(row)
        scene, split, stamp = key
        if scene and scenes.setdefault(scene, split) != split:
            raise ValueError(f'{scene}: refusing cross-split fusion')
        source = (root / row['lidar']).resolve()
        if paths.setdefault(source, key) != key:
            raise ValueError('A LiDAR scan occurs at multiple times or in different scenes')
        if key in records:
            if any(
                row.get(k) != records[key].get(k)
                for k in ('lidar', 'point_semantics', 'occ_boxes', 'lidar2world')
            ):
                raise ValueError(f'{key}: conflicting labelled scans')
            continue
        records[key] = row
        if scene and 'lidar2world' in row:
            rigid_matrix(row['lidar2world'], 'lidar2world')
            buckets[scene, split].append(row)
    for bucket in buckets.values():
        bucket.sort(key=lambda s: int(s['timestamp']), reverse=True)
    for frame in frames:
        scene, split, stamp = _key(frame)
        if limit and scene and 'lidar2world' in frame:
            yield [s for s in buckets[scene, split] if 0 < stamp - int(s['timestamp']) <= max_age_us][
                :limit
            ]
        else:
            yield []


def _moving_class(category):
    if category in SEMANTIC_CLASSES:
        k = SEMANTIC_CLASSES.index(category)
        return k if k in DYNAMIC else None
    if category.startswith('human.pedestrian.'):
        return (
            7
            if category.split('.')[-1] in ('adult', 'child', 'police_officer', 'construction_worker')
            else 0
        )
    if category.startswith('vehicle.'):
        kind = category.split('.')[1]
        if kind == 'construction':
            return 5
        return SEMANTIC_CLASSES.index(kind) if kind in SEMANTIC_CLASSES else 0
    return 0 if category == 'animal' else None


def box_geometry(obj):
    instance = obj.get('track_id')
    if 'box2lidar' in obj:
        pose = rigid_matrix(obj['box2lidar'], 'box2lidar')
        size = np.asarray(obj['size'], dtype=np.float64)
    else:
        box = read_box(obj)
        if not np.isfinite(box[6]):
            raise ValueError(f'Missing yaw for track {instance}')
        c, s = np.cos(box[6]), np.sin(box[6])
        pose = np.eye(4)
        pose[:2, :2] = [[c, -s], [s, c]]
        pose[:3, 3], size = box[:3], box[3:6]
    if size.shape != (3,) or not np.all(np.isfinite(size) & (size > 0)):
        raise ValueError(f'Invalid LWH of track {instance}')
    return pose, size


def tracks(root, frame):
    """Full SE(3) box poses when available, upright LWH/yaw as a fallback."""
    path = frame.get('occ_boxes') or frame.get('anns')
    result = {}
    for obj in read_json(root / path) if path else []:
        instance = obj.get('track_id')
        label = _moving_class(obj.get('category', ''))
        if instance is None or label is None:
            continue
        if instance in result:
            raise ValueError(f'Duplicate track_id {instance}')
        pose, size = box_geometry(obj)
        result[instance] = (pose, size, label)
    return result


def assign_instances(points, labels, boxes):
    """Select the closest compatible box in normalized local coordinates."""
    groups = np.zeros(len(points), np.int32)
    groups[np.isin(labels, DYNAMIC)] = -1  # unmatched moving points cannot become static
    cost = np.full(len(points), np.inf)
    for j, (pose, size, label) in enumerate(boxes.values(), 1):
        ids = np.flatnonzero(labels == label)
        local = (points[ids] - pose[:3, 3]) @ pose[:3, :3]
        d = np.max(np.abs(local) / (0.5 * size + 0.12), axis=1)
        better = (d <= 1.0) & (d < cost[ids])
        groups[ids[better]] = j
        cost[ids[better]] = d[better]
    return groups


def read_labelled(root, frame, dim):
    if not frame.get('point_semantics'):
        raise ValueError(f'{frame["timestamp"]}: missing point_semantics, export with --lidarseg')
    xyz, labels = read_scan(root / frame['lidar'], dim, root / frame['point_semantics'], semantic=True)
    keep = (labels != UNKNOWN) & (np.linalg.norm(xyz, axis=1) >= 1.0)
    return xyz[keep], labels[keep]


def accumulate(root, frame, history, dim):
    """Return coordinates, IDs, real/aligned sensor origins, instance groups and counts.

    Historical dynamic endpoints are moved with their own box. Never cast a ray
    to a motion-compensated endpoint from a different sensor origin.
    """
    reference = tracks(root, frame)
    ids = {track: i for i, track in enumerate(reference, 1)}
    xyz, labels = read_labelled(root, frame, dim)
    if not len(xyz):
        raise ValueError('Empty reference after filtering ignored points')
    groups = assign_instances(xyz, labels, reference)
    chunks = [(xyz, labels, np.zeros_like(xyz), groups)]
    stats = dict(
        current_points=len(xyz),
        past_scans=len(history),
        static_points=0,
        aligned_dynamic_points=0,
        discarded_dynamic_points=0,
        aligned_instances=0,
    )
    if any('sweep2lidar' not in scan for scan in history):
        world2ref = np.linalg.inv(rigid_matrix(frame['lidar2world'], 'lidar2world'))
    for source in history:
        if _key(source)[:2] != _key(frame)[:2] or _key(source)[2] >= _key(frame)[2]:
            raise ValueError('Past scans must be earlier and in the same scene and split')
        points, sem = read_labelled(root, source, dim)
        boxes = tracks(root, source)
        group = assign_instances(points, sem, boxes)
        # 'others' may include small moving objects with no reliably tracked ID.
        static = (group == 0) & (sem != 0)
        pose = (rigid_matrix(source['sweep2lidar'], 'sweep2lidar') if 'sweep2lidar' in source
                else world2ref @ rigid_matrix(source['lidar2world'], 'lidar2world'))
        moved = points[static] @ pose[:3, :3].T + pose[:3, 3]
        chunks.append((moved, sem[static], np.broadcast_to(pose[:3, 3], moved.shape), group[static]))
        stats['static_points'] += len(moved)
        stats['discarded_dynamic_points'] += int((group != 0).sum())
        for i, (track, (box, _, label)) in enumerate(boxes.items(), 1):
            if track not in reference or reference[track][2] != label:
                continue
            take = group == i
            if not take.any():
                continue
            motion = reference[track][0] @ np.linalg.inv(box)
            moved = points[take] @ motion[:3, :3].T + motion[:3, 3]
            chunks.append(
                (
                    moved,
                    sem[take],
                    np.broadcast_to(motion[:3, 3], moved.shape),
                    np.full(len(moved), ids[track], np.int32),
                )
            )
            stats['aligned_dynamic_points'] += len(moved)
            stats['discarded_dynamic_points'] -= len(moved)
            stats['aligned_instances'] += 1
    merged = [np.concatenate(a) for a in zip(*chunks)]
    return (*merged, stats)
