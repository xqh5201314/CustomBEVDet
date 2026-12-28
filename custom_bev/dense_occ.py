"""Extra three-class training hits. Never cast a free ray to a moved object."""
from itertools import product

import cv2
import numpy as np

from .augmentation import transform_points
from .cloud import read_scan
from .geometry import read_json
from .ground_surface import fill_ground
from .semantic_fusion import box_geometry
from .taxonomy import UNKNOWN


def boxes(root, frame):
    """Also mask untracked and yaw-less boxes, but never move their points."""
    path = frame.get('occ_boxes') or frame.get('anns')
    if not path:
        return None
    result, seen = [], set()
    for obj in read_json(root / path):
        track = obj.get('track_id')
        if track is not None:
            if track in seen:
                raise ValueError(f'Duplicate track_id {track}')
            seen.add(track)
        unknown = obj.get('yaw') is None and 'box2lidar' not in obj
        pose, size = box_geometry(dict(obj, yaw=0.) if unknown else obj)
        if unknown:
            size[:2] = np.linalg.norm(size[:2])
            track = None
        result.append((track, obj.get('category'), pose, size))
    return result


def footprint(objects, matrix, shape, lower, step):
    """Exclude the current object footprints even where no LiDAR ray hit them."""
    mask = np.zeros(shape, np.uint8)
    corners = np.array(list(product([-1., 1.], repeat=3)))
    for _, _, pose, size in objects or ():
        xyz = transform_points(corners * (.5 * size + .10), matrix @ pose)
        xy = np.floor((xyz[:, :2] - lower[:2]) / step[:2]).astype(np.int32)
        cv2.fillConvexPoly(mask, cv2.convexHull(xy), 1)
    return mask.astype(bool)


def compensate(xyz, labels, old, current, pose):
    """Return static and matched foreground endpoints in reference LiDAR."""
    # Missing annotations do not certify any obstacle as static.
    background = labels == 1 if old is None or current is None else np.ones(len(xyz), bool)
    targets = {t: (c, p, s) for t, c, p, s in current or () if t is not None}
    moved = []
    assigned = np.zeros(len(xyz), bool)
    aligned = 0
    for track, category, box, size in old or ():
        offset = xyz - box[:3, 3]
        # Cheap bounding sphere before testing the oriented box.
        near = np.flatnonzero((offset * offset).sum(1) <= np.sum((size / 2 + .18) ** 2))
        local = offset[near] @ box[:3, :3]
        background[near[(np.abs(local) <= size / 2 + .18).all(1)]] = False
        if track not in targets or targets[track][0] != category:
            continue
        _, destination, extent = targets[track]
        keep = ((labels[near] == 2) & ~assigned[near] &
                (np.abs(local) <= np.minimum(size, extent) / 2 + .04).all(1))
        if keep.any():
            assigned[near[keep]] = True
            moved.append(transform_points(local[keep], destination))
            aligned += 1
    aligned_xyz = np.concatenate(moved) if moved else np.empty((0, 3))
    return transform_points(xyz[background], pose), labels[background], aligned_xyz, aligned


def fuse(ds, index, matrix, scale, reference, points, hits):
    frame = ds.records[index][0]
    current = boxes(ds.root, frame)
    mask = footprint(current, matrix, reference.shape[1:], ds.lower, ds.step)
    history = ds.history.get(index, [])
    stats = dict(reference_free=int((reference == 0).sum()),
                 reference_occupied=int(np.isin(reference, (1, 2)).sum()),
                 sweeps_used=len(history), history_free=0, aligned_instances=0,
                 aligned_dynamic_points=0, discarded_points=0)
    # Source 1 current, 2 static, 3 motion-compensated, 4 interpolated.
    source = (reference != UNKNOWN).astype('u1')
    target = reference.copy()
    support, classes = [points[hits == 1]], [hits[hits == 1]]
    votes = np.zeros_like(reference)
    for scan, pose in history:
        xyz, labels = read_scan(ds.root / scan['lidar'], ds.lidar_dim, ds._label_path(scan))
        labels = ds._classify(xyz, labels, index, pose)
        valid = (labels != UNKNOWN) & (np.linalg.norm(xyz, axis=1) >= 1.)
        bg, cls, fg, matched = compensate(xyz[valid], labels[valid], boxes(ds.root, scan), current, pose)
        stats['aligned_dynamic_points'] += len(fg)
        stats['aligned_instances'] += matched
        stats['discarded_points'] += int(valid.sum()) - len(fg) - len(bg)
        for moving, cloud in ((False, bg), (True, fg)):
            if not len(cloud):
                continue
            xyz_grid = transform_points(cloud, matrix)
            cell = np.floor((xyz_grid - ds.lower) / ds.step).astype(int)
            ok = ((cell >= 0) & (cell < ds.shape)).all(1)
            x, y, z = cell[ok].T
            if moving:
                votes[z, y, x] |= 4
            else:
                allowed = ~mask[y, x]
                values = cls[ok][allowed]
                np.bitwise_or.at(votes, (z[allowed], y[allowed], x[allowed]), values)
                support.append(xyz_grid[ok][allowed][values == 1])
                classes.append(values[values == 1])

    # Reject contradictory evidence and preserve all current observations, including free.
    unknown = source == 0
    for vote, label, kind in ((1, 1, 2), (2, 2, 2), (4, 2, 3)):
        take = unknown & (votes == vote)
        target[take], source[take] = label, kind
    conflict = unknown & ~np.isin(votes, (0, 1, 2, 4))
    stats.update(conflicts=int(conflict.sum()), static_voxels=int((source == 2).sum()),
                 dynamic_voxels=int((source == 3).sum()), surface_filled=0)
    stats['history_occupied'] = stats['static_voxels'] + stats['dynamic_voxels']
    if ds.fill_weight:
        added = fill_ground(target, np.concatenate(support), np.concatenate(classes),
                            ds.lower, ds.step, ds.ground_radius * scale, blocked=mask | conflict.any(0))
        source[added] = 4
        stats['surface_filled'] = int(added.sum())
    weights = np.array([0., 1., ds.history_weight, ds.history_weight, ds.fill_weight], 'f4')
    return target, weights[source], stats, source
