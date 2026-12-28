"""Ordered input views and camera-frustum supervision in the active 3D grid."""
import numpy as np
from PIL import Image

from .geometry import calibration_for, camera


def camera_names(names):
    if names is None:
        return None
    if (not isinstance(names, (list, tuple)) or not names or
            any(not isinstance(name, str) or not name.strip() for name in names)
            or len(names) != len(set(names))):
        raise ValueError('Camera names must be a non-empty list of unique strings')
    return list(names)


def view_options(config):
    """Keep legacy datasets strict about the complete camera rig."""
    return dict(select_cameras=config.get('cameras') is not None,
                supervision_cameras=config.get('supervision_cameras', config.get('cameras')))


def projections(root, frame, names, calib=None):
    if not names:
        return []
    if calib is None:
        calib = calibration_for(root, frame)
    views = []
    for name in names:
        k, pose = camera(calib, name)
        with Image.open(root / frame['cams'][name]) as im:
            width, height = im.size
        views.append((k @ np.linalg.inv(pose)[:3], width, height))
    return views


def in_view(xyz, views):
    """Union of half-open pinhole frusta. This does not test occlusion."""
    if not views:
        return np.ones(len(xyz), dtype=bool)
    visible = np.zeros(len(xyz), dtype=bool)
    for matrix, width, height in views:
        u, v, z = (xyz @ matrix[:, :3].T + matrix[:, 3]).T
        visible |= (z > 0) & (u >= 0) & (u < width * z) & (v >= 0) & (v < height * z)
    return visible


def view_objects(items, views):
    if not items or not views:
        return items
    mask = in_view(np.asarray([obj['translation'] for obj in items], np.float32), views)
    return [obj for obj, keep in zip(items, mask) if keep]


def mask_voxels(target, lower, step, views):
    """Set known ZYX cells outside supervision to ignore, using XYZ voxel centers."""
    if views:
        zyx = np.argwhere(target != 255)
        xyz = lower + (zyx[:, ::-1] + .5) * step
        target[tuple(zyx[~in_view(xyz, views)].T)] = 255
