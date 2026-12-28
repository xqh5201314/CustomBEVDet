"""Sensor inputs use LiDAR XYZ. A lidar2ego calibration selects the vehicle grid."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np


def read_json(path):
    with Path(path).open(encoding='utf-8') as f:
        return json.load(f)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write('\n')


def manifest(root):
    frames = read_json(Path(root) / 'frames.json')
    if not isinstance(frames, list) or not frames:
        raise ValueError('frames.json must be a non-empty array')
    scenes, keys, images = {}, set(), set()
    for i, frame in enumerate(frames):
        split = frame.get('split', 'train')
        scene = frame.get('scene')
        if split not in ('train', 'val', 'test'):
            raise ValueError(f'frame {i}: invalid split {split}')
        if scene and scenes.setdefault(scene, split) != split:
            raise ValueError(f'Scene {scene} occurs in multiple splits')
        key = (scene, frame['timestamp'])
        if key in keys:
            raise ValueError(f'Duplicate frame {key}')
        keys.add(key)
        cams = frame['cams']
        if not cams:
            raise ValueError(f'{key}: no images')
        for path in cams.values():
            if path in images:
                raise ValueError(f'{key}: duplicate image {path}')
            images.add(path)
    return frames


def array(value, shape, field):
    data = np.asarray(value, dtype=np.float64)
    if data.shape != shape or not np.isfinite(data).all():
        raise ValueError(f'{field} must be finite with shape {shape}, got {value}')
    return data


def transform(record):
    """nuScenes-style sensor -> ego or ego -> global transform, wxyz."""
    from pyquaternion import Quaternion
    q = array(record['rotation'], (4,), 'rotation')
    if abs(np.linalg.norm(q) - 1) > 1e-2:
        raise ValueError(f'Expected normalized [w,x,y,z], got {q}')
    matrix = np.eye(4)
    matrix[:3, :3] = Quaternion(q).rotation_matrix
    matrix[:3, 3] = array(record['translation'], (3,), 'translation')
    return matrix


def rigid_matrix(value, name):
    mat = array(value, (4, 4), name)
    rot = mat[:3, :3]
    if (not np.allclose(mat[3], [0, 0, 0, 1], atol=1e-5)
            or not np.allclose(rot.T @ rot, np.eye(3), atol=2e-3)
            or not np.isclose(np.linalg.det(rot), 1, atol=2e-3)):
        raise ValueError(f'{name}: invalid rigid extrinsic (check rotation/handedness)')
    return mat


@lru_cache(maxsize=8)
def _calibration_file(path, modified_ns, size):
    return read_json(path)


def calibration_for(root, frame, optional=False):
    """One flat file for a fixed rig, or direct matrices per timestamp for asynchronous data."""
    path = Path(root) / frame.get('calib', 'calib.json')
    try:
        stat = path.stat()
    except FileNotFoundError:
        if optional and 'calib' not in frame and not frame.get('cams'):
            return {}
        raise
    data = _calibration_file(path, stat.st_mtime_ns, stat.st_size)
    if 'by_timestamp' in data:
        key = str(frame['timestamp'])
        if key not in data['by_timestamp']:
            raise ValueError(f'{path}: missing calibration for {key}')
        data = data['by_timestamp'][key]
    return data


def grid_frame(calibration):
    return 'ego' if 'lidar2ego' in calibration else 'lidar'


def lidar_to_grid(calibration):
    if 'lidar2ego' not in calibration:
        return np.eye(4)
    return rigid_matrix(calibration['lidar2ego'], 'lidar2ego')


def camera(calibration, name):
    """Return K and camera -> selected grid. All transforms use column vectors."""
    cam = calibration[name]
    k = array(cam['camera_intrinsic'], (3, 3), 'camera_intrinsic')
    if (k[0, 0] <= 0 or k[1, 1] <= 0 or not np.allclose(k[2], [0, 0, 1])
            or abs(np.linalg.det(k)) < 1e-8):
        raise ValueError(f'{name}: invalid pinhole camera_intrinsic')
    if sum(key in cam for key in ('cam2lidar', 'lidar2cam', 'cam2ego')) > 1:
        raise ValueError(f'{name}: specify only one extrinsic direction')
    to_grid = lidar_to_grid(calibration)
    if 'cam2ego' in cam:
        if 'lidar2ego' not in calibration:
            raise ValueError(f'{name}: cam2ego requires lidar2ego')
        return k, rigid_matrix(cam['cam2ego'], 'cam2ego')
    if 'cam2lidar' in cam:
        mat = array(cam['cam2lidar'], (4, 4), 'cam2lidar')
    elif 'lidar2cam' in cam:
        mat = np.linalg.inv(array(cam['lidar2cam'], (4, 4), 'lidar2cam'))
    else:
        mat = np.linalg.inv(transform(calibration['LIDAR_TOP'])) @ transform(cam)
    return k, to_grid @ rigid_matrix(mat, name)


def grid_annotations(root, frame):
    """On-disk annotations stay in LiDAR. Both detection loaders and scorers use this."""
    from .augmentation import transform_boxes
    objects = read_json(Path(root) / frame['anns'])
    if not isinstance(objects, list):
        raise ValueError('annotations must be a list. Use [] for an empty scene.')
    calib = calibration_for(root, frame, optional=True)
    if not objects or 'lidar2ego' not in calib:
        return objects
    raw = np.stack([read_box(obj, np.float64) for obj in objects])
    boxes = transform_boxes(raw, lidar_to_grid(calib))
    result = []
    for obj, box in zip(objects, boxes):
        transformed = dict(obj, translation=box[:3].tolist())
        if obj.get('yaw') is not None:
            transformed['yaw'] = float(box[6])
        if obj.get('velocity') is not None:
            transformed['velocity'] = box[7:].tolist()
        result.append(transformed)
    return result


def check_grid_frame(data, expected, path, lidar_transform=None):
    # Pre-Ego targets are always LiDAR targets, even for the same tensor dimensions.
    actual = data['coordinate_frame'].item() if 'coordinate_frame' in data else 'lidar'
    if actual == expected == 'ego' and lidar_transform is not None and 'lidar_to_grid' in data:
        if not np.allclose(rigid_matrix(data['lidar_to_grid'], 'lidar_to_grid'), lidar_transform, atol=1e-6):
            raise ValueError(f'{path}: changed lidar2ego. Regenerate labels.')
    if actual != expected:
        raise ValueError(f'{path}: OCC coordinate frame {actual} != {expected}. Regenerate labels.')


def read_box(obj, dtype=np.float32):
    center = array(obj['translation'], (3,), 'translation')
    size = array(obj['size'], (3,), 'size')
    if np.any(size <= 0):
        raise ValueError(f'Expected positive [length,width,height], got {size}')
    yaw = np.nan if obj.get('yaw') is None else float(array(obj['yaw'], (), 'yaw'))
    if abs(yaw) > 2 * np.pi + 1e-4:
        raise ValueError('Use radians for yaw, normalized to [-2pi,2pi]')
    vel = ([np.nan, np.nan] if obj.get('velocity') is None
           else array(obj['velocity'], (2,), 'velocity'))
    return np.r_[center, size, yaw, vel].astype(dtype)


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def swap_box_convention(boxes):
    """Involution: public LWH/CCW <-> mmdet3d 0.17.1 WLH/clockwise.

    This changes neither the origin nor the velocities. The origin change is
    handled by LiDARInstance3DBoxes and its gravity_center property.
    """
    out = boxes.copy()
    out[:, [3, 4]] = boxes[:, [4, 3]]
    known = np.isfinite(boxes[:, 6])
    out[known, 6] = wrap(-boxes[known, 6] - np.pi / 2)
    return out


def corners(box):
    x, y, z, length, width, height, yaw = box[:7]
    local = np.array([[i, j, k] for k in (-1, 1)
                      for i, j in [(1, 1), (1, -1), (-1, -1), (-1, 1)]])
    local = local * [length / 2, width / 2, height / 2]
    c, s = np.cos(yaw), np.sin(yaw)
    return local @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [x, y, z]
