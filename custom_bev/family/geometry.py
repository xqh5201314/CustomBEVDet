"""Six-view inputs in the selected Ego or legacy LiDAR grid."""
from pathlib import Path

import cv2
import numpy as np
import torch

from ..geometry import calibration_for, camera, grid_frame, lidar_to_grid, manifest, rigid_matrix
from .ops import depth_bins


def _sequence(frame):
    return frame.get('split', 'train'), frame.get('scene') or ''


def pairs(root, split, max_gap_us=1000000, adj_num=1):
    """Chronological frames with prior frames newest first, bounded by scene and gap."""
    if max_gap_us <= 0:
        raise ValueError('max_gap_us must be positive')
    result, history = [], []
    for frame in sorted(manifest(root), key=lambda f: (_sequence(f), int(f['timestamp']))):
        part, scene = _sequence(frame)
        if split != 'all' and part != split:
            continue
        if history and (not scene or _sequence(history[0]) != (part, scene)
                        or int(frame['timestamp']) - int(history[0]['timestamp']) > max_gap_us):
            history = []
        previous = (history if adj_num > 1 else history[0]) if history else None
        result.append((frame, previous))
        history = [frame] + history[:adj_num - 1] if adj_num else []
    return result


def _motion(frame, previous):
    if (not frame.get('scene') or _sequence(previous) != _sequence(frame)
            or int(previous['timestamp']) >= int(frame['timestamp'])):
        raise ValueError('History must be earlier and in the same scene and split')
    if 'curr2prev' in frame:
        return rigid_matrix(frame['curr2prev'], 'curr2prev')
    if 'lidar2world' not in frame or 'lidar2world' not in previous:
        raise ValueError(f"{frame['timestamp']}: temporal input needs lidar2world in both "
                         "frames or curr2prev in the current frame")
    return np.linalg.solve(rigid_matrix(previous['lidar2world'], 'lidar2world'),
                           rigid_matrix(frame['lidar2world'], 'lidar2world'))


def _motions(root, frame, previous, count):
    """Map current XYZ to each history slot before reducing to the grid plane."""
    if previous is None:
        return np.tile(np.eye(4), (count, 1, 1))
    records = previous if isinstance(previous, list) else [previous]
    if not 1 <= len(records) <= count:
        raise ValueError(f'Expected between 1 and {count} history frames')
    transforms, motion = [], np.eye(4)
    # curr2prev and lidar2world describe LiDAR poses. Conjugate into
    # the model frame before taking the planar part or computing stereo.
    reference = calibration_for(root, frame)
    grid_to_lidar = np.linalg.inv(lidar_to_grid(reference))
    for older in records:
        motion = _motion(frame, older) @ motion
        past = calibration_for(root, older)
        if grid_frame(past) != grid_frame(reference):
            raise ValueError('Cannot mix Ego and LiDAR frames in temporal inputs')
        transforms.append(lidar_to_grid(past) @ motion @ grid_to_lidar)
        frame = older
    # adjFrame in the SDK initializes all slots with the first frame.
    return np.stack(transforms + [transforms[-1]] * (count - len(records)))


def _image(path, profile):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f'Cannot read image {path}')
    sh, sw = image.shape[:2]
    h, w = profile.size
    scale = np.float32(max(h / sh, w / sw))
    # All shipped profiles crop the lower, horizontally centered window.
    top, left = (profile.crop if (sh, sw) == (900, 1600)
                 else (round(sh * scale) - h, (round(sw * scale) - w) // 2))
    if profile.sampling == 'nearest':
        # CUDA roundf rounds nonnegative ties up.
        y = np.floor(np.arange(h, dtype=np.float32) / scale + top / scale + .5)
        x = np.floor(np.arange(w, dtype=np.float32) / scale + left / scale + .5)
        pixels = image[np.ix_(y.clip(0, sh - 1).astype(int),
                              x.clip(0, sw - 1).astype(int))].astype(np.float32)
    elif profile.sampling == 'bilinear':
        # Match the half-pixel sampling in preprocess.cu without uint8 rounding.
        def axis(length, crop, limit):
            pos = (np.arange(length) + .5) * np.float32(1 / scale) + np.float32(crop / scale - .5)
            pos = pos.astype(np.float32).clip(0, limit - 1)
            lo = pos.astype(np.int32)
            return lo, np.minimum(lo + 1, limit - 1), (pos - lo).astype(np.float32)

        y0, y1, wy = axis(h, top, sh)
        x0, x1, wx = axis(w, left, sw)

        def row(y):
            first = image[np.ix_(y, x0)].astype(np.float32)
            return first + (image[np.ix_(y, x1)] - first) * wx[:, None]

        upper = row(y0)
        pixels = upper + (row(y1) - upper) * wy[:, None, None]
    else:
        raise ValueError(f'Invalid sampling mode {profile.sampling}')
    # The SDK normalizes BGR directly, including when it decodes RGB JPEGs.
    pixels -= np.array([123.675, 116.28, 103.53], np.float32)
    pixels /= np.array([58.395, 57.12, 57.375], np.float32)
    return pixels.transpose(2, 0, 1), (scale, top, left)


def _inverse3(matrix):
    # Match Eigen's float32 cofactor inverse at voxel boundaries. NumPy's
    # linalg.inv promotes the matrix to double before rounding it back.
    adjugate = np.cross(matrix[[1, 2, 0]], matrix[[2, 0, 1]]).T
    return adjugate * (np.float32(1) / (matrix[:, 0] @ adjugate[0]))


def _project(matrix, points):
    # Keep Eigen's three-term summation order regardless of the BLAS backend.
    x, y, z = np.moveaxis(points, -1, 0)
    return np.stack([a * x + (b * y + c * z) for a, b, c in matrix], axis=-1)


def _ranks(profile, intrinsics, extrinsics, crops):
    """Build unpadded rank and interval vectors in SDK (camera, depth, y, x) order."""
    h, w = profile.size
    fh, fw = h // 16, w // 16
    start, end, step = profile.depth
    count = round((end - start) / step)
    depth = depth_bins(start, end, step, count, profile.sid, 'cpu').numpy()[:, None, None]
    u = np.arange(fw, dtype=np.float32) * (w - 1) / (fw - 1)
    v = np.arange(fh, dtype=np.float32)[:, None] * (h - 1) / (fh - 1)
    origin = np.array(profile.bounds[:3], np.float32)
    spacing = np.array([profile.step, profile.step, profile.z_step], np.float32)
    nx, ny, nz = np.rint((profile.bounds[3:] - origin) / spacing).astype(np.int32)
    hw = fh * fw
    indices, cells = [], []
    points = np.empty((count, fh, fw, 3), np.float32)
    points[..., 2] = depth
    for i, (k, pose, (scale, top, left)) in enumerate(zip(intrinsics, extrinsics, crops)):
        inv_scale = np.float32(1) / scale
        points[..., 0] = ((u + left) * inv_scale) * depth
        points[..., 1] = ((v + top) * inv_scale) * depth
        xyz = _project(_inverse3(k.astype(np.float32)), points)
        pose = pose.astype(np.float32)
        xyz = _project(pose[:3, :3], xyz) + pose[:3, 3]
        # InitViewTransformer uses C++ casts (truncate toward zero) before clipping.
        x, y, z = ((xyz.reshape(-1, 3) - origin) / spacing).astype(np.int32).T
        keep = np.flatnonzero((x >= 0) & (x < nx) & (y >= 0) & (y < ny)
                              & (z >= 0) & (z < nz)).astype(np.int32)
        indices.append(keep + i * count * hw)
        cells.append((z[keep] * ny + y[keep]) * nx + x[keep])

    cells = np.concatenate(cells)
    order = np.argsort(cells, kind='stable')
    bev = cells[order]
    ranks_depth = np.concatenate(indices)[order]
    ranks_feat = ranks_depth // (count * hw) * hw + ranks_depth % hw
    edges = np.flatnonzero(np.diff(bev)) + 1
    bounds = np.r_[0, edges, len(bev)].astype(np.int32) if len(bev) else np.zeros(1, np.int32)
    return dict(ranks_depth=torch.from_numpy(ranks_depth), ranks_feat=torch.from_numpy(ranks_feat),
                ranks_bev=torch.from_numpy(bev), interval_starts=torch.from_numpy(bounds[:-1]),
                interval_lengths=torch.from_numpy(np.diff(bounds)))


def _calibration(root, frame, cameras):
    calibration = calibration_for(root, frame)
    if not all(name in calibration for name in cameras):
        raise ValueError(f'Missing camera calibration for {set(cameras) - set(calibration)}')
    intrinsics, extrinsics = zip(*(camera(calibration, name) for name in cameras))
    return np.stack(intrinsics), np.stack(extrinsics)


def prepare(root, frame, profile, previous=None):
    """Prepare one six-camera graph input. The model supplies cached features."""
    root = Path(root)
    cameras = profile.cameras
    if len(cameras) != 6 or len(set(cameras)) != 6 or set(frame['cams']) != set(cameras):
        raise ValueError(f'Expected six cameras {cameras}, got {list(frame["cams"])}')
    if len(profile.size) != 2 or any(s < 32 or s % 16 for s in profile.size):
        raise ValueError('Input height and width must be multiples of 16 and at least 32')
    k, pose = _calibration(root, frame, cameras)
    if profile.temporal:
        motions = _motions(root, frame, previous, profile.adj_num)
    images, crops = zip(*(_image(root / frame['cams'][name], profile) for name in cameras))
    inputs = _ranks(profile, k, pose, crops)
    inputs['img'] = torch.from_numpy(np.ascontiguousarray(np.stack(images)))
    if profile.cam_params:
        params = np.empty((6, 27), np.float32)
        for row, intrinsic, extrinsic, (scale, top, left) in zip(params, k, pose, crops):
            row[:4] = intrinsic[[0, 1, 0, 1], [0, 1, 2, 2]]
            row[4:10] = [scale, 0, -left, 0, scale, -top]
            row[10:15] = [1, 0, 0, 1, 1]
            row[15:] = extrinsic[:3].reshape(-1)
        inputs['cam_params'] = torch.from_numpy(params[None])
    if profile.temporal:
        grid = np.array([[profile.step, 0, profile.bounds[0]],
                         [0, profile.step, profile.bounds[1]], [0, 0, 1]])
        planar = motions[:, [0, 1, 3]][:, :, [0, 1, 3]]
        affine = np.linalg.solve(grid, planar @ grid)
        inputs['transforms'] = torch.tensor(affine[:, :2].reshape(1, -1, 6), dtype=torch.float32)
        inputs['flag'] = torch.tensor([[int(previous is not None)]], dtype=torch.int32)
    if profile.stereo:
        if previous is None:
            sensor = np.tile(np.eye(4), (6, 1, 1))
        else:
            last = previous[0] if isinstance(previous, list) else previous
            _, prev_pose = _calibration(root, last, cameras)
            sensor = np.linalg.solve(prev_pose, motions[0] @ pose)
        inputs['curr2adjsensor'] = torch.tensor(sensor[None], dtype=torch.float32)
    return inputs
