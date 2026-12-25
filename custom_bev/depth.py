"""Sparse camera-Z targets for the stride-16 LiftSplat frustum."""
import numpy as np


def depth_targets(points, cam2lidar, k, input_size, depth, source_k, source_size,
                  crop_k=None, visibility=None):
    """Project the unwarped reference scan. Use the nearest visible return per ray."""
    h, w = input_size
    fh, fw = h // 16, w // 16
    target = np.full((fh, fw), -1, np.int64)
    if points is None:
        return target
    # cam2lidar is the original rigid calibration, before any BEV scale/reflection.
    camera = (points - cam2lidar[:3, 3]) @ cam2lidar[:3, :3]
    camera = camera[camera[:, 2] > 0]
    rays = camera / camera[:, 2:3]
    # Do not teach a depth in a padded border exposed by image rotation.
    def pixels(intrinsic, size):
        uv = rays @ intrinsic[:2].T
        visible = ((uv >= 0) & (uv < [size[1], size[0]])).all(1)
        return uv, visible

    _, original = pixels(source_k, source_size)
    uv, inside = pixels(k, input_size)
    valid = original & inside
    if crop_k is not None:
        # A ray outside the intermediate crop may rotate back into the output canvas.
        valid &= pixels(crop_k, input_size)[1]
    if visibility is not None:
        # Exclude returns at masked pixels as well as masked feature centers.
        loc = np.rint(uv[valid]).astype(int).clip([0, 0], [w - 1, h - 1])
        valid[valid] = visibility[loc[:, 1], loc[:, 0]]
    # LiftSplat uses linspace(0, W-1, W//16), not feature cell centers at 16*i+8.
    xy = np.floor(uv[valid] * [(fw - 1) / (w - 1), (fh - 1) / (h - 1)] + .5).astype(int)
    closest = np.full((fh, fw), np.inf)
    np.minimum.at(closest, (xy[:, 1], xy[:, 0]), camera[valid, 2])
    near, far, step = depth
    known = (closest >= near) & (closest < far)
    if visibility is not None:
        ys = np.linspace(0, h - 1, fh).round().astype(int)
        xs = np.linspace(0, w - 1, fw).round().astype(int)
        known &= visibility[np.ix_(ys, xs)]
    target[known] = np.floor((closest[known] - near) / step).astype(np.int64)
    return target
