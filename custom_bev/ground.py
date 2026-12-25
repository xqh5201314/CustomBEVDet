"""Ground / non-ground return labels in the original, Z-up LiDAR frame."""
import numpy as np
from scipy.spatial import cKDTree


def lidarseg_hits(raw, names):
    """Map nuScenes *raw* point IDs by name, independent of challenge IDs."""
    result = np.full(256, 255, np.uint8)
    for key in np.unique(raw):
        name = names[int(key)]
        if name in ('noise', 'vehicle.ego'):
            continue
        result[key] = 1 if name.startswith('flat.') else 2
    return result[raw]


def ground_hits(xyz, sensor_height=None, tolerance=.18):
    """Fit a robust road plane, then correct its height with nearby low returns.

    Use one low quantile point per 2 m cell so dense vertical facades cannot
    dominate the fit. Never use global poses, boxes or future scans.
    """
    x, y, z = xyz.T
    radius = np.hypot(x, y)
    near = z[(radius >= 2.) & (radius <= 12.) & (z < -.3)]
    height = sensor_height
    if height is None:
        height = -np.percentile(near, 35) if len(near) >= 20 else 1.8
    plane = np.array([0., 0., -height])
    # Sort within cells once. The low decile is less sensitive to stray
    # points below the road than a per-cell minimum.
    gx, gy = np.floor(x / 2.), np.floor(y / 2.)
    order = np.lexsort((z, gy, gx))
    start = np.flatnonzero(np.r_[True, (np.diff(gx[order]) != 0) | (np.diff(gy[order]) != 0)])
    size = np.diff(np.r_[start, len(x)])
    ids = order[start + size // 10]
    seeds = xyz[ids].astype(np.float64)
    r = radius[ids]
    design = np.column_stack((seeds[:, :2], np.ones(len(ids))))
    for gate in (.35 + .09 * r, .42, .24, .15):
        fit = ((r >= 2.) & (r < 22.) & (size >= 3)
               & (np.abs(seeds[:, 2] - design @ plane) < gate))
        if fit.sum() < 8:
            break
        candidate, _, rank, _ = np.linalg.lstsq(design[fit], seeds[fit, 2], rcond=None)
        if (rank < 3 or np.linalg.norm(candidate[:2]) > .22
                or abs(candidate[2] + height) > .45):
            break
        plane = candidate

    residual = seeds[:, 2] - design @ plane
    support = (r >= 2.) & (np.abs(residual) < np.minimum(.18 + .01 * r, .55))
    floor = plane[0] * x + plane[1] * y + plane[2]
    if support.sum() >= 5:
        # Use a local median on the same grid. Fade back to the plane in
        # unsupported areas and prevent isolated objects lifting the floor.
        tree = cKDTree(seeds[support, :2])
        dist, index = tree.query(seeds[:, :2], k=5)
        local = np.median(residual[support][index], axis=1)
        local *= np.clip((10. - dist[:, 2]) / 5., 0., 1.)
        floor[order] += np.repeat(local, size)
    return np.where(np.abs(z - floor) <= tolerance, 1, 2).astype(np.uint8)
