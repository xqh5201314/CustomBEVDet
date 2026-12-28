"""Interpolate short gaps between measured ground returns in a Z-up grid."""
import numpy as np
from numba import njit


@njit
def _surface(grid, xyz, classes, lower, step, radius, free, blocked):
    nz, ny, nx = grid.shape
    # Negative IDs denote an open gap (-1) or a barrier (-2).
    ids = np.full((ny, nx), -1, np.int32)
    sums = np.zeros((ny, nx))
    counts = np.zeros((ny, nx), np.int32)
    for y in range(ny):
        for x in range(nx):
            if blocked[y, x]:
                ids[y, x] = -2
            for z in range(nz):
                v = grid[z, y, x]
                if v == free or v == 255:
                    continue
                ground = (v == 1 if free == 0 else 11 <= v <= 13)
                if not ground or (ids[y, x] != -1 and ids[y, x] != v):
                    ids[y, x] = -2
                else:
                    ids[y, x] = v
    # Use actual return heights, not the quantized Z-bin centres.
    for i in range(len(xyz)):
        x = int(np.floor((xyz[i, 0] - lower[0]) / step[0]))
        y = int(np.floor((xyz[i, 1] - lower[1]) / step[1]))
        z = int(np.floor((xyz[i, 2] - lower[2]) / step[2]))
        if 0 <= x < nx and 0 <= y < ny and 0 <= z < nz:
            if ids[y, x] == classes[i] and grid[z, y, x] == classes[i]:
                sums[y, x] += xyz[i, 2]
                counts[y, x] += 1

    # The support tables are immutable during interpolation. Filled cells
    # never seed other gaps and cannot propagate past measured obstacles.
    added = np.zeros_like(grid, np.bool_)
    for y in range(ny):
        for x in range(nx):
            if ids[y, x] != -1:
                continue
            support, label, total, valid = 0, -1, 0., True
            for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
                stride = np.hypot(dx * step[0], dy * step[1])
                first, z0, a = -1, 0., 0
                for sign in (-1, 1):
                    for d in range(1, int(radius / stride + 1e-6) + 1):
                        col, row = x + sign * d * dx, y + sign * d * dy
                        if col < 0 or col >= nx or row < 0 or row >= ny or ids[row, col] == -2:
                            break
                        if ids[row, col] == -1:
                            continue
                        if counts[row, col] == 0:
                            break
                        height = sums[row, col] / counts[row, col]
                        if sign < 0:
                            first, z0, a = ids[row, col], height, d
                        elif first >= 0:
                            zhat = (z0 * d + height * a) / (a + d)
                            if (first != ids[row, col] or (support and label != first)
                                    or abs(z0 - height) > .10 + .12 * (a + d) * stride
                                    or (support and abs(zhat - total / support) > .12)):
                                valid = False
                            support += 1
                            total += zhat
                            label = first
                        break
            if valid and support >= 2:
                k = int(np.floor((total / support - lower[2]) / step[2]))
                if 0 <= k < nz and grid[k, y, x] == 255:
                    grid[k, y, x] = label
                    added[k, y, x] = True
    return added


def fill_ground(grid, points, classes, lower, step, radius, free=0, blocked=None):
    """Write only unknown cells with two independent pairs of same-class supports."""
    if not np.isfinite(radius) or radius <= 0 or free not in (0, 17):
        raise ValueError('Invalid ground interpolation settings')
    if blocked is None:
        blocked = np.zeros(grid.shape[1:], bool)
    if blocked.shape != grid.shape[1:] or len(classes) != len(points):
        raise ValueError('Mismatched ground support arrays')
    return _surface(grid, points, classes, lower, step, radius, free, blocked)
