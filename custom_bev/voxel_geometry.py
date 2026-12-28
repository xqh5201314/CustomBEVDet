"""Voxel-grid ray traversal and visibility, with labels in Z,Y,X array order."""

import numpy as np
from numba import njit

from .taxonomy import FREE, UNKNOWN


@njit
def traverse(grid, origin, ends, carve):
    """3D DDA in voxel coordinates. Exclude the final cell from each line of sight."""
    nz, ny, nx = grid.shape
    result = np.ones(len(ends), np.bool_)
    for i in range(len(ends)):
        cell = np.floor(origin).astype(np.int64)
        last = np.floor(ends[i]).astype(np.int64)
        inc = np.empty(3, np.int64)
        step = np.empty(3, np.float64)
        t = np.empty(3, np.float64)
        for j in range(3):
            diff = ends[i, j] - origin[j]
            inc[j] = 1 if diff > 0 else -1
            step[j] = 1.0 / abs(diff) if diff != 0 else np.inf
            if diff > 0:
                t[j] = (cell[j] + 1 - origin[j]) * step[j]
            elif diff < 0:
                t[j] = (origin[j] - cell[j]) * step[j]
            else:
                t[j] = np.inf
        entered = False
        while True:
            x, y, z = cell[0], cell[1], cell[2]
            if x == last[0] and y == last[1] and z == last[2]:
                break
            if 0 <= x < nx and 0 <= y < ny and 0 <= z < nz:
                entered = True
                if carve:
                    if grid[z, y, x] == UNKNOWN:
                        grid[z, y, x] = FREE
                elif grid[z, y, x] < FREE:
                    result[i] = False
                    break
            elif entered:
                break
            first = min(t[0], t[1], t[2])
            if first > 1.0:
                break
            for j in range(3):
                if t[j] <= first + 1.0e-10 and cell[j] != last[j]:
                    cell[j] += inc[j]
                    t[j] = t[j] + step[j] if cell[j] != last[j] else np.inf
                elif cell[j] == last[j]:
                    t[j] = np.inf
    return result


def add_returns(grid, points, labels, lower, step):
    """Majority per cell, break ties by smaller ID. Preserve stronger observations."""
    size = np.array(grid.shape[::-1])
    ijk = np.floor((points - lower) / step).astype(np.int64)
    valid = ((ijk >= 0) & (ijk < size)).all(1) & (labels < FREE)
    cells = np.ravel_multi_index(ijk[valid, ::-1].T, grid.shape)
    # A sparse histogram avoids allocating a dense class tensor per frame.
    pairs, count = np.unique(cells * FREE + labels[valid], return_counts=True)
    cells, sem = pairs // FREE, pairs % FREE
    order = np.lexsort((sem, -count, cells))
    if not len(order):
        return np.empty(0, np.int64)
    chosen = order[np.r_[True, np.diff(cells[order]) != 0]]
    chosen = chosen[grid.flat[cells[chosen]] == UNKNOWN]
    grid.flat[cells[chosen]] = sem[chosen]
    return cells[chosen]


def current_grid(points, labels, shape, lower, step, origin=(0., 0., 0.)):
    grid = np.full(shape, UNKNOWN, np.uint8)
    add_returns(grid, points, labels, lower, step)
    traverse(grid, (np.asarray(origin) - lower) / step, (points[labels < FREE] - lower) / step, True)
    return grid


def camera_visibility(grid, lower, step, cameras):
    """Test centers and camera-facing surfaces to avoid self-occlusion on flat roads."""
    cells = np.argwhere(grid != UNKNOWN)
    centers = cells[:, ::-1].astype(np.float64) + 0.5
    solid = grid[tuple(cells.T)] < FREE
    visible = np.zeros(len(cells), bool)
    for k, cam2lidar, height, width in cameras:
        origin = cam2lidar[:3, 3]
        start = (origin - lower) / step
        for axis in (None, 2, 0, 1):
            index = np.flatnonzero(~visible if axis is None else solid & ~visible)
            samples = centers[index]
            if axis is not None:
                samples[:, axis] += 0.4999 * np.sign(start[axis] - samples[:, axis])
            uvz = (((samples - start) * step) @ cam2lidar[:3, :3]) @ k.T
            u, v, z = uvz.T
            inside = (
                (z > 0)
                & (u >= -0.5 * z)
                & (u < (width - 0.5) * z)
                & (v >= -0.5 * z)
                & (v < (height - 0.5) * z)
            )
            visible[index[inside]] = traverse(grid, start, samples[inside], False)
    mask = np.zeros(grid.shape, bool)
    mask[tuple(cells.T)] = visible
    return mask
