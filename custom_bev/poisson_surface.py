"""Uniform-grid Poisson reconstruction with a Neumann boundary.

Solve div(grad u) = div V for a splatted, oriented normal field. This
implementation uses SciPy and marching cubes, with no external mesh server.
"""

import numpy as np
from scipy.fft import dctn, idctn, next_fast_len
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from .taxonomy import FREE


def poisson_field(vector):
    """Cell-centered vector field in XYZ, unit lattice spacing, zero mean gauge."""
    shape = vector.shape[:-1]
    div = np.zeros(shape, np.float32)
    eig = np.zeros(shape, np.float32)
    for axis, n in enumerate(shape):
        field = np.moveaxis(vector[..., axis], axis, 0)
        rhs = np.moveaxis(div, axis, 0)
        flux = (field[:-1] + field[1:]) * 0.5
        rhs[:-1] += flux
        rhs[1:] -= flux
        freq = np.pi * np.arange(n, dtype=np.float32) / (2 * n)
        np.moveaxis(eig, axis, 0)[:] -= (4.0 * np.sin(freq) ** 2)[:, None, None]
    spectrum = dctn(div, type=2, norm='ortho', overwrite_x=True)
    eig[0, 0, 0] = 1.0
    spectrum[0, 0, 0] = 0.0
    spectrum /= eig
    return idctn(spectrum, type=2, norm='ortho', overwrite_x=True)


def oriented_samples(points, origins, spacing):
    """Local PCA after spatial thinning. Reject poorly constrained normals."""
    cells = np.floor((points - points.min(0)) / (spacing * 0.65)).astype(int)
    key = np.ravel_multi_index(cells.T, tuple(cells.max(0) + 1))
    ids = np.unique(key, return_index=True)[1]
    xyz = points[ids]
    if len(xyz) < 12:
        return xyz[:0], xyz[:0]
    distance, ind = cKDTree(xyz).query(xyz, k=12)
    patch = xyz[ind]
    patch -= patch.mean(1, keepdims=True)
    vals, axes = np.linalg.eigh(patch.transpose(0, 2, 1) @ patch)
    normals = axes[:, :, 0]
    good = (distance[:, -1] <= 6.0 * spacing) & (vals[:, 1] > 1.0e-5) & (vals[:, 0] < 0.27 * vals[:, 1])
    toward = origins[ids] - xyz
    normals[(normals * toward).sum(1) < 0] *= -1
    return xyz[good], normals[good]


def poisson_mesh(points, origins, spacing):
    """Untrimmed iso-surface. Unsupported extrapolations must be removed below."""
    pts, normals = oriented_samples(points, origins, spacing)
    if len(pts) < 12:
        return np.empty((0, 3), 'f4'), np.empty((0, 3), int)
    lower = pts.min(0) - 4.0 * spacing
    pos = (pts - lower) / spacing
    shape = tuple(next_fast_len(int(np.ceil(v)) + 5) for v in pos.max(0))
    if np.prod(shape) > 10000000:
        raise ValueError(
            'Poisson grid exceeds ten million cells. Increase --mesh-step or reduce pc_range'
        )
    base = np.floor(pos).astype(int)
    frac = pos - base
    vector = np.zeros(shape + (3,), np.float32)
    for offset in np.ndindex(2, 2, 2):
        weight = np.prod(np.where(offset, frac, 1.0 - frac), axis=1)
        np.add.at(vector, tuple((base + offset).T), normals * weight[:, None])
    gaussian_filter(vector, sigma=(0.7, 0.7, 0.7, 0), output=vector)
    field = poisson_field(vector)
    level = float(np.median(map_coordinates(field, pos.T, order=1)))
    if not field.min() < level < field.max():
        return np.empty((0, 3), 'f4'), np.empty((0, 3), int)
    vertices, faces, _, _ = marching_cubes(field, level=level, allow_degenerate=False)
    return vertices * spacing + lower, faces


def propagate(samples, points, labels, radius, agreement=0.6):
    """Bounded inverse-distance vote. Return only well-supported surface samples."""
    if len(points) < 3 or not len(samples):
        return samples[:0], labels[:0]
    dist, ix = cKDTree(points).query(samples, k=min(5, len(points)))
    w = (dist <= radius) / np.maximum(0.05, dist)
    votes = np.zeros((len(samples), FREE), np.float32)
    np.add.at(votes, (np.arange(len(samples))[:, None], labels[ix]), w)
    cls = votes.argmax(1)
    valid = (
        (dist[:, 2] <= radius) & (dist[:, 0] <= 0.8 * radius) & (votes.max(1) >= agreement * w.sum(1))
    )
    return samples[valid], cls[valid].astype(np.uint8)


def reconstruct(xyz, origins, labels, groups, lower, upper, spacing=0.4, radius=1.2):
    """Never propagate between foreground tracks or between moving and static surfaces."""
    if not np.isfinite([spacing, radius]).all() or min(spacing, radius) <= 0:
        raise ValueError('Poisson spacing and propagation radius must be positive')
    valid = ((xyz >= lower - radius) & (xyz < upper + radius)).all(1)
    parts, values, triangles = [], [], 0
    for instance in np.unique(groups[valid]):
        if instance < 0:
            continue
        ids = valid & (groups == instance)
        if ids.sum() < 12:
            continue
        p = xyz[ids]
        step = spacing if instance == 0 else min(spacing, 0.2)
        vertices, faces = poisson_mesh(p, origins[ids], step)
        if not len(faces):
            continue
        triangles += len(faces)
        samples = np.vstack([vertices, vertices[faces].mean(axis=1)])
        samples = samples[((samples >= lower) & (samples < upper)).all(1)]
        r = radius if instance == 0 else min(radius, 0.45)
        points, sem = propagate(samples, p, labels[ids], r)
        parts.append(points)
        values.append(sem)
    if not parts:
        return xyz[:0], labels[:0], triangles
    return np.vstack(parts), np.concatenate(values), triangles
