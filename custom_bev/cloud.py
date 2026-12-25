"""Read sensor-frame XYZ for diagnostics and ray-based occupancy."""
import numpy as np


def read_pcd(path):
    """PCD v0.7, uncompressed, named x/y/z fields in any order."""
    with path.open('rb') as f:
        header = {}
        for line in f:
            words = line.decode('ascii').strip().split()
            if not words or words[0].startswith('#'):
                continue
            key = words[0].upper()
            header[key] = words[1:]
            if key == 'DATA':
                break
        names = [name.lower() for name in header['FIELDS']]
        counts = [int(c) for c in header.get('COUNT', ['1'] * len(names))]
        if len(counts) != len(names) or min(counts) < 1:
            raise ValueError(f'{path}: invalid PCD COUNT')
        xyz = [names.index(k) for k in ('x', 'y', 'z')]
        if any(counts[i] != 1 for i in xyz):
            raise ValueError(f'{path}: expected scalar x,y,z')
        encoding = header['DATA'][0].lower()
        if encoding == 'ascii':
            columns = [sum(counts[:i]) for i in xyz]
            points = np.loadtxt(f, dtype=np.float32, usecols=columns, ndmin=2)
        elif encoding == 'binary':
            fields = [(str(i), '<' + typ.lower() + size, (cnt,))
                      for i, (typ, size, cnt) in enumerate(zip(header['TYPE'], header['SIZE'], counts))]
            if len(fields) != len(names):
                raise ValueError(f'{path}: inconsistent PCD header')
            raw = np.fromfile(f, dtype=np.dtype(fields))
            points = np.column_stack([raw[str(i)][:, 0] for i in xyz])
        else:
            raise ValueError(f'{path}: export PCD as ascii or binary, got {encoding}')
        if 'POINTS' in header and len(points) != int(header['POINTS'][0]):
            raise ValueError(f'{path}: actual point count differs from PCD header')
        return points


def read_points(path, dim):
    return read_scan(path, dim)[0]


def read_scan(path, dim, point_labels=None, semantic=False):
    """Apply the same finite-XYZ filter to the scan and optional return labels."""
    suffix = path.suffix.lower()
    if suffix == '.bin':
        if dim < 3:
            raise ValueError('--lidar-dim must be >= 3')
        points = np.fromfile(str(path), dtype='<f4').reshape(-1, dim)
    elif suffix == '.npy':
        points = np.load(str(path), allow_pickle=False)
    elif suffix == '.pcd':
        points = read_pcd(path)
    else:
        raise ValueError(f'{path}: expected .bin, .npy or .pcd')
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f'{path}: expected N x D, D >= 3')
    xyz = np.ascontiguousarray(points[:, :3], dtype=np.float32)
    valid = np.isfinite(xyz).all(1)
    hits = None
    if point_labels is not None:
        hits = np.load(str(point_labels), allow_pickle=False)
        allowed = list(range(17)) + [255] if semantic else [1, 2, 255]
        if (hits.shape != (len(xyz),) or hits.dtype != np.uint8
                or not np.isin(hits, allowed).all()):
            raise ValueError(f'{point_labels}: expected one uint8 from {allowed} per raw point ({len(xyz)})')
        hits = hits[valid]
    xyz = xyz[valid]
    if not len(xyz):
        raise ValueError(f'{path}: no finite XYZ')
    return xyz, hits
