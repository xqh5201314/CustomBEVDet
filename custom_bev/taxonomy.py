"""Occupancy IDs are distinct from raw lidarseg IDs and the detector order."""

import numpy as np

SEMANTIC_CLASSES = (
    'others',
    'barrier',
    'bicycle',
    'bus',
    'car',
    'construction_vehicle',
    'motorcycle',
    'pedestrian',
    'traffic_cone',
    'trailer',
    'truck',
    'driveable_surface',
    'other_flat',
    'sidewalk',
    'terrain',
    'manmade',
    'vegetation',
    'free',
)
FREE, UNKNOWN = 17, 255
DYNAMIC = (2, 3, 4, 5, 6, 7, 9, 10)
# Display colors in RGB order. Unknown pixels are rendered separately.
PALETTE = np.array(
    [
        (151, 144, 177),
        (235, 137, 63),
        (244, 61, 104),
        (248, 114, 97),
        (255, 192, 36),
        (182, 92, 29),
        (219, 66, 176),
        (62, 140, 255),
        (255, 75, 34),
        (183, 114, 209),
        (148, 95, 240),
        (33, 193, 178),
        (148, 205, 189),
        (207, 130, 146),
        (121, 161, 70),
        (174, 184, 204),
        (71, 192, 94),
        (53, 78, 108),
    ],
    dtype=np.uint8,
)


def lidarseg_lut(names):
    """Map by devkit names. Retain real 'others' returns, discard ego and noise."""
    from types import SimpleNamespace
    from nuscenes.eval.lidarseg.utils import LidarsegClassMapper

    lookup = {v: k for k, v in names.items()}
    if len(lookup) != 32 or set(names) != set(range(32)):
        raise ValueError('Expected all 32 original nuScenes-lidarseg categories')
    mapper = LidarsegClassMapper(SimpleNamespace(lidarseg_name2idx_mapping=lookup))
    if set(lookup) != set(mapper.fine_name_2_coarse_name_mapping):
        raise ValueError('Incompatible nuScenes-lidarseg class names')
    lut = np.full(32, UNKNOWN, np.uint8)
    for k, name in names.items():
        if name not in ('noise', 'vehicle.ego'):
            coarse = mapper.fine_name_2_coarse_name_mapping[name]
            lut[k] = 0 if coarse == 'ignore' else SEMANTIC_CLASSES.index(coarse)
    return lut


def label_path(root, frame):
    name = frame.get('sample_token', str(frame['timestamp']))
    return root / frame.get('occ18', 'occ18/' + name + '.npz')


def grid_params(cfg):
    lo, hi = np.array(cfg.pc_range, float).reshape(2, 3)
    step = np.array([cfg.bev_step, cfg.bev_step, (hi[2] - lo[2]) / cfg.z_bins])
    size = (hi - lo) / step
    if not np.allclose(size, np.rint(size)) or min(step) <= 0 or not ((lo <= 0) & (hi > 0)).all():
        raise ValueError('Expected integer grid dimensions containing the reference origin')
    return lo, hi, step, tuple(np.rint(size[::-1]).astype(int))
