"""Single-sweep binary LiDAR occupancy targets and image-only inference."""
import cv2
import numpy as np
import torch
from mmdet.datasets import DATASETS
from mmdet3d.models import build_detector
from numba import njit

from .dataset import LidarFrameDataset, to_device
from .geometry import write_json
from .model import detector_config, grid_shape
from .cloud import read_points
from .preview import put
from .train import loader


@njit
def ray_labels(xyz, lower, step, shape):
    """Sample unit rays at half the minimum cell size, terminating at the hit.

    Only traversed cells are free. A hit overrides other rays crossing its cell.
    Values: 0 free, 1 surface, 255 unobserved. Array order Z,Y,X.
    """
    nx, ny, nz = shape
    labels = np.full((nz, ny, nx), 255, dtype=np.uint8)
    stride = 0.5 * min(step[0], step[1], step[2])
    for row in range(xyz.shape[0]):
        x, y, z = xyz[row, 0], xyz[row, 1], xyz[row, 2]
        length = np.sqrt(x*x + y*y + z*z)
        if length < 1.:
            continue
        samples = int(np.ceil(length / stride))
        # Stop at the first out-of-bounds cell. The origin is inside this grid.
        for i in range(samples + 1):
            t = i / samples
            ix = int(np.floor((t*x - lower[0]) / step[0]))
            iy = int(np.floor((t*y - lower[1]) / step[1]))
            iz = int(np.floor((t*z - lower[2]) / step[2]))
            if ix < 0 or ix >= nx or iy < 0 or iy >= ny or iz < 0 or iz >= nz:
                break
            if i == samples:
                labels[iz, iy, ix] = 1
            elif labels[iz, iy, ix] == 255:
                labels[iz, iy, ix] = 0
    return labels


@DATASETS.register_module()
class RayOccupancyDataset(LidarFrameDataset):
    def __init__(self, bev_step, z_bins, lidar_dim, inference=False, **kwargs):
        # OCC does not require obstacle JSON; the input cloud supplies all labels.
        super().__init__(inference=True, **kwargs)
        self.with_target = not inference
        self.lidar_dim = lidar_dim
        pc = kwargs['pc_range']
        if z_bins <= 0 or any(not pc[i] <= 0 < pc[i + 3] for i in range(3)):
            raise ValueError('Use a positive z_bins and a range containing the LiDAR origin')
        self.lower = np.array(pc[:3], np.float64)
        self.step = np.array([bev_step, bev_step, (pc[5] - pc[2]) / z_bins])
        self.shape = tuple(grid_shape(pc, bev_step) + [z_bins])
        self.stats = {'frames': len(self), 'shape_xyz': self.shape}
        if not inference:
            for frame, *_ in self.records:
                if not frame.get('lidar') or not (self.root / frame['lidar']).is_file():
                    raise ValueError(f'{frame["timestamp"]}: OCC supervision needs a LiDAR cloud')

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        if self.with_target:
            frame = self.records[index][0]
            points = read_points(self.root / frame['lidar'], self.lidar_dim)
            target = ray_labels(points, self.lower, self.step, self.shape)
            if not np.any(target == 1):
                raise ValueError(f'{frame["timestamp"]}: no in-range LiDAR returns')
            sample['occ'] = torch.from_numpy(target)
        return sample


def draw_occupancy(path, target, pred=None):
    # Top-down map with max over Z, evaluated only on observed cells.
    panels = []
    for data, title, color in [(target, 'LiDAR supervision', (94, 235, 94)),
                               (pred, 'Camera prediction', (35, 144, 255))]:
        if data is None:
            continue
        tile = np.full((*data.shape[1:], 3), (27, 18, 12), np.uint8)
        tile[(data == 0).any(axis=0)] = (107, 82, 62)
        tile[(data == 1).any(axis=0)] = color
        h, w = tile.shape[:2]
        tile = cv2.resize(tile[::-1], (w * 4, h * 4), interpolation=cv2.INTER_NEAREST)
        tile = cv2.copyMakeBorder(tile, 40, 0, 4, 4, cv2.BORDER_CONSTANT, value=(27, 18, 12))
        put(tile, title, (12, 25), color, 0.61)
        panels.append(tile)
    if not cv2.imwrite(str(path), np.concatenate(panels, axis=1)):
        raise IOError(f'Failed to write {path}')


def check_occupancy(ds, args):
    counts = np.zeros(3, dtype=np.int64)
    for index in range(len(ds)):
        target = ds[index]['occ'].numpy()
        counts += [int(np.sum(target == k)) for k in (0, 1, 255)]
        if index == args.index:
            draw_occupancy(args.work_dir / 'occ_target.png', target)
    report = dict(ds.stats, free=int(counts[0]), occupied=int(counts[1]), unknown=int(counts[2]))
    write_json(args.work_dir / 'check.json', report)
    print(report)


@torch.no_grad()
def evaluate_occupancy(ds, cfg, args, device, state):
    model = build_detector(detector_config(cfg))
    model.load_state_dict(state['state_dict'])
    model.to(device).eval()
    out = args.work_dir / f'{args.command}_voxels'
    out.mkdir(parents=True, exist_ok=True)
    tp, fp, fn, observed = 0, 0, 0, 0
    threshold = 0.5 if args.score_threshold is None else args.score_threshold
    for batch in loader(ds, cfg):
        labels = batch.pop('occ', None)
        scores = model(return_loss=False, **to_device(batch, device)).cpu().numpy()
        if not np.isfinite(scores).all():
            raise FloatingPointError('Non-finite OCC scores')
        for i, meta in enumerate(batch['img_metas']):
            idx = meta['index']
            np.savez_compressed(str(out / f'{idx:06d}.npz'), probability=scores[i],
                                step_xyz=ds.step, lower_xyz=ds.lower, timestamp=meta['timestamp'])
            pred = (scores[i] >= threshold).astype(np.uint8)
            target = None if labels is None else labels[i].numpy()
            if target is not None:
                pred[target == 255] = 255
                observed += int((target != 255).sum())
                tp += int(((pred == 1) & (target == 1)).sum())
                fp += int(((pred == 1) & (target == 0)).sum())
                fn += int(((pred == 0) & (target == 1)).sum())
            if idx == args.index:
                draw_occupancy(args.work_dir / f'{args.command}.png', target, pred)
    print(f'{len(ds)} voxel predictions -> {out}')
    if ds.with_target:
        report = dict(epoch=state['epoch'], frames=len(ds), observed=observed, threshold=threshold,
                      true_positive=tp, false_positive=fp, false_negative=fn,
                      occupied_iou=tp / max(1, tp + fp + fn))
        write_json(args.work_dir / 'metrics.json', report)
        print(report)
