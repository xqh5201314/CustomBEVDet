"""Load precomputed occupancy grids, keeping the original image-only inference API."""

from types import SimpleNamespace

import numpy as np
import torch
from mmdet.datasets import DATASETS
from scipy.ndimage import affine_transform

from .dataset import LidarFrameDataset
from .geometry import check_grid_frame
from .views import mask_voxels
from .taxonomy import FREE, SEMANTIC_CLASSES, UNKNOWN, grid_params, label_path


def warp_grid(grid, bev, lower, step, fill):
    """Resample categorical ZYX masks at inverse-transformed voxel centers."""
    if np.array_equal(bev, np.eye(4)):
        return grid
    transform = np.eye(4)
    transform[:3, :3] = np.diag(step)[:, ::-1]
    transform[:3, 3] = lower + 0.5 * step
    index = np.linalg.inv(transform) @ np.linalg.inv(bev) @ transform
    return affine_transform(
        grid,
        index[:3, :3],
        offset=index[:3, 3],
        order=0,
        mode='grid-constant',
        cval=fill,
        prefilter=False,
    )


def read_grid(path, frame, shape, lower, step, mask_kind, coordinate_frame='lidar', lidar_transform=None):
    with np.load(str(path), allow_pickle=False) as z:
        check_grid_frame(z, coordinate_frame, path, lidar_transform)
        sem, source = z['semantics'], z['source']
        if (
            sem.shape != shape
            or source.shape != shape
            or sem.dtype != np.uint8
            or source.dtype != np.uint8
            or (source > 3).any()
            or ((sem > FREE) & (sem != UNKNOWN)).any()
            or not np.array_equal(source == 0, sem == UNKNOWN)
        ):
            raise ValueError(f'{path}: invalid semantics, source or grid shape')
        if (
            z['layout'].item() != 'ZYX'
            or z['timestamp'].item() != frame['timestamp']
            or z['scene'].item() != frame.get('scene', '')
            or z['split'].item() != frame.get('split', 'train')
            or tuple(z['class_names'].tolist()) != SEMANTIC_CLASSES
            or not np.allclose(z['lower_xyz'], lower)
            or not np.allclose(z['step_xyz'], step)
        ):
            raise ValueError(f'{path}: wrong frame, grid or class order')
        valid = sem != UNKNOWN
        for kind in ('current', 'lidar', 'camera'):
            mask = z['mask_' + kind]
            if (
                mask.shape != shape
                or mask.dtype != np.bool_
                or (mask & (sem == UNKNOWN)).any()
                or kind == 'current'
                and not np.array_equal(mask, source == 1)
                or kind == 'lidar'
                and not np.array_equal(mask, (source == 1) | (source == 2))
            ):
                raise ValueError(f'{path}: invalid {kind} mask')
            if kind == mask_kind:
                valid = mask
    sem[~valid] = UNKNOWN
    source[~valid] = 0
    if not valid.any():
        raise ValueError(f'{path}: empty {mask_kind} supervision')
    return sem, source


@DATASETS.register_module()
class SemanticOccupancyDataset(LidarFrameDataset):
    three = False
    semantic = True

    def __init__(
        self,
        bev_step,
        z_bins,
        occ_mask='camera',
        history_weight=0.5,
        mesh_weight=0.25,
        inference=False,
        **kwargs,
    ):
        super().__init__(inference=inference, with_boxes=False, **kwargs)
        self.with_target = not inference
        if occ_mask not in ('current', 'lidar', 'camera', 'all'):
            raise ValueError('Bad OCC visibility mask')
        if not 0 < history_weight <= 1 or not 0 < mesh_weight <= 1:
            raise ValueError('Invalid confidence for weak OCC supervision')
        self.occ_mask = occ_mask
        self.confidence = np.array([0.0, 1.0, history_weight, mesh_weight], np.float32)
        cfg = SimpleNamespace(pc_range=self.pc_range, bev_step=bev_step, z_bins=z_bins)
        self.lower, _, self.step, self.shape = grid_params(cfg)
        self.stats['shape_xyz'] = list(map(int, self.shape[::-1]))
        if self.with_target:
            for frame, *_ in self.records:
                path = label_path(self.root, frame)
                if not path.is_file():
                    raise ValueError(f'Missing {path}. Run bash run.sh prepare-occ --data {self.root}')

    def __getitem__(self, index):
        return self._item(index, False)

    def training_preview(self, index):
        return self._item(index, True)

    def _item(self, index, preview):
        sample, _, bev, _ = self._sample(index)
        if not self.with_target:
            return sample
        frame = self.records[index][0]
        views = self.views[index]
        rebuild = views and self.occ_mask == 'camera'
        target, source = read_grid(
            label_path(self.root, frame), frame, self.shape, self.lower, self.step,
            'all' if rebuild else self.occ_mask,
            self.coordinate_frame, self.lidar_transforms[index]
        )
        if rebuild:
            # Precomputed camera masks combine all views, including unselected ones.
            from .voxel_geometry import camera_visibility
            calib = dict(zip(self.cameras, self.records[index][1]))
            selected = [(*calib[name], h, w)
                        for name, (_, w, h) in zip(self.supervision_cameras, views)]
            target[~camera_visibility(target, self.lower, self.step, selected)] = UNKNOWN
        elif views:
            mask_voxels(target, self.lower, self.step, views)
        if views:
            source[target == UNKNOWN] = 0
        if self.training:
            target = warp_grid(target, bev, self.lower, self.step, UNKNOWN)
            source = warp_grid(source, bev, self.lower, self.step, 0)
            if preview:
                sample['occ_reference'] = np.where(source == 1, target, UNKNOWN).astype('u1')
            sample['occ_weight'] = torch.from_numpy(self.confidence[source])
            sample['img_metas']['occ_stats'] = dict(
                reference_free=int(((target == FREE) & (source == 1)).sum()),
                reference_occupied=int(((target < FREE) & (source == 1)).sum()),
                history_occupied=int((source == 2).sum()),
                surface_filled=int((source == 3).sum()),
            )
        sample['occ'] = torch.from_numpy(target)
        return sample
