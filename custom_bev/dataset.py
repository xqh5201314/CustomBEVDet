"""MMDetection3D 0.17.1 dataset for camera input and LiDAR-frame targets."""
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from mmdet.datasets import DATASETS
from mmdet3d.core.bbox import LiDARInstance3DBoxes
from torch.utils.data import Dataset

from .augmentation import (augment_image, grid_visibility, image_view_transform,
                           photometric_distortion, resize_matrix, sample_bev, transform_boxes)
from .cloud import read_scan
from .depth import depth_targets
from .geometry import camera, read_box, read_json, swap_box_convention


def manifest(root):
    frames = read_json(Path(root) / 'frames.json')
    if not isinstance(frames, list) or not frames:
        raise ValueError('frames.json must be a non-empty array')
    scenes, keys, images = {}, set(), set()
    for i, frame in enumerate(frames):
        split = frame.get('split', 'train')
        scene = frame.get('scene')
        if split not in ('train', 'val', 'test'):
            raise ValueError(f'frame {i}: invalid split {split}')
        if scene and scenes.setdefault(scene, split) != split:
            raise ValueError(f'Scene {scene} occurs in multiple splits')
        key = (scene, frame['timestamp'])
        if key in keys:
            raise ValueError(f'Duplicate frame {key}')
        keys.add(key)
        cams = frame['cams']
        if not cams:
            raise ValueError(f'{key}: no images')
        for path in cams.values():
            if path in images:
                raise ValueError(f'{key}: duplicate image {path}')
            images.add(path)
    return frames


def load_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f'Cannot read image: {path}')
    return image


def resize_input(image, k, input_size, augmentation=None):
    norm, resized_k, _ = prepare_image(image, k, input_size, augmentation)
    return norm, resized_k


def prepare_image(image, k, input_size, augmentation):
    h, w = input_size
    options = dict(augmentation or {})
    mode = options.pop('mode', 'legacy')
    crop_k = None
    if mode == 'ida':
        resized, resized_k, crop_k = image_view_transform(image, k, input_size, **options)
    else:
        resized = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
        resized_k = resize_matrix(image.shape, input_size) @ k
        if mode == 'photometric':
            resized = photometric_distortion(resized, **options)
        elif mode != 'legacy':
            raise ValueError(f'Unknown image transform {mode!r}')
        elif options:
            resized, resized_k = augment_image(resized, resized_k, **options)
    rgb = resized[:, :, ::-1]
    norm = (rgb.astype(np.float32) - np.array([123.675, 116.28, 103.53], np.float32))
    norm /= np.array([58.395, 57.12, 57.375], np.float32)
    return norm.transpose(2, 0, 1), resized_k, crop_k


def mm_boxes(public_boxes):
    return LiDARInstance3DBoxes(swap_box_convention(public_boxes),
                                box_dim=9, origin=(0.5, 0.5, 0.5))


def public_boxes(boxes):
    centered = torch.cat((boxes.gravity_center, boxes.tensor[:, 3:]), dim=1)
    return swap_box_convention(centered.detach().cpu().numpy())


@DATASETS.register_module()
class LidarFrameDataset(Dataset):
    def __init__(self, root, split, classes, input_size, pc_range,
                 single_class=False, inference=False, max_objs=500, cameras=None,
                 training=False, image_aug=None, bev_aug=None, depth=None, lidar_dim=5,
                 with_boxes=True, grid_mask=None):
        if training and (split != 'train' or inference):
            raise ValueError('Training transforms require a labeled train split')
        self.root = Path(root)
        self.pc_range = pc_range
        self.split = split
        self.CLASSES = list(classes)
        self.input_size = input_size
        self.cameras = list(cameras) if cameras else None
        self.records = []
        self.stats = Counter()
        self.categories = Counter()
        self.single_class = single_class
        self.inference = inference
        self.training = training
        self.with_boxes = with_boxes and not inference
        self.image_aug = image_aug if training else None
        self.grid_mask = grid_mask if training else None
        self.bev_aug = bev_aug if training else None
        self.depth = depth if training else None
        self.lidar_dim = lidar_dim
        self.max_objs = max_objs
        self.unfiltered = []
        limits = np.array(pc_range, np.float32)
        calibrations = {}
        for frame in manifest(root):
            if split != 'all' and frame.get('split', 'train') != split:
                continue
            if self.cameras is None:
                self.cameras = list(frame['cams'])
            try:
                if set(self.cameras) != set(frame['cams']):
                    raise ValueError(f'Expected cameras {self.cameras}, got {list(frame["cams"])}')
                path = self.root / frame.get('calib', 'calib.json')
                if path not in calibrations:
                    calib = read_json(path)
                    calibrations[path] = [camera(calib, name) for name in self.cameras]
                if self.depth and frame.get('lidar'):
                    if not (self.root / frame['lidar']).is_file():
                        raise ValueError(f"Missing depth cloud: {frame['lidar']}")
                    self.stats['depth_frames'] += 1
                ann = read_json(self.root / frame['anns']) if self.with_boxes else []
                if not isinstance(ann, list):
                    raise ValueError('annotations must be a list. Use [] for an empty scene.')
                boxes, labels = [], []
                for obj in ann:
                    name = self.CLASSES[0] if single_class else obj['category']
                    if name not in self.CLASSES:
                        raise ValueError(f'Unknown category {name!r}. Set --classes or --single-class')
                    box = read_box(obj)
                    boxes.append(box)
                    labels.append(self.CLASSES.index(name))
                boxes = np.array(boxes, np.float32).reshape(-1, 9)
                labels = np.array(labels, np.int64)
                if self.bev_aug and self.with_boxes:
                    self.unfiltered.append((boxes, labels))
                if self.with_boxes:
                    inside = self.in_range(boxes, limits)
                    self.stats['outside'] += int((~inside).sum())
                    boxes, labels = boxes[inside], labels[inside]
                    self.categories.update(self.CLASSES[i] for i in labels)
                    self.stats['missing_yaw'] += int(np.isnan(boxes[:, 6]).sum())
                    self.stats['missing_velocity'] += int(np.isnan(boxes[:, 7]).sum())
                    if len(labels) > max_objs:
                        raise ValueError(f'{len(labels)} boxes exceed max_objs={max_objs}')
                    self.stats['boxes'] += len(labels)
                    self.stats['empty'] += int(len(labels) == 0)
                self.records.append((frame, calibrations[path], boxes, labels))
            except (KeyError, ValueError, OSError, np.linalg.LinAlgError) as e:
                raise ValueError(f'{frame["timestamp"]}: {e}') from e
        self.stats['frames'] = len(self.records)
        if not self.stats['depth_frames']:
            self.depth = None

    @staticmethod
    def in_range(boxes, limits):
        return ((boxes[:, :3] >= limits[:3]) & (boxes[:, :3] < limits[3:])).all(1)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self._sample(index)[0]

    def _sample(self, index, need_points=False, point_labels=None):
        frame, calib, boxes, labels = self.records[index]
        bev = sample_bev(**self.bev_aug) if self.bev_aug else np.eye(4)
        points = hits = None
        if need_points or (self.depth and frame.get('lidar')):
            points, hits = read_scan(self.root / frame['lidar'], self.lidar_dim, point_labels)
        imgs, intrinsics, transforms, depths = [], [], [], []
        visible = grid_visibility(self.input_size, **self.grid_mask) if self.grid_mask else None
        for name, (k, cam2lidar) in zip(self.cameras, calib):
            image = load_image(self.root / frame['cams'][name])
            norm, resized_k, crop_k = prepare_image(image, k, self.input_size, self.image_aug)
            if visible is not None:
                norm *= visible[None]
            imgs.append(norm)
            intrinsics.append(resized_k)
            transforms.append(bev @ cam2lidar)
            if self.depth:
                depths.append(depth_targets(points, cam2lidar, resized_k, self.input_size,
                                            self.depth, k, image.shape[:2], crop_k, visible))
        item = dict(
            img=torch.from_numpy(np.stack(imgs)),
            intrinsics=torch.from_numpy(np.array(intrinsics, np.float32)),
            cam2lidar=torch.from_numpy(np.array(transforms, np.float32)),
            img_metas=dict(index=index, timestamp=frame['timestamp'],
                           box_type_3d=LiDARInstance3DBoxes))
        if depths:
            item['depth_target'] = torch.from_numpy(np.stack(depths))
        if self.with_boxes:
            if self.bev_aug:
                # Rotation/scale can also move a previously out-of-range box into the grid.
                boxes, labels = self.unfiltered[index]
                boxes = transform_boxes(boxes, bev)
                inside = self.in_range(boxes, np.asarray(self.pc_range, np.float32))
                boxes, labels = boxes[inside], labels[inside]
                if len(labels) > self.max_objs:
                    raise ValueError(f"Frame {frame['timestamp']} exceeds max_objs after BEV augmentation")
            item.update(gt_bboxes_3d=mm_boxes(boxes), gt_labels_3d=torch.from_numpy(labels))
        return item, points, bev, hits


STACK_FIELDS = ('img', 'intrinsics', 'cam2lidar', 'occ', 'occ_weight', 'depth_target')


def collate(samples):
    batch = {k: [s[k] for s in samples] for k in samples[0]}
    for k in set(STACK_FIELDS).intersection(batch):
        batch[k] = torch.stack(batch[k])
    return batch


def to_device(batch, device):
    for k in STACK_FIELDS:
        if k not in batch:
            continue
        batch[k] = batch[k].to(device, non_blocking=True)
    for k in ('gt_bboxes_3d', 'gt_labels_3d'):
        if k in batch:
            batch[k] = [item.to(device) for item in batch[k]]
    return batch
