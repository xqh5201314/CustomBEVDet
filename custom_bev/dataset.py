"""MMDetection3D 0.17.1 dataset. No info pickles, poses or sweeps."""
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from mmdet.datasets import DATASETS
from mmdet3d.core.bbox import LiDARInstance3DBoxes
from torch.utils.data import Dataset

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


def resize_input(image, k, input_size):
    h, w = input_size
    sy, sx = h / image.shape[0], w / image.shape[1]
    # OpenCV resize uses half-pixel centers. Scale principal point as well.
    affine = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    rgb = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
    norm = (rgb.astype(np.float32) - np.array([123.675, 116.28, 103.53], np.float32))
    norm /= np.array([58.395, 57.12, 57.375], np.float32)
    return norm.transpose(2, 0, 1), affine @ k


def mm_boxes(public_boxes):
    return LiDARInstance3DBoxes(swap_box_convention(public_boxes),
                                box_dim=9, origin=(0.5, 0.5, 0.5))


def public_boxes(boxes):
    centered = torch.cat((boxes.gravity_center, boxes.tensor[:, 3:]), dim=1)
    return swap_box_convention(centered.detach().cpu().numpy())


@DATASETS.register_module()
class LidarFrameDataset(Dataset):
    def __init__(self, root, split, classes, input_size, pc_range,
                 single_class=False, inference=False, max_objs=500, cameras=None):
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
                ann = [] if inference else read_json(self.root / frame['anns'])
                if not isinstance(ann, list):
                    raise ValueError('annotations must be a list. Use [] for an empty scene.')
                boxes, labels = [], []
                for obj in ann:
                    name = self.CLASSES[0] if single_class else obj['category']
                    if name not in self.CLASSES:
                        raise ValueError(f'Unknown category {name!r}. Set --classes or --single-class')
                    box = read_box(obj)
                    if (box[:3] < limits[:3]).any() or (box[:3] >= limits[3:]).any():
                        self.stats['outside'] += 1
                        continue
                    boxes.append(box)
                    labels.append(self.CLASSES.index(name))
                    self.categories[name] += 1
                    self.stats['missing_yaw'] += int(np.isnan(box[6]))
                    self.stats['missing_velocity'] += int(np.isnan(box[7]))
                if len(labels) > max_objs:
                    raise ValueError(f'{len(labels)} boxes exceed max_objs={max_objs}')
                self.stats['boxes'] += len(labels)
                self.stats['empty'] += int(not labels)
                self.records.append((frame, calibrations[path],
                                     np.array(boxes, np.float32).reshape(-1, 9),
                                     np.array(labels, np.int64)))
            except (KeyError, ValueError, OSError, np.linalg.LinAlgError) as e:
                raise ValueError(f'{frame["timestamp"]}: {e}') from e
        self.stats['frames'] = len(self.records)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        frame, calib, boxes, labels = self.records[index]
        imgs, intrinsics, transforms = [], [], []
        for name, (k, cam2lidar) in zip(self.cameras, calib):
            image = load_image(self.root / frame['cams'][name])
            norm, resized_k = resize_input(image, k, self.input_size)
            imgs.append(norm)
            intrinsics.append(resized_k)
            transforms.append(cam2lidar)
        item = dict(
            img=torch.from_numpy(np.stack(imgs)),
            intrinsics=torch.from_numpy(np.array(intrinsics, np.float32)),
            cam2lidar=torch.from_numpy(np.array(transforms, np.float32)),
            img_metas=dict(index=index, timestamp=frame['timestamp'],
                           box_type_3d=LiDARInstance3DBoxes))
        if not self.inference:
            item.update(gt_bboxes_3d=mm_boxes(boxes), gt_labels_3d=torch.from_numpy(labels))
        return item


def collate(samples):
    stack = {'img', 'intrinsics', 'cam2lidar'}
    batch = {k: [s[k] for s in samples] for k in samples[0]}
    for k in stack.union({'occ'}).intersection(batch):
        batch[k] = torch.stack(batch[k])
    return batch


def to_device(batch, device):
    for k in ('img', 'intrinsics', 'cam2lidar', 'occ'):
        if k not in batch:
            continue
        batch[k] = batch[k].to(device, non_blocking=True)
    for k in ('gt_bboxes_3d', 'gt_labels_3d'):
        if k in batch:
            batch[k] = [item.to(device) for item in batch[k]]
    return batch
