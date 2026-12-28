"""Read native LiDAR labels. Publish center-based boxes in the project's grid."""
from pathlib import Path

import cv2
import numpy as np
import torch

from ..geometry import (calibration_for, camera, grid_frame, lidar_to_grid, manifest,
                        read_box, read_json, rigid_matrix)
from . import CAMERAS, CLASSES


def image_input(bgr, v1):
    h, w = bgr.shape[:2]
    dh, dw = (640, 1600) if v1 else (256, 704)
    scale = max(dh / h, dw / w)
    nh, nw = round(h * scale), round(w * scale)
    y, x = nh - dh, (nw - dw) // 2
    image = cv2.resize(bgr, (nw, nh))[y:y+dh, x:x+dw].astype(np.float32)
    if v1:
        image -= np.array([103.53, 116.28, 123.675], np.float32)
    else:
        image = image[:, :, ::-1].copy()
        image -= np.array([123.675, 116.28, 103.53], np.float32)
        image /= np.array([58.395, 57.12, 57.375], np.float32)
    return image, np.array([[nw / w, 0, -x], [0, nh / h, -y], [0, 0, 1.]])


def lidar_projection(calib, name, affine):
    k, cam_to_grid = camera(calib, name)
    mat = np.eye(4)
    mat[:3, :3] = affine @ k
    return mat @ np.linalg.solve(cam_to_grid, lidar_to_grid(calib))


class Frames:
    def __init__(self, root, split, version, limit=0):
        self.root = Path(root)
        self.v1 = version == 'v1'
        self.frames = sorted((f for f in manifest(root) if f.get('split', 'train') == split),
                             key=lambda f: (f.get('scene') or '', f['timestamp']))[:limit or None]
        if not self.frames:
            raise ValueError(f'Empty {split} split')
        self.grid = grid_frame(calibration_for(root, self.frames[0]))

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        f = self.frames[index]
        calib = calibration_for(self.root, f)
        if grid_frame(calib) != self.grid:
            raise ValueError('Mixed LiDAR and Ego output frames')
        images, projections = [], []
        for name in CAMERAS:
            path = self.root / f['cams'][name]
            bgr = cv2.imread(str(path))
            if bgr is None:
                raise ValueError(f'Cannot read {path}')
            image, affine = image_input(bgr, self.v1)
            chw = image.transpose(2, 0, 1)
            images.append(np.ascontiguousarray(chw) if self.v1 else chw)
            projections.append(lidar_projection(calib, name, affine))
        pose = rigid_matrix(f['lidar2world'], 'lidar2world') if 'lidar2world' in f else None
        meta = dict(scene=f.get('scene'), timestamp=f['timestamp'], pose=pose,
                    split=f.get('split', 'train'), to_grid=lidar_to_grid(calib))
        return (torch.from_numpy(np.stack(images)), torch.from_numpy(np.float32(projections)), meta)


def targets(root, frame):
    boxes, labels = [], []
    for obj in read_json(root / frame['anns']):
        box = read_box(obj)
        if np.linalg.norm(box[:2]) < 55:
            labels.append(CLASSES.index(obj['category']))
            boxes.append(box)
    return np.asarray(boxes, np.float32).reshape(-1, 9), np.asarray(labels, np.int64)


@torch.no_grad()
def decode(out, meta, topk=300):
    cls, a, quality, ids = out['logits'], out['boxes'], out['quality'], out['ids']
    if ids is None:
        scores, indices = cls.sigmoid().flatten().topk(topk)
        query, label = indices // len(CLASSES), indices % len(CLASSES)
    else:
        scores, labels = cls.sigmoid().max(1)
        query = scores.sort(descending=True, stable=True).indices[:topk]
        scores, label = scores[query], labels[query]
    if quality is not None:
        scores = scores * quality[query, 0].sigmoid()
    order = scores.sort(descending=True, stable=True).indices
    query, label, scores = query[order], label[order].tolist(), scores[order].tolist()
    tracks = ids[query].tolist() if ids is not None else [None] * len(query)
    boxes = a[query].cpu().numpy()
    if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
        raise FloatingPointError('Non-finite Sparse4D output')
    matrix = meta['to_grid']
    xyz = boxes[:, :3] @ matrix[:3, :3].T + matrix[:3, 3]
    velocity = boxes[:, 8:] @ matrix[:2, :3].T
    heading = boxes[:, [7, 6]] @ matrix[:2, :2].T
    yaw = np.arctan2(heading[:, 1], heading[:, 0])
    size = np.exp(boxes[:, 3:6].clip(-10, 10))
    items = []
    for i, cls_id in enumerate(label):
        item = dict(category=CLASSES[cls_id], translation=xyz[i].tolist(), size=size[i].tolist(),
                    yaw=float(yaw[i]), velocity=velocity[i].tolist(), score=scores[i])
        if tracks[i] is not None:
            item['track_id'] = tracks[i]
        items.append(item)
    return dict(scene=meta['scene'], timestamp=meta['timestamp'], objects=items)
