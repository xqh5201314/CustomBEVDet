"""One-frame LiDAR supervision and CPU scoring for the SDK output layouts."""
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.nn import functional as F

from ..geometry import (calibration_for, check_grid_frame, grid_annotations, grid_frame,
                        lidar_to_grid, read_box)
from ..occ_metrics import confusion, occ_summary
from ..taxonomy import FREE, SEMANTIC_CLASSES, UNKNOWN, label_path
from . import multihead

_Z = 16
_NMS_SCALE = (1., .7, .7, .4, .55, 1.1, 1., 1., 1.5, 3.5)
_REGRESSION = (('reg', 2), ('height', 1), ('dim', 3), ('rot', 2), ('vel', 2))


def _multi(profile):
    return getattr(profile, 'name', None) == 'bevdet_multi'


def _groups(profile):
    start = 0
    sizes = multihead.GROUP_SIZES if _multi(profile) else (len(profile.classes),)
    for task, count in enumerate(sizes):
        yield task, start, start + count
        start += count


def _occupancy(root, frame, profile):
    """Sample SDK XYZ voxel centers in the source grid, stored as ZYX."""
    path = label_path(root, frame)
    calib = calibration_for(root, frame, optional=True)
    with np.load(str(path), allow_pickle=False) as data:
        check_grid_frame(data, grid_frame(calib), path, lidar_to_grid(calib))
        sem, camera = data['semantics'], data['mask_camera']
        lower, step = data['lower_xyz'], data['step_xyz']
        if (sem.ndim != 3 or sem.dtype != np.uint8 or camera.shape != sem.shape
                or camera.dtype != np.bool_ or ((sem > FREE) & (sem != UNKNOWN)).any()):
            raise ValueError(f'{path} has invalid semantics or mask_camera')
        if (data['layout'].item() != 'ZYX' or lower.shape != (3,) or step.shape != (3,)
                or not np.isfinite([lower, step]).all() or (step <= 0).any()):
            raise ValueError(f'{path} has invalid voxel geometry')
        if ('class_names' in data and tuple(data['class_names']) != SEMANTIC_CLASSES
                or 'timestamp' in data and data['timestamp'].item() != frame['timestamp']
                or 'scene' in data and data['scene'].item() != frame.get('scene', '')
                or 'split' in data and data['split'].item() != frame.get('split', 'train')):
            raise ValueError(f'{path} has mismatched frame metadata or class order')
    sem[~camera] = UNKNOWN
    # Each axis gets a sentinel cell. Never extend the edge label outside the source.
    padded = np.pad(sem.transpose(2, 1, 0), (0, 1), constant_values=UNKNOWN)
    axes = []
    for axis, n in enumerate((profile.grid, profile.grid, _Z)):
        start, end = profile.bounds[axis], profile.bounds[axis + 3]
        centers = start + (np.arange(n) + .5) * ((end - start) / n)
        index = np.floor((centers - lower[axis]) / step[axis] + 1.e-9).astype(int)
        axes.append(np.where((index >= 0) & (index < sem.shape[2 - axis]), index, -1))
    return padded[np.ix_(*axes)]


def _det_bounds(profile):
    # Joint shares the OCC XY grid. Its LiDAR box z range is independent of the
    # voxel extent. A low car may have a center below -1 m, yet be in full view.
    x0, y0, _, x1, y1, _ = profile.bounds
    return (x0, y0, -5., x1, y1, 3.)


def _draw_center(heatmap, x, y, length, width):
    # CenterPoint Gaussian radius for min_overlap=.1, min_radius=2.
    b = .1 * (length + width)
    r = max(2, int(np.sqrt(b * b + .36 * length * width) - b))
    ys = slice(max(y - r, 0), min(y + r + 1, heatmap.shape[0]))
    xs = slice(max(x - r, 0), min(x + r + 1, heatmap.shape[1]))
    yy, xx = np.ogrid[ys, xs]
    kernel = np.exp(-((yy - y)**2 + (xx - x)**2) / (2 * ((2*r + 1)/6.)**2))
    np.maximum(heatmap[ys, xs], kernel, out=heatmap[ys, xs])


def _instances(sem, classes, centers, offset=None):
    """Return 1-based instance IDs. The offset field is YX, voxel labels are XYZ."""
    ids = np.zeros(sem.shape, np.int32)
    for label in np.unique(centers[:, 0]):
        candidates = np.flatnonzero(centers[:, 0] == label)
        semantic_id = SEMANTIC_CLASSES.index(classes[int(label)])
        x, y, z = np.nonzero(sem == semantic_id)
        if not len(x):
            continue
        votes = np.column_stack((x, y)).astype(np.float32)
        if offset is not None:
            votes += offset[:, y, x].T
        tree = cKDTree(centers[candidates, 1:3])
        distance, index = tree.query(votes, distance_upper_bound=15.)
        valid = distance < 15.
        ids[x[valid], y[valid], z[valid]] = candidates[index[valid]] + 1
    return ids


def _panoptic_targets(sem, classes, centers):
    # Training annotations have semantic voxels and object boxes, no voxel IDs.
    # Match visible thing cells to centers of the same class. Skip BEV columns
    # where stacked objects would give the single offset vector conflicting votes.
    pixels = np.floor(centers).astype(int)
    ids = _instances(sem, classes, pixels)
    chosen = ids.max(axis=2)
    consistent = ((ids == 0) | (ids == chosen[:, :, None])).all(axis=2)
    x, y = np.nonzero((chosen > 0) & consistent)
    delta = pixels[chosen[x, y] - 1, 1:] - np.column_stack((x, y))
    return dict(centers=torch.from_numpy(centers),
                indices=torch.from_numpy(y * sem.shape[0] + x),
                codes=torch.from_numpy(delta.astype(np.float32)))


def target(root, frame, profile):
    """Build tensors on CPU. The reference origin is always the keyframe LiDAR."""
    root = Path(root)
    result = {}
    if profile.task != 'det':
        sem = _occupancy(root, frame, profile)
        result['occ'] = torch.from_numpy(sem[None])
        if profile.task == 'occ':
            return result

    size = profile.grid
    heatmap = np.zeros((len(profile.classes), size, size), np.float32)
    limits = np.asarray(_det_bounds(profile))
    indices, codes, centers, labels = [], [], [], []
    for obj in grid_annotations(root, frame):
        label = profile.classes.index(obj['category'])
        box = read_box(obj, dtype=np.float64)
        if (box[:3] < limits[:3]).any() or (box[:3] >= limits[3:]).any():
            continue
        xy = (box[:2] - limits[:2]) / profile.step
        x, y = np.floor(xy).astype(int)
        _draw_center(heatmap[label], x, y, *(box[3:5] / profile.step))
        if profile.task == 'panoptic':
            centers.append((label, *xy))
        else:
            labels.append(label)
            indices.append(y * size + x)
            codes.append([xy[0] - x, xy[1] - y, box[2], *np.log(box[3:6]),
                          np.sin(box[6]), np.cos(box[6]), *box[7:]])
    result['heatmap'] = torch.from_numpy(heatmap[None])
    if profile.task == 'panoptic':
        centers = np.asarray(centers, np.float32).reshape(-1, 3)
        result.update(_panoptic_targets(sem, profile.classes, centers))
    else:
        if _multi(profile):
            # Distinct tasks can own independent boxes at the same XY location.
            result['labels'] = torch.tensor(labels, dtype=torch.long)
        values = np.asarray(codes, np.float32).reshape(-1, 10)
        result.update(indices=torch.tensor(indices, dtype=torch.long),
                      mask=torch.from_numpy(np.isfinite(values)),
                      codes=torch.from_numpy(np.nan_to_num(values)))
    return result


def _head(outputs, name, profile, channels):
    value = torch.as_tensor(outputs[name]).float()
    if value.shape != (1, channels, profile.grid, profile.grid):
        raise ValueError(f'Unexpected {name} shape {tuple(value.shape)}')
    return value


def _focal(logits, truth):
    # Equivalent to Gaussian focal loss, evaluated directly on FP32 logits.
    pos = truth.eq(1)
    prob = logits.sigmoid()
    loss = torch.where(pos, (1. - prob).square() * F.softplus(-logits),
                       prob.square() * F.softplus(logits) * (1. - truth).pow(4))
    return loss.sum() / pos.sum().clamp_min(1)


def losses(outputs, target, profile):
    """Named, weighted losses ready to sum. Missing yaw and velocity are masked."""
    result = {}
    if profile.task != 'det':
        logits = outputs['occ_logits']
        truth = target['occ'].to(logits.device)
        if logits.shape != (*truth.shape, len(SEMANTIC_CLASSES)):
            raise ValueError(f'Unexpected OCC shape {tuple(logits.shape)}')
        valid = truth.ne(UNKNOWN)
        scores = logits[valid].float()
        result['loss_occ'] = F.cross_entropy(
            scores, truth[valid].long(), reduction='sum') / max(1, scores.shape[0])
        if profile.task == 'occ':
            return result

    fields = _REGRESSION[:1] if profile.task == 'panoptic' else _REGRESSION
    for task, first, end in _groups(profile):
        heatmap = _head(outputs, f'heatmap_{task}', profile, end - first)
        truth = target['heatmap'][:, first:end].to(heatmap.device)
        suffix = f'_{task}' if _multi(profile) else ''
        result['loss_heatmap' + suffix] = _focal(heatmap, truth)
        select = slice(None)
        if _multi(profile):
            select = (target['labels'] >= first) & (target['labels'] < end)
        indices = target['indices'][select].to(heatmap.device)
        pred = torch.cat([_head(outputs, f'{key}_{task}', profile, n).flatten(2)[0, :, indices].T
                          for key, n in fields], dim=1)
        error = (pred - target['codes'][select].to(pred.device)).abs()
        if profile.task == 'panoptic':
            result['loss_offset'] = error.sum() / max(1, len(indices))
        else:
            weights = pred.new_tensor([1.] * 8 + [.2, .2])
            result['loss_bbox' + suffix] = .25 * (
                error * target['mask'][select].to(pred.device) * weights).sum() / max(1, len(indices))
    return result


def _rotated_nms(boxes, scale, threshold, limit):
    """Class-rescaled BEV IoU NMS on score-sorted candidates within one task."""
    polygons = np.array([cv2.boxPoints(((float(b[0]), float(b[1])),
                                        (float(b[3] * s), float(b[4] * s)),
                                        float(np.degrees(b[6]))))
                         for b, s in zip(boxes, scale)])
    lower, upper = polygons.min(1), polygons.max(1)
    area = boxes[:, 3] * boxes[:, 4] * scale**2
    # AABB overlap bounds the intersection. Test exact polygons only where IoU
    # could exceed the threshold, including full containment of a small box.
    keep = []
    suppressed = np.zeros(len(boxes), dtype=bool)
    for i in range(len(boxes)):
        if suppressed[i]:
            continue
        keep.append(i)
        if len(keep) == limit:
            break
        extent = np.minimum(upper[i], upper) - np.maximum(lower[i], lower)
        cutoff = (area[i] + area) * (threshold / (1. + threshold))
        possible = (np.maximum(extent, 0).prod(1) > cutoff) & ~suppressed
        possible[:i + 1] = False
        for j in np.flatnonzero(possible):
            overlap = cv2.intersectConvexConvex(polygons[i], polygons[j])[0]
            if overlap > cutoff[j]:
                suppressed[j] = True
    return keep


def _boxes(outputs, profile, task, first, end):
    # Each XY cell emits at most one class per task in the SDK decoder.
    heatmap = _head(outputs, f'heatmap_{task}', profile, end - first)
    high, label = heatmap[0].max(0)
    score = high.sigmoid().cpu().numpy()
    if not np.isfinite(score).all():
        raise FloatingPointError('Non-finite detection scores')
    y, x = np.nonzero(score > .1)
    if not len(x):
        return []
    order = np.argsort(-score[y, x], kind='stable')[:1000]
    x, y = x[order], y[order]
    labels = label.cpu().numpy()[y, x] + first
    values = [_head(outputs, f'{key}_{task}', profile, n)[0].cpu().numpy()[:, y, x].T
              for key, n in _REGRESSION]
    reg, height, dim, rot, vel = values
    xy = (np.column_stack((x, y)) + reg) * profile.step + profile.bounds[:2]
    yaw = np.arctan2(rot[:, 0], rot[:, 1])
    # The public JSON and these heads both use geometric center, LWH and CCW yaw.
    boxes = np.column_stack((xy, height, np.exp(dim), yaw, vel))
    if not np.isfinite(boxes).all() or (boxes[:, 3:6] <= 0).any():
        raise FloatingPointError('Invalid decoded 3D box')
    # PostprocessGPU runs rotated IoU for all six tasks, including barriers.
    scale, threshold, limit = _NMS_SCALE, .2, 500
    if _multi(profile):
        scale = multihead.NMS_SCALE
        threshold = multihead.NMS_THRESHOLD[task]
        limit = multihead.POST_MAX_SIZE
    keep = _rotated_nms(boxes, np.asarray(scale, np.float32)[labels], threshold, limit)
    return [dict(category=profile.classes[labels[i]], score=float(score[y[i], x[i]]),
                 translation=boxes[i, :3].tolist(), size=boxes[i, 3:6].tolist(),
                 yaw=float(boxes[i, 6]), velocity=boxes[i, 7:].tolist())
            for i in keep]


def _semantic_prediction(outputs, profile):
    shape = (1, profile.grid, profile.grid, _Z)
    if 'cls_occ_label' in outputs:
        labels = torch.as_tensor(outputs['cls_occ_label'])
    else:
        logits = torch.as_tensor(outputs['occ_logits'])
        if logits.shape != (*shape, len(SEMANTIC_CLASSES)):
            raise ValueError(f'Unexpected OCC shape {tuple(logits.shape)}')
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Non-finite OCC logits')
        labels = logits.float().argmax(-1)
    if labels.shape != shape:
        raise ValueError(f'Unexpected cls_occ_label shape {tuple(labels.shape)}')
    ids = labels[0].cpu().numpy()
    if not np.isin(ids, np.arange(len(SEMANTIC_CLASSES))).all():
        raise ValueError('Invalid OCC class prediction')
    return ids.astype(np.uint8)


def _panoptic_prediction(outputs, profile, sem):
    if 'inst_center' in outputs:
        center = _head(outputs, 'inst_center', profile, len(profile.classes))
        offset = _head(outputs, 'inst_offset', profile, 2)
    else:
        center = _head(outputs, 'heatmap_0', profile, len(profile.classes)).sigmoid()
        offset = _head(outputs, 'reg_0', profile, 2)
    if not ((center >= 0) & (center <= 1)).all() or not torch.isfinite(offset).all():
        raise ValueError('Invalid center probabilities or instance offsets')

    # A local peak in one thing class cannot suppress a different class.
    _, index = F.max_pool2d(center, 3, stride=1, padding=1, return_indices=True)
    grid = torch.arange(profile.grid**2, device=center.device).view(profile.grid, profile.grid)
    peaks = (index == grid) & (center >= .25)
    rows = torch.nonzero(peaks[0], as_tuple=False)
    scores = center[peaks].cpu().numpy()
    order = np.argsort(-scores, kind='stable')[:256]
    centers = rows.cpu().numpy()[order][:, [0, 2, 1]]
    return _instances(sem, profile.classes, centers, offset[0].cpu().numpy()), centers


@torch.no_grad()
def _decode(outputs, profile):
    prediction, centers = {}, None
    if profile.task in ('det', 'joint'):
        prediction['objects'] = [obj for group in _groups(profile)
                                 for obj in _boxes(outputs, profile, *group)]
    if profile.task != 'det':
        prediction['semantics'] = _semantic_prediction(outputs, profile)
    if profile.task == 'panoptic':
        prediction['instances'], centers = _panoptic_prediction(
            outputs, profile, prediction['semantics'])
    return prediction, centers


def decode(outputs, profile):
    """Decode PyTorch or deployment tensors without labels or frame metadata.

    Returns JSON-compatible objects and/or XYZ numpy arrays for semantics and
    panoptic instances. ID zero denotes stuff or a thing with no matching peak.
    """
    return _decode(outputs, profile)[0]


def _matched_centers(centers, truth, step):
    # One-to-one matching by confidence, same class and within 2 m in BEV.
    unmatched = np.ones(len(truth), dtype=bool)
    for label, x, y in centers:
        candidates = np.flatnonzero(unmatched & (truth[:, 0] == label))
        if len(candidates):
            delta = truth[candidates, 1:] - [x + .5, y + .5]
            distance = np.linalg.norm(delta, axis=1) * step
            nearest = distance.argmin()
            if distance[nearest] < 2.:
                unmatched[candidates[nearest]] = False
    return int((~unmatched).sum())


class Evaluator:
    """Accumulate dataset metrics across frames, never average per-frame IoUs."""

    def __init__(self, root, profile):
        self.root, self.profile = Path(root), profile
        self.frames = 0
        self.truth, self.predictions = [], []
        self.matrix = np.zeros((len(SEMANTIC_CLASSES),) * 2, np.int64)
        self.matched = self.gt_centers = self.pred_centers = 0
        self.assigned = self.things = 0

    def update(self, outputs, frame, target):
        """Score a frame and return the same decoded result as decode()."""
        prediction, centers = _decode(outputs, self.profile)
        if 'objects' in prediction:
            key = dict(scene=frame.get('scene'), timestamp=frame['timestamp'])
            self.truth.append(dict(key, objects=grid_annotations(self.root, frame)))
            self.predictions.append(dict(key, objects=prediction['objects']))
        if 'semantics' in prediction:
            truth = target['occ'][0].detach().cpu().numpy()
            sem = prediction['semantics']
            self.matrix += confusion(truth, sem, len(SEMANTIC_CLASSES))
        if centers is not None:
            gt = target['centers'].detach().cpu().numpy()
            self.matched += _matched_centers(centers, gt, self.profile.step)
            self.gt_centers += len(gt)
            self.pred_centers += len(centers)
            observed = truth != UNKNOWN
            self.things += int((observed & (sem >= 1) & (sem <= 10)).sum())
            self.assigned += int((observed & (prediction['instances'] > 0)).sum())
        self.frames += 1
        return prediction

    def summary(self):
        if not self.frames:
            raise ValueError('Cannot score an empty split')
        result = dict(frames=self.frames)
        if self.profile.task in ('det', 'joint'):
            from .metrics import score_records
            result['det'] = score_records(self.truth, self.predictions,
                                          self.profile.classes, _det_bounds(self.profile))
        if self.profile.task != 'det':
            result['occ'] = occ_summary(self.matrix)
        if self.profile.task == 'panoptic':
            # There are no GT voxel instance IDs. These are center metrics, not PQ.
            result['panoptic'] = dict(
                match_radius_m=2., gt_centers=self.gt_centers, pred_centers=self.pred_centers,
                matched_centers=self.matched,
                center_precision=self.matched / max(1, self.pred_centers),
                center_recall=self.matched / max(1, self.gt_centers),
                center_f1=2 * self.matched / max(1, self.pred_centers + self.gt_centers),
                observed_predicted_thing_voxels=self.things,
                assigned_thing_voxels=self.assigned)
        return result
