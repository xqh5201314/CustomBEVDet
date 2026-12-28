"""Detection inference, local diagnostics and nuScenes-style scoring."""
from collections import Counter

import numpy as np
import torch
from mmdet3d.models import build_detector

from .dataset import public_boxes, to_device
from .detection_metrics import score_dataset
from .geometry import wrap, write_json
from .model import detector_config
from .preview import render
from .train import loader


def match(gt, labels, boxes, classes, scores, radius=2.0, pairs=None):
    """Match in confidence order to the closest unused GT of the same class."""
    available = np.ones(len(gt), dtype=bool)
    totals = Counter(gt=len(gt), predicted=len(boxes), matches=0)
    for index in np.argsort(-scores):
        box = boxes[index]
        distances = np.linalg.norm(gt[:, :2] - box[None, :2], axis=1)
        choices = np.flatnonzero(available & (labels == classes[index]) & (distances <= radius))
        if not len(choices):
            continue
        i = choices[np.argmin(distances[choices])]
        available[i] = False
        if pairs is not None:
            pairs.append((int(index), int(i)))
        totals['matches'] += 1
        totals['center_error'] += float(distances[i])
        if np.isfinite([box[6], gt[i, 6]]).all():
            totals['yaw_count'] += 1
            totals['yaw_error'] += abs(float(wrap(box[6] - gt[i, 6])))
        if np.isfinite([box[7:], gt[i, 7:]]).all():
            totals['velocity_count'] += 1
            totals['velocity_error'] += float(np.linalg.norm(box[7:] - gt[i, 7:]))
    return totals


def metrics(counts):
    def ratio(value, divisor):
        return counts[value] / counts[divisor] if counts[divisor] else None

    return dict(gt=counts['gt'], predicted=counts['predicted'], matches=counts['matches'],
                precision=ratio('matches', 'predicted'), recall=ratio('matches', 'gt'),
                mean_center_error_m=ratio('center_error', 'matches'),
                mean_yaw_error_rad=ratio('yaw_error', 'yaw_count'),
                mean_velocity_error_mps=ratio('velocity_error', 'velocity_count'))


def objects(boxes, labels, scores, classes):
    return [dict(category=classes[label], score=float(score),
                 translation=box[:3].tolist(), size=box[3:6].tolist(),
                 yaw=float(box[6]) if np.isfinite(box[6]) else None,
                 velocity=box[7:].tolist() if np.isfinite(box[7:]).all() else None)
            for box, label, score in zip(boxes, labels, scores)]


@torch.no_grad()
def evaluate(ds, cfg, args, device, state):
    model = build_detector(detector_config(cfg))
    model.load_state_dict(state['state_dict'])
    model.to(device).eval()
    records, totals = [], Counter()
    for batch in loader(ds, cfg):
        for key in ('gt_labels_3d', 'gt_bboxes_3d'):
            batch.pop(key, None)
        results = model(return_loss=False, **to_device(batch, device))
        for meta, result in zip(batch['img_metas'], results):
            idx = meta['index']
            frame, _, gt, labels = ds.records[idx]
            boxes = public_boxes(result['boxes_3d'])
            pred_cls = result['labels_3d'].cpu().numpy()
            scores = result['scores_3d'].cpu().numpy()
            if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
                raise FloatingPointError(f'Non-finite predictions for {frame["timestamp"]}')
            boxes, pred_cls, scores = ds.filter_predictions(idx, boxes, pred_cls, scores)
            if not state['supervised']['yaw']:
                boxes[:, 6] = np.nan
            if not state['supervised']['velocity']:
                boxes[:, 7:] = np.nan
            if not ds.inference:
                totals.update(match(gt, labels, boxes, pred_cls, scores))
            records.append(dict(scene=frame.get('scene'), timestamp=meta['timestamp'],
                                objects=objects(boxes, pred_cls, scores, cfg.classes)))
            if idx == args.index:
                render(ds, cfg, args, args.work_dir / f'{args.command}.jpg', boxes)
    out = args.work_dir / f'{args.command}_predictions.json'
    write_json(out, records)
    print(f'{len(records)} frames -> {out}')
    if not ds.inference:
        report = dict(epoch=state['epoch'], frames=len(ds), score_threshold=cfg.score_threshold,
                      center_threshold_m=2.0, **metrics(totals))
        report.update(score_dataset(ds, records, args.work_dir / 'nuscenes_metrics.json',
                                    args.work_dir / 'nuscenes_curves.json'))
        write_json(args.work_dir / 'metrics.json', report)
        print(report)
