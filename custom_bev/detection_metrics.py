"""Score Ego or LiDAR boxes with the nuScenes detection devkit (CPU)."""
import argparse
import math
from collections import Counter
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from nuscenes.eval.common.config import config_factory
from nuscenes.eval.common.data_classes import EvalBoxes
from nuscenes.eval.common.utils import center_distance
from nuscenes.eval.detection.algo import accumulate, calc_ap, calc_tp

from .views import projections, view_objects
from .geometry import calibration_for, grid_frame, grid_annotations, read_box, read_json, write_json

CONFIG = config_factory('detection_cvpr_2019')
ERRORS = dict(mATE='trans_err', mASE='scale_err', mAOE='orient_err',
              mAVE='vel_err', mAAE='attr_err')
SUMMARY = ('mAP', 'NDS', 'NDS_custom', *ERRORS)


def predicted_attribute(name, velocity):
    """MMDetection3D 0.17.1 nuScenes export convention. Never applied to GT."""
    if not np.isfinite(velocity).all():
        return ''
    moving = np.linalg.norm(velocity) > 0.2
    if name in ('car', 'truck', 'construction_vehicle', 'trailer', 'bus'):
        if moving:
            return 'vehicle.moving'
        return 'vehicle.stopped' if name == 'bus' else 'vehicle.parked'
    if name in ('motorcycle', 'bicycle'):
        return 'cycle.with_rider' if moving else 'cycle.without_rider'
    if name == 'pedestrian':
        return 'pedestrian.moving' if moving else 'pedestrian.standing'
    return ''


def ground_truth(root, split, supervision_cameras=None):
    root = Path(root)
    for frame in read_json(root / 'frames.json'):
        if split == 'all' or frame.get('split', 'train') == split:
            calib = calibration_for(root, frame, optional=True)
            views = projections(root, frame, supervision_cameras, calib)
            record = dict(scene=frame.get('scene'), timestamp=frame['timestamp'],
                          objects=view_objects(grid_annotations(root, frame), views))
            if grid_frame(calib) == 'ego':
                record['coordinate_frame'] = 'ego'
            if views:
                # Carry the same projection for external, potentially unfiltered predictions.
                record['_views'] = views
            yield record


def index_frames(frames):
    result = {}
    for frame in frames:
        key = (frame.get('scene'), frame['timestamp'])
        if key in result:
            raise ValueError(f'Duplicate frame {key}')
        if not isinstance(frame['objects'], list):
            raise ValueError(f'{key}: objects must be an array')
        result[key] = frame['objects']
    return result


def convert(items, token, classes, limits, single_class, ranges, prediction, stats):
    if prediction and len(items) > CONFIG.max_boxes_per_sample:
        raise ValueError(f'More than {CONFIG.max_boxes_per_sample} predictions in one frame')
    boxes = []
    for item in items:
        name = classes[0] if single_class else item['category']
        if name not in classes:
            raise ValueError(f'Unknown category {name!r}. Check --classes or --single-class')
        score = float(item['score']) if prediction else -1.
        if prediction and not 0 <= score <= 1:
            raise ValueError('Prediction score must be finite and in [0, 1]')
        box = read_box(item, dtype=np.float64)
        if (box[:3] < limits[:3]).any() or (box[:3] >= limits[3:]).any():
            stats['outside_grid'] += 1
            continue
        if name in ranges and math.hypot(*box[:2]) >= ranges[name]:
            stats['outside_radius'] += 1
            continue
        attr = item.get('attribute_name')
        if attr is not None and not isinstance(attr, str):
            raise ValueError('attribute_name must be a string or null')
        if prediction and attr is None:
            attr = predicted_attribute(name, box[7:])
            stats['predicted_attributes_from_speed'] += int(bool(attr))
        # The devkit matcher accepts duck-typed boxes. DetectionBox itself
        # hard-codes ten class names and cannot represent an unlabelled yaw.
        yaw = box[6] / 2
        boxes.append(SimpleNamespace(
            sample_token=token, detection_name=name, detection_score=score,
            translation=tuple(box[:3]), size=tuple(box[[4, 3, 5]]),
            rotation=(math.cos(yaw), 0., 0., math.sin(yaw)),
            velocity=tuple(box[7:]), attribute_name=attr or ''))
    return boxes


def coverage(boxes):
    return dict(mATE=len(boxes), mASE=len(boxes),
                mAOE=sum(math.isfinite(b.rotation[0]) for b in boxes),
                mAVE=sum(math.isfinite(b.velocity[0]) for b in boxes),
                mAAE=sum(bool(b.attribute_name) for b in boxes))


def applicable(name, metric):
    if name == 'traffic_cone' and metric == 'mAOE':
        return False
    return name not in ('traffic_cone', 'barrier') or metric not in ('mAVE', 'mAAE')


def mean(values):
    valid = [v for v in values if v is not None]
    return float(np.mean(valid)) if valid else None


def score_records(truth, predictions, classes, pc_range, single_class=False,
                  range_mode='class', include_empty_classes=False, curves=None):
    """Use (scene, timestamp) as the only frame identity in both input streams."""
    if not classes or len(set(classes)) != len(classes) or (single_class and len(classes) != 1):
        raise ValueError('Specify a unique, nonempty list of categories')
    limits = np.asarray(pc_range, dtype=np.float64)
    if (limits.shape != (6,) or not np.isfinite(limits).all()
            or (limits[3:] <= limits[:3]).any()):
        raise ValueError('Invalid pc_range')
    if range_mode not in ('class', 'grid'):
        raise ValueError('Expected class or grid range mode')
    ranges = {c: CONFIG.class_range[c] for c in classes
              if range_mode == 'class' and c in CONFIG.class_range}
    truth = list(truth)
    coordinates = {frame.get('coordinate_frame', 'lidar') for frame in truth}
    if len(coordinates) > 1:
        raise ValueError('Cannot score multiple coordinate frames together')
    gt, pred = index_frames(truth), index_frames(predictions)
    if not gt:
        raise ValueError('Empty evaluation split')
    if gt.keys() != pred.keys():
        raise ValueError(f'Frame mismatch: missing={list(gt.keys()-pred.keys())[:3]}, '
                         f'unexpected={list(pred.keys()-gt.keys())[:3]}')
    gt_boxes, pred_boxes = EvalBoxes(), EvalBoxes()
    filtered = dict(gt=Counter(), predictions=Counter())
    for i, key in enumerate(gt):
        pred[key] = view_objects(pred[key], truth[i].get('_views'))
        for source, destination, label in ((gt, gt_boxes, 'gt'), (pred, pred_boxes, 'predictions')):
            try:
                boxes = convert(source[key], str(i), classes, limits, single_class,
                                ranges, source is pred, filtered[label])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f'{label} {key}: {exc}') from exc
            destination.add_boxes(str(i), boxes)

    all_gt, all_pred = gt_boxes.all, pred_boxes.all
    present = {b.detection_name for b in all_gt}
    evaluated = [c for c in classes if c in present or include_empty_classes]
    targets = {c: [b for b in all_gt if b.detection_name == c] for c in classes}
    labeled = {c: coverage(boxes) for c, boxes in targets.items()}
    available = {m: any(applicable(c, m) and labeled[c][m] for c in present) for m in ERRORS}
    per_class = {}
    for name in classes:
        outputs = [b for b in all_pred if b.detection_name == name]
        support, predicted = labeled[name], coverage(outputs)
        gt_count = len(targets[name])
        # Avoid silently discarding only the difficult predictions in nanmean.
        for metric in ('mAOE', 'mAVE'):
            if (applicable(name, metric) and support[metric]
                    and 0 < predicted[metric] < len(outputs)):
                raise ValueError(f'{name}: partially missing predictions for {metric}')
        aps, errors = {}, {}
        per_class[name] = dict(gt=gt_count, predictions=len(outputs), labeled=support,
                               included=name in evaluated, AP=aps, tp_errors=errors)
        for distance in CONFIG.dist_ths:
            md = accumulate(gt_boxes, pred_boxes, name, center_distance, distance)
            aps[str(distance)] = calc_ap(md, CONFIG.min_recall, CONFIG.min_precision)
            if curves is not None:
                curves.setdefault(name, {})[str(distance)] = md.serialize()
            if distance == CONFIG.dist_th_tp:
                per_class[name]['max_recall_grid_2m'] = float(md.max_recall)
                for metric, key in ERRORS.items():
                    use = (applicable(name, metric) and available[metric]
                           and (not gt_count or support[metric] > 0))
                    errors[metric] = calc_tp(md, CONFIG.min_recall, key) if use else None
        per_class[name]['AP_mean'] = mean(aps.values())

    m_ap = mean(per_class[c]['AP_mean'] for c in evaluated)
    averages = {m: mean(per_class[c]['tp_errors'][m] for c in evaluated) for m in ERRORS}
    scores = {key: max(0., 1. - error) for key, error in averages.items() if error is not None}
    weight = CONFIG.mean_ap_weight
    combined = ((weight * m_ap + sum(scores.values())) / (weight + len(scores))
                if m_ap is not None and scores else None)
    return dict(mAP=m_ap, NDS=combined if len(scores) == len(ERRORS) else None,
                NDS_custom=combined, **averages, tp_scores=scores, frames=len(gt),
                gt=len(all_gt), predictions=len(all_pred), filtered=filtered, per_class=per_class,
                protocol=dict(coordinates=coordinates.pop(), pc_range=limits.tolist(), range_mode=range_mode,
                              class_radius_m=ranges, classes=evaluated, single_class=single_class,
                              include_empty_classes=include_empty_classes, ap_weight=weight,
                              distance_m=CONFIG.dist_ths, tp_distance_m=CONFIG.dist_th_tp,
                              min_recall=CONFIG.min_recall, min_precision=CONFIG.min_precision,
                              max_predictions_per_frame=CONFIG.max_boxes_per_sample,
                              attributes='explicit or MMDet3D speed heuristic for predictions'))


def summary(report):
    return {k: report[k] for k in SUMMARY}


def score_dataset(ds, predictions, output, curves_path=None):
    curves = {} if curves_path else None
    truth = ground_truth(ds.root, ds.split, getattr(ds, 'supervision_cameras', None))
    if getattr(ds, 'train_limit', 0):
        truth = islice(truth, ds.train_limit)
    report = score_records(truth, predictions, ds.CLASSES,
                           ds.pc_range, ds.single_class, curves=curves)
    if output is not None:
        write_json(output, report)
    if curves_path:
        write_json(curves_path, curves)
    return summary(report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data/mini'))
    p.add_argument('--predictions', required=True, type=Path)
    p.add_argument('--work-dir', type=Path, default=Path('work_dirs/score'))
    p.add_argument('--split', default='val', choices=['train', 'val', 'test', 'all'])
    p.add_argument('--config', default='configs/bevdet_r50.py')
    p.add_argument('--settings', type=Path, help='training settings.json (overrides --config)')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--classes', nargs='+')
    group.add_argument('--single-class', action='store_true')
    p.add_argument('--range-mode', choices=['class', 'grid'], default='class')
    p.add_argument('--include-empty-classes', action='store_true')
    args = p.parse_args()
    if args.settings:
        config = read_json(args.settings)['config']
    else:
        from mmcv import Config
        config = Config.fromfile(args.config)
    single = args.single_class or (not args.classes and config.get('single_class', False))
    classes = ['obstacle'] if single else (args.classes or config['classes'])
    curves = {}
    names = config.get('supervision_cameras', config.get('cameras'))
    report = score_records(ground_truth(args.data, args.split, names), read_json(args.predictions),
                           classes, config['pc_range'], single, args.range_mode,
                           args.include_empty_classes, curves)
    write_json(args.work_dir / 'nuscenes_metrics.json', report)
    write_json(args.work_dir / 'nuscenes_curves.json', curves)
    print(f"{report['frames']} frames, {report['gt']} GT, {report['predictions']} predictions")
    print(summary(report))
    print(args.work_dir / 'nuscenes_metrics.json')


if __name__ == '__main__':
    main()
