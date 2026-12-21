"""Fail on FP32 drift, pipeline mismatches, or any changed discrete output."""
import argparse
import csv
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import mmcv
import numpy as np
import torch
from mmdet3d.core.bbox import LiDARInstance3DBoxes
from mmdet3d.models import build_head
from scipy.optimize import linear_sum_assignment

from custom_bev.dataset import public_boxes
from custom_bev.detection_metrics import ground_truth, score_records, summary
from custom_bev.evaluate import match, metrics, objects
from custom_bev.geometry import wrap, write_json
from custom_bev.model import detector_config


BACKENDS = ('pth', 'onnx', 'engine')
PAIRS = list(combinations(BACKENDS, 2))
LIMITS = dict(raw=2e-5, score=1e-5, center_m=1e-3, size_m=1e-3, yaw_rad=1e-3, speed_mps=1e-3,
              metric=1e-4)
INDEX = ('ranks_depth', 'ranks_feat', 'ranks_bev', 'interval_starts', 'interval_lengths')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def decoder(checkpoint):
    # No reimplementation of MMDetection3D conventions for ONNX. The Python
    # reference uses the real detector, the engine uses its own C++ decoder.
    cfg = mmcv.Config(torch.load(str(checkpoint), map_location='cpu')['config'])
    params = detector_config(cfg)
    return build_head(dict(params.pts_bbox_head, train_cfg=params.train_cfg.pts,
                           test_cfg=params.test_cfg.pts)).eval()


def decode_onnx(head, arrays):
    heads = {k: torch.from_numpy(v) for k, v in arrays.items()}
    b, s, c = head.get_bboxes([[heads]], [dict(box_type_3d=LiDARInstance3DBoxes)])[0]
    return np.column_stack([c.numpy(), s.numpy(), public_boxes(b)])


def read_boxes(path):
    with path.open() as f:
        reader = csv.reader(f)
        require(next(reader) == 'label,score,x,y,z,length,width,height,yaw,vx,vy'.split(','),
                'Invalid C++ box format')
        rows = [[float(x) if x else np.nan for x in row] for row in reader]
    return np.array(rows, dtype=np.float64).reshape(-1, 11)


def compare_boxes(a, b, supervised):
    require(a.shape == b.shape, f'Box count differs: {len(a)} vs {len(b)}')
    if not len(a):
        return {}
    distance = np.linalg.norm(a[:, None, 2:5] - b[None, :, 2:5], axis=2)
    row, col = linear_sum_assignment(distance + (a[:, None, 0] != b[None, :, 0]) * 1e6)
    a, b = a[row], b[col]
    require(np.array_equal(a[:, 0], b[:, 0]), 'Predicted classes differ')
    delta = a - b
    result = dict(score=np.max(abs(delta[:, 1])), center_m=distance[row, col].max(),
                  size_m=np.max(abs(delta[:, 5:8])))
    if supervised['yaw']:
        result['yaw_rad'] = np.max(abs(wrap(delta[:, 8])))
    if supervised['velocity']:
        result['speed_mps'] = np.linalg.norm(delta[:, 9:], axis=1).max()
    return {k: float(v) for k, v in result.items()}


def score(task, totals, output, ref):
    if task == 'occ':
        known, hits = ref['target'] != 255, ref['target'] == 1
        totals.update(tp=int((output & hits).sum()), fp=int((output & known & ~hits).sum()),
                      fn=int((~output & hits).sum()), observed=int(known.sum()))
    else:
        totals.update(match(ref['gt'], ref['labels'], output[:, 2:], output[:, 0], output[:, 1]))


def report_metrics(task, counts):
    if task == 'det':
        return metrics(counts)
    tp = counts['tp']
    return dict(counts, occupied_iou=tp / max(1, tp + counts['fp'] + counts['fn']))


def validate(args, task):
    path = args.build / task
    meta = json.loads((path / 'model.json').read_text())
    head = decoder(args.study / task / args.weights) if task == 'det' else None
    frames = int((path / 'torch/count.txt').read_text())
    require(frames > 0, 'No data')
    pairs = {f'{x}_vs_{y}': dict(max_abs={}, decoded_max={}, differing_voxels=0)
             for x, y in PAIRS}
    errors, ids = [], []
    totals = {name: Counter() for name in BACKENDS}
    records = {name: [] for name in BACKENDS}
    if args.labels and task == 'det':
        truth = list(ground_truth(args.data, args.split))
        require(len(truth) == frames, 'Ground truth split length mismatch')
    count = 0
    for i in range(frames):
        cpp = path / 'cpp' / str(i)
        with np.load(path / 'torch' / f'{i}.npz') as z:
            ref = dict(z)
        with np.load(path / 'onnx' / f'{i}.npz') as z:
            onnx = dict(z)
        stamp = int(ref['timestamp'])
        ids.append(stamp)
        require(int((cpp / 'timestamp.txt').read_text()) == stamp == int(onnx['timestamp']),
                f'{task} frame {i}: timestamp mismatch')
        for k in ('img', *INDEX):
            dtype, ext = ('f4', 'f32') if k == 'img' else ('i4', 'i32')
            values = np.fromfile(cpp / f'{k}.{ext}', dtype=dtype)
            if not np.array_equal(ref[k].ravel(), values):
                errors.append(f'Frame {i} input mismatch: {k}')
        names = meta['output_names']
        raw = dict(pth={k: ref[k] for k in names}, onnx={k: onnx[k] for k in names},
                   engine={k: np.fromfile(cpp / f'{k}.f32', dtype='f4').reshape(ref[k].shape)
                           for k in names})
        for x, y in PAIRS:
            stats = pairs[f'{x}_vs_{y}']['max_abs']
            for name in names:
                a, b = raw[x][name], raw[y][name]
                require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(),
                        f'{task} frame {i}: incompatible {name}')
                stats[name] = max(stats.get(name, 0.), float(np.max(abs(a-b))))
        if task == 'det':
            predictions = dict(pth=ref['boxes'], onnx=decode_onnx(head, raw['onnx']),
                               engine=read_boxes(cpp / 'boxes.csv'))
            count += len(predictions['pth'])
            for boxes in predictions.values():
                if not meta['supervised']['yaw']:
                    boxes[:, 8] = np.nan
                if not meta['supervised']['velocity']:
                    boxes[:, 9:] = np.nan
            for x, y in PAIRS:
                stats = pairs[f'{x}_vs_{y}']['decoded_max']
                diff = compare_boxes(predictions[x], predictions[y], meta['supervised'])
                for k, value in diff.items():
                    require(np.isfinite(value), f'Invalid decoded {k}')
                    stats[k] = max(stats.get(k, 0.), value)
        else:
            predictions = {k: v['probability'][0] >= meta['threshold'] for k, v in raw.items()}
            labels = np.fromfile(cpp / 'occupied.u8', dtype='u1')
            require(np.array_equal(labels, predictions['engine'].ravel()), 'C++ OCC threshold mismatch')
            count += labels.size
            for x, y in PAIRS:
                pairs[f'{x}_vs_{y}']['differing_voxels'] += int(np.count_nonzero(
                    predictions[x] != predictions[y]))
        if args.labels:
            for name, output in predictions.items():
                score(task, totals[name], output, ref)
                if task == 'det':
                    require(truth[i]['timestamp'] == stamp, 'GT timestamp mismatch')
                    labels = output[:, 0].astype(int)
                    require(np.array_equal(labels, output[:, 0]) and
                            ((labels >= 0) & (labels < len(meta['classes']))).all(), 'Invalid class ID')
                    records[name].append(dict(scene=truth[i]['scene'], timestamp=stamp,
                        objects=objects(output[:, 2:], labels, output[:, 1], meta['classes'])))
    for key, pair in pairs.items():
        if max(pair['max_abs'].values()) > LIMITS['raw']:
            errors.append(f'{key} raw tensors differ beyond tolerance')
        for k, value in pair['decoded_max'].items():
            if value > LIMITS[k]:
                errors.append(f'{key} {k} differs beyond tolerance')
        if pair['differing_voxels']:
            errors.append(f'{key} binary occupancy differs')
    result = dict(passed=not errors, errors=errors, frames=frames, timestamps=ids,
                  epoch=meta['epoch'], pairs=pairs, **{'boxes' if task=='det' else 'voxels': count})
    if args.labels:
        result['metrics'] = {name: report_metrics(task, c) for name, c in totals.items()}
        if task == 'det':
            if len({c['matches'] for c in totals.values()}) != 1:
                errors.append('Ground truth match counts differ')
            for name, predictions in records.items():
                report = score_records(truth, predictions, meta['classes'], meta['pc_range'],
                                       meta.get('single_class', False))
                write_json(path / name / 'eval_predictions.json', predictions)
                write_json(path / name / 'nuscenes_metrics.json', report)
                result['metrics'][name].update(summary(report))
            for x, y in PAIRS:
                delta = {}
                for key in summary(result['metrics'][x]):
                    a, b = result['metrics'][x][key], result['metrics'][y][key]
                    if a is None and b is None:
                        continue
                    require(a is not None and b is not None, f'{x} vs {y}: incompatible {key}')
                    delta[key] = abs(a - b)
                    if delta[key] > LIMITS['metric']:
                        errors.append(f'{x} vs {y}: {key} differs beyond tolerance')
                pairs[f'{x}_vs_{y}']['metric_abs'] = delta
            result['passed'] = not errors
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('build', type=Path)
    p.add_argument('study', type=Path)
    p.add_argument('--weights', default='best.pth')
    p.add_argument('--data', type=Path, default=Path('data/mini'))
    p.add_argument('--split', default='val')
    p.add_argument('--labels', action='store_true')
    p.add_argument('--tasks', choices=['det', 'occ'], nargs='+', default=['det', 'occ'])
    args = p.parse_args()
    dest = args.build / 'alignment.json'
    dest.write_text(json.dumps(dict(passed=False, status='incomplete')))
    reports = {task: validate(args, task) for task in args.tasks}
    ok = all(report['passed'] for report in reports.values())
    result = dict(passed=ok, limits=LIMITS, **reports)
    dest.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print('PASS' if ok else 'FAIL', dest)
    if not ok:
        raise SystemExit(1)
