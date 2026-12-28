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
from custom_bev.views import in_view
from custom_bev.detection_metrics import ground_truth, score_records, summary
from custom_bev.evaluate import match, metrics, objects
from custom_bev.geometry import wrap, write_json
from custom_bev.model import detector_config
from custom_bev.occ_metrics import confusion, decode_occupancy, occ_summary


BACKENDS = ('pth', 'onnx', 'engine')
PAIRS = list(combinations(BACKENDS, 2))
LIMITS = dict(raw=2e-5, score=1e-5, center_m=1e-3, size_m=1e-3, yaw_rad=1e-3, speed_mps=1e-3,
              metric=1e-4)
# Same FP32 inputs. Allow roundoff in the box transform and nine-digit CSV.
ENGINE_DECODE_LIMITS = dict(score=1e-7, center_m=1e-5, size_m=1e-5, yaw_rad=1e-5, speed_mps=1e-5)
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


def box_deltas(a, b, supervised):
    """Maximum errors for already paired, ordered rows."""
    if not len(a):
        return {}
    delta = a - b
    result = dict(score=np.max(abs(delta[:, 1])), center_m=np.linalg.norm(delta[:, 2:5], axis=1).max(),
                  size_m=np.max(abs(delta[:, 5:8])))
    if supervised['yaw']:
        result['yaw_rad'] = np.max(abs(wrap(delta[:, 8])))
    if supervised['velocity']:
        result['speed_mps'] = np.linalg.norm(delta[:, 9:], axis=1).max()
    return {k: float(v) for k, v in result.items()}


def check_engine_decode(head, raw, actual, supervised, report, frame):
    """Replay the engine's own tensors. No matching or mixed-precision waiver."""
    expected = decode_onnx(head, raw)
    report['frames'] += 1
    report['boxes'] += len(expected)
    errors = []
    if expected.shape != actual.shape:
        errors.append(f'expected {len(expected)} boxes, got {len(actual)}')
    else:
        if not np.array_equal(expected[:, 0], actual[:, 0]):
            errors.append('class or order differs')
        stats = report['decoded_max']
        for k, value in box_deltas(expected, actual, supervised).items():
            require(np.isfinite(value), f'Frame {frame}: non-finite C++ DET decoder {k}')
            stats[k] = max(stats.get(k, 0.), value)
            if value > ENGINE_DECODE_LIMITS[k]:
                errors.append(f'{k} error {value:.9g} exceeds {ENGINE_DECODE_LIMITS[k]}')
    if errors:
        report['passed'] = False
    return [f'Frame {frame}: C++ DET decoder mismatch: {detail}' for detail in errors]


def compare_boxes(a, b, supervised):
    require(a.shape == b.shape, f'Box count differs: {len(a)} vs {len(b)}')
    distance = np.linalg.norm(a[:, None, 2:5] - b[None, :, 2:5], axis=2)
    row, col = linear_sum_assignment(distance + (a[:, None, 0] != b[None, :, 0]) * 1e6)
    require(np.array_equal(a[row, 0], b[col, 0]), 'Predicted classes differ')
    return box_deltas(a[row], b[col], supervised)


def approximate_boxes(a, b, pair, supervised):
    """One-to-one matching for precision changes, including missing/extra boxes."""
    xy = np.linalg.norm(a[:, None, 2:4] - b[None, :, 2:4], axis=2)
    good = (a[:, None, 0] == b[None, :, 0]) & (xy < 0.5)
    r, c = linear_sum_assignment(np.where(good, xy, 1e6))
    ok = good[r, c]
    r, c = r[ok], c[ok]
    for key, n in [('reference', len(a)), ('candidate', len(b)), ('matched', len(r))]:
        pair[key] = pair.get(key, 0) + n
    return box_deltas(a[r], b[c], supervised)


def voxel_examples(raw, predictions, target, frame, stamp, threshold, limit):
    """Locate class flips without changing alignment thresholds or GT masking."""
    if limit <= 0:
        return []
    disagree = ((predictions['pth'] != predictions['onnx'])
                | (predictions['pth'] != predictions['engine']))
    result = []
    for index in np.flatnonzero(disagree)[:limit]:
        pos = np.unravel_index(index, disagree.shape)
        row = dict(frame=frame, timestamp=stamp, zyx=list(map(int, pos)),
                   gt=None if target is None else int(target[pos]))
        for backend in BACKENDS:
            p = raw[backend]['probability'][0]
            label = int(predictions[backend][pos])
            if p.ndim == 3:
                prob = float(p[pos])
                row[backend] = dict(label=label, probability=prob, threshold=threshold,
                                    margin=abs(prob - threshold))
            else:
                values = p[(slice(None),) + pos]
                top = np.argsort(-values, kind='stable')[:2]
                row[backend] = dict(label=label, probability=float(values[label]),
                                    second=int(top[1]), margin=float(values[top[0]] - values[top[1]]))
        result.append(row)
    return result


def validate(args, task, base=None, onnx_path=None, mixed=False):
    path = args.build / task
    base = path if base is None else base
    onnx_path = path if onnx_path is None else onnx_path
    meta = json.loads((path / 'model.json').read_text())
    head = decoder(args.study / task / args.weights) if task == 'det' else None
    if task == 'det':
        engine_decode = dict(passed=True, frames=0, boxes=0, decoded_max={}, limits=ENGINE_DECODE_LIMITS)
    frames = int((base / 'torch/count.txt').read_text())
    require(frames > 0, 'No data')
    pairs = {f'{x}_vs_{y}': dict(max_abs={}, decoded_max={}, differing_voxels=0)
             for x, y in PAIRS}
    errors, ids, examples = [], [], []
    n = {'three': 3, 'semantic': 18}.get(meta.get('occ_mode'), 2)
    totals = {name: Counter() if task == 'det' else np.zeros((n, n), np.int64) for name in BACKENDS}
    records = {name: [] for name in BACKENDS}
    if args.labels and task == 'det':
        truth = list(ground_truth(args.data, args.split, meta.get('supervision_cameras')))
        require(len(truth) == frames, 'Ground truth split length mismatch')
    count = 0
    for i in range(frames):
        cpp = path / 'cpp' / str(i)
        with np.load(base / 'torch' / f'{i}.npz') as z:
            ref = dict(z)
        with np.load(onnx_path / 'onnx' / f'{i}.npz') as z:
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
                delta = np.abs(a-b)
                stats[name] = max(stats.get(name, 0.), float(np.max(delta)))
                mae = pairs[f'{x}_vs_{y}'].setdefault('mae', {})
                mae[name] = mae.get(name, 0.) + float(delta.mean(dtype=np.float64)) / frames
        if task == 'det':
            predictions = dict(pth=ref['boxes'], onnx=decode_onnx(head, raw['onnx']),
                               engine=read_boxes(cpp / 'boxes.csv'))
            errors.extend(check_engine_decode(head, raw['engine'], predictions['engine'],
                                              meta['supervised'], engine_decode, i))
            count += len(predictions['pth'])
            for boxes in predictions.values():
                if not meta['supervised']['yaw']:
                    boxes[:, 8] = np.nan
                if not meta['supervised']['velocity']:
                    boxes[:, 9:] = np.nan
            for x, y in PAIRS:
                stats = pairs[f'{x}_vs_{y}']['decoded_max']
                pair = pairs[f'{x}_vs_{y}']
                if mixed:
                    diff = approximate_boxes(predictions[x], predictions[y], pair, meta['supervised'])
                else:
                    diff = compare_boxes(predictions[x], predictions[y], meta['supervised'])
                    pair['reference'] = pair['candidate'] = pair['matched'] = count
                for k, value in diff.items():
                    require(np.isfinite(value), f'Invalid decoded {k}')
                    stats[k] = max(stats.get(k, 0.), value)
        else:
            predictions = {k: decode_occupancy(v['probability'][0], meta.get('threshold', .5))
                           for k, v in raw.items()}
            labels = np.fromfile(cpp / 'occupied.u8', dtype='u1')
            require(np.array_equal(labels, predictions['engine'].ravel()), 'C++ OCC decoder mismatch')
            count += labels.size
            examples.extend(voxel_examples(raw, predictions, ref.get('target') if args.labels else None,
                                           i, stamp, meta.get('threshold', .5), 16 - len(examples)))
            for x, y in PAIRS:
                pair = pairs[f'{x}_vs_{y}']
                flip = predictions[x] != predictions[y]
                pair['differing_voxels'] += int(flip.sum())
                if args.labels:
                    valid = ref['target'] != 255
                    pair['observed'] = pair.get('observed', 0) + int(valid.sum())
                    pair['different_observed'] = pair.get('different_observed', 0) + int((valid & flip).sum())
        if args.labels:
            for name, output in predictions.items():
                if task == 'occ':
                    totals[name] += confusion(ref['target'], output, n)
                else:
                    # Apply the GT mask only after raw and decoded alignment.
                    if '_views' in truth[i]:
                        output = output[in_view(output[:, 2:5], truth[i]['_views'])]
                    totals[name].update(match(ref['gt'], ref['labels'], output[:, 2:], output[:, 0], output[:, 1]))
                    require(truth[i]['timestamp'] == stamp, 'GT timestamp mismatch')
                    labels = output[:, 0].astype(int)
                    require(np.array_equal(labels, output[:, 0]) and
                            ((labels >= 0) & (labels < len(meta['classes']))).all(), 'Invalid class ID')
                    records[name].append(dict(scene=truth[i]['scene'], timestamp=stamp,
                        objects=objects(output[:, 2:], labels, output[:, 1], meta['classes'])))
    for key, pair in pairs.items():
        if task == 'occ':
            pair['agreement'] = 1 - pair['differing_voxels'] / count
            if args.labels:
                require(pair['observed'] > 0, 'No observed voxels')
                pair['observed_agreement'] = 1 - pair['different_observed'] / pair['observed']
        else:
            total = pair['reference'] + pair['candidate']
            pair['agreement'] = 2 * pair['matched'] / total if total else None
        if mixed:
            continue
        if max(pair['max_abs'].values()) > LIMITS['raw']:
            errors.append(f'{key} raw tensors differ beyond tolerance')
        for k, value in pair['decoded_max'].items():
            if value > LIMITS[k]:
                errors.append(f'{key} {k} differs beyond tolerance')
        if pair['differing_voxels']:
            errors.append(f'{key} occupancy labels differ')
    result = dict(passed=not errors, errors=errors, frames=frames, timestamps=ids,
                  epoch=meta['epoch'], pairs=pairs, **{'boxes' if task=='det' else 'voxels': count})
    if task == 'det':
        result['engine_decode'] = engine_decode
    else:
        result['voxel_mismatches'] = examples
    if n == 18:
        result.update(occ_mode='semantic', mask=meta['occ_mask'])
    if args.labels:
        summarize = metrics if task == 'det' else occ_summary
        result['metrics'] = {name: summarize(c) for name, c in totals.items()}
        if task == 'det':
            if not mixed and len({c['matches'] for c in totals.values()}) != 1:
                errors.append('Ground truth match counts differ')
            for name, predictions in records.items():
                report = score_records(truth, predictions, meta['classes'], meta['pc_range'],
                                       meta.get('single_class', False))
                folder = path / ('scores/' + name if mixed else name)
                write_json(folder / 'eval_predictions.json', predictions)
                write_json(folder / 'nuscenes_metrics.json', report)
                result['metrics'][name].update(summary(report))
            for x, y in PAIRS:
                delta = {}
                for key in summary(result['metrics'][x]):
                    a, b = result['metrics'][x][key], result['metrics'][y][key]
                    if a is None and b is None:
                        continue
                    require(a is not None and b is not None, f'{x} vs {y}: incompatible {key}')
                    delta[key] = abs(a - b)
                    if not mixed and delta[key] > LIMITS['metric']:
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
