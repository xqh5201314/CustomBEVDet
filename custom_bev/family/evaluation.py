"""Evaluate native, ONNX and TensorRT predictions with identical frames and GT."""
from pathlib import Path

import numpy as np
import torch

from ..geometry import read_json, write_json
from ..taxonomy import UNKNOWN
from .model import deployment
from .pipeline import cache, frames, inputs
from .targets import Evaluator, decode, target


def differences(reference, actual, truth):
    if reference.keys() != actual.keys():
        raise ValueError(f'Incompatible output names: {list(reference)} vs {list(actual)}')
    report = {}
    for key, value in reference.items():
        other = actual[key]
        if value.shape != other.shape:
            raise ValueError(f'{key} shape mismatch: {value.shape} vs {other.shape}')
        if key == 'cls_occ_label':
            same = value.eq(other)
            if 'occ' not in truth:
                report[key] = dict(agreement=same.float().mean().item())
                continue
            valid = truth['occ'].to(value.device).ne(UNKNOWN)
            report[key] = dict(agreement=same.float().mean().item(), valid=int(valid.sum()),
                               matched_valid=int((same & valid).sum()))
        else:
            delta = (value.float() - other.float()).abs()
            report[key] = dict(mae=delta.mean().item(), max_abs=delta.max().item())
    return report


def check_manifest(path, profile):
    # M0 and M1 have identical external bindings, but a different depth count.
    # M1 ranks could read beyond the M0 depth buffer in the compiled CUDA plugin.
    manifest = Path(str(path) + '.manifest.json')
    if manifest.exists():
        data = read_json(manifest)
        stem = Path(data['config_file']).stem
        expected = profile.name if profile.task == 'joint' else profile.config
        if stem != expected:
            raise ValueError(f'Plan config {stem} does not match {expected}')
        for kind, names in [('input', profile.inputs), ('output', profile.outputs)]:
            if {x['name'] for x in data['tensors'] if x['io'] == kind} != set(names):
                raise ValueError(f'Different {kind} bindings in {manifest}')


def _runners(args, profile, model):
    yield 'torch', lambda x: deployment(model(x), profile)
    if args.onnx:
        from .ort import Runner
        yield 'onnx_hybrid', Runner(args.onnx, args.device)
    for n, path in enumerate(args.engine):
        from .runtime import Runner
        if str(path) == 'sdk':
            if not profile.engine:
                raise ValueError('No pre-built SDK plan for this profile. Supply a matching --engine path.')
            path = args.sdk / 'engine' / (profile.engine + '.engine')
        check_manifest(path, profile)
        yield f'trt_{n}_{Path(path).stem}', Runner(args.sdk, path, args.device)


def comparison(records, metrics):
    """Keep observed voxel counts separate from the much larger unobserved region."""
    summary = {}
    for backend in records[0]['differences']:
        frames_for_backend = [r['differences'][backend] for r in records]
        entry = {}
        for key in frames_for_backend[0]:
            samples = [r[key] for r in frames_for_backend]
            if key == 'cls_occ_label':
                valid = sum(row.get('valid', 0) for row in samples)
                matches = sum(row.get('matched_valid', 0) for row in samples)
                entry[key] = dict(agreement=float(np.mean([s['agreement'] for s in samples])),
                                  worst_frame=min(s['agreement'] for s in samples),
                                  valid=valid, matched_valid=matches,
                                  valid_agreement=matches / valid if valid else None)
            else:
                entry[key] = dict(mae=float(np.mean([s['mae'] for s in samples])),
                                  max_abs=max(s['max_abs'] for s in samples))
        deltas = {}
        for group, names in [('det', ('mAP', 'NDS', 'NDS_custom')),
                             ('occ', ('miou', 'occupied_iou')), ('panoptic', ('center_f1',))]:
            for name in names:
                baseline = metrics.get('torch', {}).get(group, {}).get(name)
                value = metrics.get(backend, {}).get(group, {}).get(name)
                if baseline is not None and value is not None:
                    deltas[name] = value - baseline
        summary[backend] = dict(outputs=entry, gt_delta=deltas)
    return summary


@torch.no_grad()
def evaluate(args, model):
    model.eval()
    p = model.profile
    batch = frames(args, args.split, p)
    score = args.command != 'predict'
    runners = dict(_runners(args, p, model))
    metrics = {k: Evaluator(args.root, p) for k in runners}
    history, records = {}, []
    for i, pair in enumerate(batch):
        frame = pair[0]
        gt = target(args.root, frame, p) if score else {}
        record = dict(scene=frame.get('scene'), timestamp=frame['timestamp'],
                      history=p.temporal and pair[1] is not None, differences={})
        native = hybrid = None
        shared = inputs(args.root, p, pair, args.device, history.get('torch'))
        for name, run in runners.items():
            # Identical pixels and ranks, independent caches for measuring temporal drift.
            feed = dict(shared)
            if record['history']:
                feed['adj_feats'] = history[name]['adj_feats']
                if p.stereo:
                    feed['prev_stereo_feat'] = history[name]['curr_stereo_feat']
            out = run(feed)
            if any(not torch.isfinite(t).all() for t in out.values()):
                raise FloatingPointError(f'Non-finite {name} output on frame {i}')
            history[name] = cache(out, p, history.get(name) if pair[1] is not None else None)
            if name == 'torch':
                native = out
            else:
                record['differences'][name] = differences(native, out, gt)
                if name == 'onnx_hybrid':
                    hybrid = out
                elif hybrid is not None:
                    record.setdefault('onnx_to_engine', {})[name] = differences(hybrid, out, gt)
            pred = metrics[name].update(out, frame, gt) if score else decode(out, p)
            if not score or args.save_predictions:
                prefix = args.work_dir / name / f'{i:06d}'
                prefix.parent.mkdir(parents=True, exist_ok=True)
                if 'objects' in pred:
                    write_json(prefix.with_suffix('.json'), pred.pop('objects'))
                if pred:
                    np.savez_compressed(str(prefix.with_suffix('.npz')), **pred)
        records.append(record)
        print(f'{p.name} {i+1}/{len(batch)} {record["timestamp"]} history={record["history"]}')
    results = {k: m.summary() for k, m in metrics.items()} if score else {}
    report = dict(model=p.name, checkpoint=str(args.checkpoint), split=args.split,
                  coordinate_frame=args.coordinate_frame,
                  max_gap_us=args.max_gap_us, onnx=str(args.onnx) if args.onnx else None,
                  engines=list(map(str, args.engine)), metrics=results, frames=records,
                  comparison=comparison(records, results))
    if 'onnx_to_engine' in records[0]:
        report['onnx_to_engine'] = comparison(
            [dict(differences=r['onnx_to_engine']) for r in records],
            dict(results, torch=results.get('onnx_hybrid', {})))
    path = args.work_dir / (args.command + '.json')
    write_json(path, report)
    print(path)
    for name, summary in results.items():
        det = summary.get('det', {})
        print(name, {k: v for k, v in dict(mAP=det.get('mAP'), NDS=det.get('NDS'),
              NDS_custom=det.get('NDS_custom'), mIoU=summary.get('occ', {}).get('miou'),
              center_F1=summary.get('panoptic', {}).get('center_f1')).items() if v is not None})
    failures = []
    for name, row in report['comparison'].items():
        label = row['outputs'].get('cls_occ_label')
        if label:
            print(name, label)
            if args.min_agreement is not None and label['worst_frame'] < args.min_agreement:
                failures.append(f'{name} occupancy agreement below {args.min_agreement}')
        for key, delta in row['gt_delta'].items():
            if args.max_gt_drop is not None and delta < -args.max_gt_drop:
                failures.append(f'{name} {key} delta {delta} exceeds allowed loss')
    if failures:
        raise RuntimeError('\n'.join(failures))
    return report
