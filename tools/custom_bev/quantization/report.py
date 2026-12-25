"""Compare matched frames across the real MMDet3D, ORT and TensorRT backends."""

import csv
from pathlib import Path
from types import SimpleNamespace

from .common import load, save, stats
from .cli import onnx_dir
from .evidence import bind_score


def evaluate(result, task, mode, max_drop, min_agreement):
    strict = mode == 'fp32'
    errors = result['errors']
    result['integrity_ok'] = result.pop('passed')
    pair = result['pairs']['pth_vs_engine']
    agreement = pair.get('observed_agreement', pair['agreement'])
    if min_agreement is not None and (agreement is None or agreement < min_agreement):
        errors.append('PTH vs engine agreement below threshold or undefined')
    delta = {}
    if 'metrics' in result:
        metrics = result['metrics']
        keys = ('mAP', 'NDS', 'NDS_custom') if task == 'det' else ('miou', 'occupied_iou')
        for key in keys:
            a, b = (metrics[k].get(key) for k in ('pth', 'engine'))
            if a is None or b is None:
                continue
            delta[key] = float(b - a)
            if max_drop is not None and a - b > max_drop + 1e-12:
                errors.append(key + ' loss exceeds threshold')
        if max_drop is not None and not delta:
            errors.append('No comparable task metric')
    result.update(agreement=agreement, engine_minus_pth=delta)
    gated = strict or max_drop is not None or min_agreement is not None
    result['status'] = 'failed' if errors else ('passed' if gated else 'review')
    return result


def analyze(a, sources):
    from tools.custom_bev.validate import LIMITS, validate

    out = a.out
    task = a.task
    base = out / 'fp32' / task
    meta = load(base / 'model.json')
    inputs = load(out / 'run.json')['config']
    evaluation = load(out / 'evaluation.json')
    limits = dict(fp32=LIMITS, max_drop=a.max_drop, min_agreement=a.min_agreement)
    reports, performance = {}, {}
    samples = int((base / 'torch/count.txt').read_text()) * a.repeats
    performance['pth'] = load(base / 'torch/benchmark.json')
    performance['onnx'] = load(base / 'onnx/benchmark.json')
    if 'int8_qdq' in a.modes:
        performance['onnx_qdq'] = load(out / 'int8_qdq' / task / 'onnx/benchmark.json')
    for mode in a.modes:
        path = out / mode / task
        manifest = load(path / 'manifest.json')
        args = SimpleNamespace(
            build=out / mode,
            study=a.study,
            weights=a.weights,
            split=a.split,
            data=a.data,
            labels=not a.no_labels,
        )
        result = validate(args, task, base, onnx_dir(out, task, mode), mixed=mode != 'fp32')
        result.update(
            weights=manifest['weights'],
            onnx=manifest['onnx'],
            engine_bytes=(path / 'model.engine').stat().st_size,
        )
        reports[mode] = evaluate(result, task, mode, a.max_drop, a.min_agreement)
        times = [float(x) for x in (path / 'cpp/timing_ms.txt').read_text().split()]
        performance[mode] = dict(
            stats(times), runtime='TensorRT', times_ms=times, device=performance['pth']['device']
        )
        print(
            mode,
            result['status'],
            result['agreement'],
            result['engine_minus_pth'],
            'p50_ms',
            performance[mode]['p50_ms'],
        )
        bind_score(out, mode, result, inputs, evaluation, limits, sources, performance)
        save(path / 'alignment.json', result)
    if any(m['samples'] != samples for m in performance.values()):
        raise ValueError('Mismatched benchmark sample count')
    status = 'passed'
    for state in ('review', 'failed'):
        if any(m['status'] == state for m in reports.values()):
            status = state
    summary = dict(
        status=status,
        task=task,
        epoch=meta['epoch'],
        mode=meta.get('occ_mode', 'binary') if task == 'occ' else 'det',
        inputs=inputs, evaluation=evaluation, limits=limits,
        release=dict(status='not_evaluated'),
        results=reports,
        performance=performance,
    )
    if any(m.startswith('int8') for m in a.modes):
        summary['sensitivity'] = load(out / 'sensitivity.json')
        summary['policy'] = load(out / 'policy.json')
    save(out / 'comparison.json', summary)
    write_report(out, summary)
    save(out / 'status.json', dict(status=status))
    print(out / 'index.html')
    if status == 'failed':
        raise SystemExit('Precision checks failed, see comparison.json')


def write_report(out, summary):
    import json

    perf = summary['performance']
    results = summary['results']
    with (out / 'summary.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                'model',
                'status',
                'samples',
                'mean_ms',
                'p50_ms',
                'p95_ms',
                'fps',
                'agreement_vs_pth',
                'mAP',
                'NDS',
                'NDS_custom',
                'miou',
                'occupied_iou',
            ]
        )
        for key, latency in perf.items():
            mode = {'pth': 'fp32', 'onnx': 'fp32', 'onnx_qdq': 'int8_qdq'}.get(key, key)
            src = 'pth' if key == 'pth' else ('onnx' if key.startswith('onnx') else 'engine')
            result = results[mode]
            score = result.get('metrics', {}).get(src, {})
            pair = result['pairs']['pth_vs_onnx']
            match = (
                1.0
                if src == 'pth'
                else pair.get('observed_agreement', pair['agreement'])
                if src == 'onnx'
                else result['agreement']
            )
            writer.writerow(
                [
                    key,
                    result['status'] if src == 'engine' else '',
                    *(latency[k] for k in ('samples', 'mean_ms', 'p50_ms', 'p95_ms', 'fps')),
                    match,
                    *(score.get(k) for k in ('mAP', 'NDS', 'NDS_custom', 'miou', 'occupied_iou')),
                ]
            )
    page = Path(__file__).with_name('report.html').read_text()
    data = json.dumps(summary, allow_nan=False, ensure_ascii=False).replace('<', r'\u003c')
    (out / 'index.html').write_text(page.replace('QUANT_DATA', data))
