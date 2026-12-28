"""Produce portable, offline layer tables with separate release and diagnostic results."""

from collections import Counter
import csv
import json
from pathlib import Path

from .common import save


def scores(a, reports):
    names = ('mAP', 'NDS', 'NDS_custom') if a.task == 'det' else ('miou', 'occupied_iou')
    base = reports['fp32']['metrics']['pth']
    models = [('pth', 'fp32', 'pth'), ('onnx', 'fp32', 'onnx')]
    if 'int8_qdq' in a.modes:
        models.append(('onnx_qdq', 'int8_qdq', 'onnx'))
    models.extend((mode, mode, 'engine') for mode in a.modes)
    result = []
    for label, mode, backend in models:
        raw = reports[mode]
        values = raw['metrics'][backend]
        pair = raw['pairs'].get('pth_vs_' + backend, {})
        agree = pair.get('observed_agreement', pair.get('agreement', 1.0))
        metrics = {name: values.get(name) for name in names}
        deltas = {
            'delta_' + k: v - base[k] if v is not None and base.get(k) is not None else None
            for k, v in metrics.items()
        }
        status = 'passed' if mode == 'fp32' else 'review'
        if a.max_drop is not None or a.min_agreement is not None:
            valid = [v for v in deltas.values() if v is not None]
            loss = a.max_drop is not None and (not valid or min(valid) < -a.max_drop - 1e-12)
            mismatch = a.min_agreement is not None and (agree is None or agree < a.min_agreement)
            status = 'failed' if loss or mismatch else 'passed'
        if backend == 'engine' and raw['status'] == 'failed':
            status = 'failed'
        result.append(
            dict(
                model=label,
                frames=raw['frames'],
                agreement=agree,
                max_abs=max(pair.get('max_abs', {}).values(), default=0.0),
                status=status,
                **metrics,
                **deltas,
            )
        )
    return result


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(a, reports, engines, plan, ids, rows):
    gt = scores(a, reports)
    for model in gt:
        label = model['model'] + ' release vs diagnostic'
        model['diagnostic_rel_l2'] = max(
            r['relative_l2'] for r in rows if r['kind'] == 'endpoint' and r['pair'] == label
        )
    for row in rows:
        target = row['pair'].split(' vs ')[-1]
        engine = engines.get(target, {})
        for kind in ('release', 'diagnostic'):
            details = engine.get(kind + '_layers', {}).get(row['name'], {})
            row[kind + '_weight'] = details.get('weight', '')
            row[kind + '_fusion'] = details.get('fused', '')
    states = {r['status'] for r in gt + rows}
    status = 'failed' if 'failed' in states else ('review' if 'review' in states else 'passed')
    meta = reports['fp32']
    summary = dict(
        status=status,
        task=a.task,
        epoch=meta['epoch'],
        split=a.split,
        frames=meta['frames'],
        layer_frames=ids,
        timestamps=[meta['timestamps'][i] for i in ids],
        activations=len(plan),
        ops=Counter(r['op'] for r in plan),
        observed=meta['metrics']['pth'].get('observed'),
        mask=meta.get('mask'),
        config=a.config,
        engines=engines,
        thresholds=dict(
            fp32_rel_l2=a.fp32_rel_l2,
            fp32_abs=2e-5,
            max_rel_l2=a.max_rel_l2,
            min_cosine=a.min_cosine,
            max_drop=a.max_drop,
            min_agreement=a.min_agreement,
        ),
        production=gt,
        layers=rows,
    )
    if getattr(a, 'winner', None):
        summary['winner'] = a.selected
        summary['observability'] = dict(
            release='Unmodified engine outputs and inspector metadata only',
            layer='Intermediate activations from separate instrumented graphs',
            endpoint='Output drift between unmodified and instrumented graphs',
        )
        engine = engines[a.selected['mode']]
        engine['changed_weights'] = [
            name
            for name, item in engine['release_layers'].items()
            if item['weight'] != engine['diagnostic_layers'].get(name, {}).get('weight')
        ]
    write_csv(a.output / 'production.csv', gt)
    write_csv(a.output / 'layers.csv', rows)
    save(a.output / 'audit.json', summary)
    save(a.output / 'mapping.json', plan)
    template = Path(__file__).with_name('layer_report.html').read_text()
    payload = json.dumps(summary, ensure_ascii=False, allow_nan=False).replace('<', r'\u003c')
    (a.output / 'index.html').write_text(template.replace('__DATA__', payload))
    save(a.output / 'status.json', dict(status=status, layers=len(rows)))
    print(status, a.output / 'index.html')
    if status == 'failed':
        raise SystemExit('Precision checks failed. Inspect audit.json')
