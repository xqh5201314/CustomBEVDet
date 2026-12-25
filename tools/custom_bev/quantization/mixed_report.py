"""Publish the measured winner and write a standalone search report."""

import csv
import json
from pathlib import Path

from .common import digest, save, stats
from .mixed_policy import choose
from .package import package


def pool_identical(rows):
    """Don't give identical serialized plans multiple chances to win on timing noise."""
    groups = {}
    for row in rows:
        if row['status'] == 'passed':
            groups.setdefault(row['sha256'], []).append(row)
    for group in groups.values():
        if len(group) == 1:
            continue
        ids = [row['id'] for row in group]
        if any(
            row['gt'] != group[0]['gt'] or row['agreement'] != group[0]['agreement']
            for row in group
        ):
            raise ValueError('Identical engines returned different scores: ' + str(ids))
        times = [x for row in group for x in row['times_ms']]
        for row in group:
            row.update(
                timing_sources=ids,
                individual_latency=row['latency'],
                times_ms=times,
                latency=stats(times),
            )


def publish(a, plan, winner):
    folder = a.output / 'trials' / winner['id']
    mode = winner['mode']
    if digest(folder / mode / a.task / 'model.engine') != winner['sha256']:
        raise ValueError('Candidate engine changed')
    path = None
    if a.diagnostic:
        deploy = package(folder, mode, diagnostic=True)
        dest = a.output / 'diagnostics'
        dest.mkdir(exist_ok=True)
        path = dest / deploy.name
        deploy.replace(path)
    return dict(
        release_status='not_evaluated',
        id=winner['id'],
        mode=mode,
        engine=str((folder / mode / a.task / 'model.engine').relative_to(a.output)),
        policy=str((folder / 'policy.json').relative_to(a.output)),
        package=str(path.relative_to(a.output)) if path else None,
        engine_sha256=winner['sha256'],
        package_sha256=digest(path) if path else None,
        timing_sources=winner.get('timing_sources', [winner['id']]),
        objective=plan['objective'],
        latency=winner['latency'],
        metrics=winner['gt'],
        agreement=winner['agreement'],
        thresholds=plan['thresholds'],
    )


def table(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(out, summary):
    keys = ('mAP', 'NDS', 'NDS_custom') if summary['task'] == 'det' else ('miou', 'occupied_iou')
    rows = []
    for row in summary['results']:
        values = {k: row['gt'].get(k) for k in keys}
        values.update({'delta_' + k: row['delta'].get(k) for k in keys})
        rows.append(
            dict(
                id=row['id'],
                mode=row['mode'],
                status=row['status'],
                winner=row['id'] == summary['winner'],
                fallback_count=len(row['fallback']),
                int8=row['int8'],
                half=row['half'],
                agreement=row['agreement'],
                **values,
                **row['latency'],
                errors=' | '.join(row['errors']),
                fallback=' | '.join(row['fallback']),
                sha256=row['sha256'],
                timing_sources=' | '.join(row.get('timing_sources', [row['id']])),
            )
        )
    table(out / 'summary.csv', rows)
    table(
        out / 'ranking.csv',
        [
            dict(mode=mode, rank=i, **item)
            for mode, order in summary['orders'].items()
            for i, item in enumerate(order, 1)
        ],
    )
    save(out / 'search.json', summary)
    template = Path(__file__).with_name('mixed_report.html').read_text()
    payload = json.dumps(summary, ensure_ascii=False, allow_nan=False).replace('<', r'\u003c')
    (out / 'index.html').write_text(template.replace('__DATA__', payload))


def finish(a, plan, base, rows, latency):
    pool_identical(rows)
    winner = choose(rows, a.objective)
    status = 'passed' if winner else 'no_feasible_candidate'
    best = publish(a, plan, winner) if winner else None
    summary = dict(
        task=a.task,
        status=status,
        release_status='not_evaluated',
        device=plan['device'],
        objective=a.objective,
        frames=len(plan['validation']),
        split='val',
        thresholds=plan['thresholds'],
        warmup=a.warmup,
        repeats=a.repeats,
        rounds=a.rounds,
        reference=base['fp32']['metrics']['pth'],
        baselines={
            k: dict(gt=v['metrics']['engine'], agreement=v['agreement'], latency=latency[k])
            for k, v in base.items()
        },
        results=rows,
        orders=plan['orders'],
        winner=winner['id'] if winner else None,
        deployment=best,
    )
    write_report(a.output, summary)
    if best:
        save(a.output / 'best.json', best)
    save(a.output / 'status.json', dict(status=status, winner=summary['winner'], release_status='not_evaluated'))
    print(status, summary['winner'], a.output / 'index.html')
    if winner is None:
        raise SystemExit('No eligible INT8 plan. See summary.csv')
