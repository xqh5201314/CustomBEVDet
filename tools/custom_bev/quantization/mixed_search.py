"""Search FP16 fallbacks using measured INT8 release engines on labeled validation frames."""

import argparse
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace

from .cli import ORT, TOOLS, build, run, verify_files
from .common import calibration_rows, digest, load, save, stats
from .layer_audit import conv_types, production
from .mixed_policy import check_gt, check_precision, policies, ranking, choose
from .report import evaluate
from .mixed_report import finish
from .evidence import bind_score, source_inputs, verify_score

METHODS = ('int8_minmax', 'int8_entropy', 'int8_qdq')


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True, help='Existing quantize run')
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--study', type=Path, required=True)
    p.add_argument('--audit', type=Path, help='Default OUT/layer_audit')
    p.add_argument('--output', type=Path, help='New search directory, default OUT/mixed_search')
    p.add_argument('--modes', nargs='+', choices=METHODS, help='Default all audited INT8 modes')
    p.add_argument(
        '--steps',
        type=int,
        nargs='+',
        default=[0, 4, 12, 24, 40],
        help='Cumulative additional FP16 layers. Always rebuild step 0',
    )
    p.add_argument('--layer-weight', type=float, default=0.5)
    p.add_argument(
        '--refine', type=int, default=3, help='Maximum extra builds after the initial grid'
    )
    p.add_argument('--max-drop', type=float, default=0.005, help='Absolute GT loss limit')
    p.add_argument('--min-retention', type=float, default=0.95, help='Minimum GT ratio vs PTH')
    p.add_argument('--min-agreement', type=float, help='Default det .90, occ .97')
    p.add_argument('--objective', choices=['p50_ms', 'p95_ms', 'mean_ms'], default='p50_ms')
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--repeats', type=int, default=10)
    p.add_argument('--rounds', type=int, default=2, help='Fresh timing rounds for eligible plans')
    p.add_argument('--lidar-dim', type=int, default=5)
    p.add_argument(
        '--plan-only', action='store_true', help='Check inputs and show layer order on CPU'
    )
    p.add_argument(
        '--resume', action='store_true', help='Recheck completed trials of the same search'
    )
    p.add_argument('--diagnostic', action='store_true', help='Export the winning val plan as a review-only ZIP')
    a = p.parse_args()
    if (
        min(a.steps) < 0
        or a.refine < 0
        or a.warmup < 0
        or a.lidar_dim < 3
        or min(a.repeats, a.rounds) < 1
        or any(
            v is not None and not 0 <= v <= 1
            for v in (a.layer_weight, a.max_drop, a.min_retention, a.min_agreement)
        )
    ):
        p.error('Invalid fallback count, threshold or timing setting')
    a.out, a.data, a.study = a.out.resolve(), a.data.resolve(), a.study.resolve()
    a.audit = (a.audit or a.out / 'layer_audit').resolve()
    a.output = (a.output or a.out / 'mixed_search').resolve()
    a.logs = a.output / 'logs'
    a.split = 'val'
    return a


def prepare(a):
    record = load(a.out / 'run.json')
    cfg = record['config']
    a.task, a.weights = cfg['task'], cfg['weights']
    if a.min_agreement is None:
        a.min_agreement = 0.90 if a.task == 'det' else 0.97
    if (
        a.task not in ('det', 'occ')
        or digest(a.study / a.task / a.weights) != cfg['checkpoint_sha256']
        or digest(a.data / 'frames.json') != cfg['frames_sha256']
    ):
        raise ValueError('Source checkpoint or dataset mismatch')
    verify_files(a.out, record['sha256'])
    audit = load(a.audit / 'audit.json')
    if (
        audit['config'] != cfg
        or audit['task'] != a.task
        or audit['split'] != 'val'
        or load(a.audit / 'status.json')['status'] not in ('review', 'passed', 'failed')
        or any(
            r['status'] == 'failed'
            for r in audit['layers']
            if r['pair']
            in (
                'pth vs onnx',
                'pth vs fp32',
                'onnx vs fp32',
                'pth release vs diagnostic',
                'onnx release vs diagnostic',
                'fp32 release vs diagnostic',
            )
        )
    ):
        raise ValueError('Need a matching val layer audit with valid FP32 alignment')
    a.modes = list(dict.fromkeys(a.modes or [m for m in METHODS if m in audit['engines']]))
    if not a.modes or not set(a.modes) <= set(cfg['modes']) & set(audit['engines']):
        raise ValueError('Run audit-layers for requested INT8 modes first')
    validation = [f['timestamp'] for f in load(a.data / 'frames.json') if f.get('split') == 'val']
    if (
        not validation
        or len(validation) != audit['frames']
        or [validation[i] for i in audit['layer_frames']] != audit['timestamps']
    ):
        raise ValueError('Validation order differs from audit')
    calib = load(a.out / 'calib/manifest.json')
    selected = calibration_rows(a.data, cfg['calib_frames'])
    if [x['timestamp'] for x in selected] != [x['timestamp'] for x in calib]:
        raise ValueError('Calibration set differs from training split')
    policy = load(a.out / 'policy.json')
    sensitivity = load(a.out / 'sensitivity.json')
    if not sensitivity['frames'] or not set(sensitivity['frames']) <= {
        f['timestamp'] for f in calib
    }:
        raise ValueError('Unexpected sensitivity samples')
    names = set(load(a.out / 'fp32' / a.task / 'convs.json'))
    if names != set(policy['quantize']) | set(policy['protect']):
        raise ValueError('Incomplete source policy')
    a.baselines = [m for m in ('fp32', 'fp16') if m in cfg['modes']]
    orders, cases = {}, []
    for mode in a.baselines + a.modes:
        folder = a.out / mode / a.task
        seal = load(folder / 'manifest.json')
        verify_files(a.out, seal['sha256'])
        key = str(Path(mode) / a.task / 'model.engine')
        if (
            mode in audit['engines']
            and seal['sha256'][key] != audit['engines'][mode]['release_sha256']
        ):
            raise ValueError('Stale audit engine ' + mode)
        if mode in a.baselines:
            continue
        weights = conv_types(load(folder / 'layers.json'), names)
        orders[mode] = ranking(policy, sensitivity, audit, mode, weights, a.layer_weight)
        for item in policies(policy, orders[mode], a.steps):
            code = '{}_{:03d}'.format(mode, len(item['fallback']))
            cases.append(dict(id=code, mode=mode, policy=item))
            print(code, 'INT8 candidates', len(item['quantize']), 'fallback', item['fallback'][:3])
    evaluation = dict(split='val', labels=True, warmup=a.warmup, repeats=a.repeats, lidar_dim=a.lidar_dim)
    return dict(
        source=record,
        evaluation=evaluation,
        sources=source_inputs(a, cfg, evaluation),
        audit_sha256=digest(a.audit / 'audit.json'),
        thresholds=dict(
            max_drop=a.max_drop, min_retention=a.min_retention, min_agreement=a.min_agreement
        ),
        objective=a.objective,
        warmup=a.warmup,
        repeats=a.repeats,
        rounds=a.rounds,
        lidar_dim=a.lidar_dim,
        layer_weight=a.layer_weight,
        validation=validation,
        orders=orders,
        cases=cases,
        refine=a.refine,
    )


def inputs(a, root, plan):
    # The temporary workspace holds one candidate at a time. Only the locked
    # source builder and the real six-input training calibration set are used.
    args = SimpleNamespace(**vars(a))
    args.modes, args.onnx_modes = a.baselines, ['fp32']
    baselines = production(args, root)
    if baselines['fp32']['timestamps'] != plan['validation']:
        raise ValueError('Fresh reference and audit differ')
    for key in ('libcustom_pool.so', 'build_engine', 'custom_infer', 'timing.cache'):
        if (a.out / key).is_file():
            shutil.copy2(a.out / key, root / key)
    shutil.copytree(a.out / 'calib', root / 'calib')
    verify_files(
        root,
        {
            k: v
            for k, v in plan['source']['sha256'].items()
            if k in ('calib/manifest.json', 'libcustom_pool.so', 'custom_infer', 'build_engine')
        },
    )
    return baselines


def bench(a, model, dest, log, n):
    run(log, a.out / 'custom_infer', model, a.data, 'val', dest, '--bench', a.warmup, a.repeats)
    times = [float(x) for x in (dest / 'timing_ms.txt').read_text().split()]
    if len(times) != n * a.repeats:
        raise ValueError('Incomplete timings')
    stats(times)
    return times


def preserve(root, dest, task, mode):
    """Keep a package-compatible trial. Share identical large ONNX files by hard link."""
    model = root / mode / task
    manifest = load(model / 'manifest.json')
    for key in manifest['sha256']:
        src, dst = root / key, dest / key
        dst.parent.mkdir(exist_ok=True, parents=True)
        if key == 'fp32/' + task + '/model.onnx':
            shared = dest.parent / 'base.onnx'
            if not shared.exists():
                shutil.copyfile(src, shared)
            try:
                os.link(str(shared), str(dst))
                continue
            except OSError:
                pass
        shutil.copyfile(src, dst)
    for filename in ('manifest.json', 'build.log', 'quant.log'):
        if (model / filename).exists():
            shutil.copyfile(model / filename, dest / mode / task / filename)
    verify_files(dest, manifest['sha256'])
    return manifest


def trial(a, root, plan, case, dest):
    from tools.custom_bev.validate import validate

    task, mode, policy = a.task, case['mode'], case['policy']
    base = root / 'fp32' / task
    save(root / 'policy.json', policy)
    build(SimpleNamespace(out=root, task=task, modes=[mode], inspect_fallback=True))
    model = root / mode / task
    if mode == 'int8_qdq':
        if not (model / 'torch').exists():
            (model / 'torch').symlink_to(base / 'torch')
        run(model / 'ort.log', ORT, TOOLS / 'ort_infer.py', root / mode, '--tasks', task)
    times = bench(a, model, model / 'cpp', model / 'bench.log', len(plan['validation']))
    args = SimpleNamespace(
        build=root / mode, study=a.study, weights=a.weights, data=a.data, split='val', labels=True
    )
    result = validate(args, task, base, model if mode == 'int8_qdq' else base, mixed=True)
    if not result['passed'] or result['timestamps'] != plan['validation']:
        raise ValueError('Candidate input or output mismatch: ' + str(result['errors']))
    names = set(policy['quantize']) | set(policy['protect'])
    actual = conv_types(load(model / 'layers.json'), names)
    result['errors'].extend(check_precision(policy, actual))
    result['errors'].extend(check_gt(result, task, a.min_retention))
    result = evaluate(result, task, mode, a.max_drop, a.min_agreement)
    manifest = preserve(root, dest, task, mode)
    result.update(
        weights=manifest['weights'],
        onnx=manifest['onnx'],
        engine_bytes=(model / 'model.engine').stat().st_size,
    )
    performance = {'pth': {'device': plan['device']}, mode: dict(stats(times), times_ms=times)}
    bind_score(dest, mode, result, plan['source']['config'], plan['evaluation'],
               plan['thresholds'], plan['sources'], performance)
    save(dest / mode / task / 'alignment.json', result)
    save(dest / 'precision.json', actual)
    save(dest / 'status.json', dict(status=result['status']))
    save(
        dest / 'comparison.json',
        dict(
            task=task,
            status=result['status'],
            inputs=plan['source']['config'],
            performance=performance,
            evaluation=plan['evaluation'],
            limits=plan['thresholds'],
            results={mode: result},
        ),
    )
    info = dict(
        id=case['id'],
        mode=mode,
        fallback=policy['fallback'],
        int8=sum(v['weight'] == 'Int8' for v in actual.values()),
        half=sum(v['weight'] == 'Half' for v in actual.values()),
        status=result['status'],
        errors=result['errors'],
        agreement=result['agreement'],
        delta=result['engine_minus_pth'],
        gt=result['metrics']['engine'],
        times_ms=times,
        latency=stats(times),
        sha256=digest(model / 'model.engine'),
    )
    save(dest / 'trial.json', info)
    return info


def run_case(a, root, plan, base, case, rows):
    folder = a.output / 'trials'
    dest = folder / case['id']
    if dest.exists():
        model = dest / case['mode'] / a.task
        row = load(dest / 'trial.json')
        verify_files(dest, load(model / 'manifest.json')['sha256'])
        report = load(dest / 'comparison.json')
        alignment = verify_score(dest, case['mode'], report, plan['sources'])
        if (report['inputs'] != plan['source']['config'] or report['limits'] != plan['thresholds']
                or report['evaluation'] != plan['evaluation']
                or report['performance'][case['mode']]['times_ms'] != row['times_ms']
                or alignment['engine_minus_pth'] != row['delta']):
            raise ValueError('Resume evaluation mismatch for ' + case['id'])
        weights = load(dest / 'precision.json')
        names = set(case['policy']['quantize']) | set(case['policy']['protect'])
        if (
            load(dest / 'policy.json') != case['policy']
            or conv_types(load(model / 'layers.json'), names) != weights
            or row['int8'] != sum(w['weight'] == 'Int8' for w in weights.values())
            or row['half'] != sum(w['weight'] == 'Half' for w in weights.values())
            or row['latency'] != stats(row['times_ms'])
            or row['errors'] != alignment['errors']
            or alignment != load(dest / 'comparison.json')['results'][case['mode']]
            or row['id'] != case['id']
            or row['sha256'] != digest(model / 'model.engine')
            or alignment['timestamps'] != plan['validation']
            or alignment['metrics']['pth'] != base['fp32']['metrics']['pth']
            or alignment['metrics']['engine'] != row['gt']
            or alignment['agreement'] != row['agreement']
            or alignment['status'] != row['status']
            or row['fallback'] != case['policy']['fallback']
            or row['mode'] != case['mode']
        ):
            raise ValueError('Resume evidence mismatch for ' + case['id'])
    else:
        partial = Path(tempfile.mkdtemp(prefix='.pending-', dir=str(folder)))
        row = trial(a, root, plan, case, partial)
        partial.rename(dest)
    rows.append(row)
    print(
        'trial',
        row['id'],
        row['status'],
        'agreement',
        row['agreement'],
        'p50',
        row['latency']['p50_ms'],
        'errors',
        row['errors'],
        flush=True,
    )
    save(a.output / 'progress.json', rows)


def refinement(plan, rows):
    """Spend one extra build around the fastest feasible prefix or closer to FP16."""
    best = choose(rows, plan['objective'])
    options = []
    for mode, order in plan['orders'].items():
        group = [r for r in rows if r['mode'] == mode]
        tried = sorted(len(r['fallback']) for r in group)
        if not tried:
            continue
        if best:
            # Time does not have to be monotonic in the number of FP16 layers.
            # Examine both sides of the current winner, earlier prefixes first.
            if best['mode'] != mode:
                continue
            center = len(best['fallback'])
            left = max([k for k in tried if k < center] or [0])
            right = min([k for k in tried if k > center] or [len(order) - 1])
            for start, end in ((left, center), (center, right)):
                if end - start > 1:
                    options.append((0, 0, mode, (start + end) // 2))
                    break
        else:
            # The closest method may still lose substantial GT accuracy.
            # Prefer one that passed the GT limits and only missed agreement.
            last, limit = tried[-1], len(order) - 1
            if last >= limit:
                continue
            near = min((len(r['errors']), -(r['agreement'] or 0)) for r in group)
            target = min(limit, max(last + 1, len(order) - max(1, (len(order) - last) // 3)))
            options.append((*near, mode, target))
    if not options:
        return None
    _, _, mode, k = min(options)
    source = next(
        case['policy']
        for case in plan['cases']
        if case['mode'] == mode and not case['policy']['fallback']
    )
    policy = list(policies(source, plan['orders'][mode], [k]))[-1]
    return dict(id='{}_{:03d}'.format(mode, k), mode=mode, policy=policy)


def refine_search(a, root, plan, base, rows):
    extra = []
    for _ in range(plan['refine']):
        case = refinement(plan, rows)
        if case is None:
            break
        extra.append(case)
        save(a.output / 'refinements.json', extra)
        run_case(a, root, plan, base, case, rows)


def retime(a, root, plan, base, rows):
    from tools.custom_bev.validate import validate

    task = a.task
    count = len(plan['validation'])
    check_dir = root / 'check' / task
    check_dir.mkdir(parents=True)
    shutil.copyfile(root / 'fp32' / task / 'model.json', check_dir / 'model.json')
    args = SimpleNamespace(
        build=check_dir.parent,
        study=a.study,
        weights=a.weights,
        split='val',
        data=a.data,
        labels=True,
    )
    work = {}
    for mode, result in base.items():
        verify_files(a.out, load(a.out / mode / task / 'manifest.json')['sha256'])
        work[mode] = (a.out / mode / task, result['metrics']['engine'], result['agreement'])
    for row in rows:
        if row['status'] != 'passed':
            continue
        directory = a.output / 'trials' / row['id']
        model = directory / row['mode'] / task
        verify_files(directory, load(model / 'manifest.json')['sha256'])
        if digest(model / 'model.engine') != row['sha256']:
            raise ValueError('Different plan for retiming')
        work[row['id']] = (model, row['gt'], row['agreement'])
    rounds = {k: [] for k in work}
    for n in range(a.rounds):
        order = list(work)
        if n % 2:
            order.reverse()
        for key in order:
            model, gt, agreement = work[key]
            log = a.logs / ('timing_{}_{}.log'.format(n, key))
            times = bench(a, model, check_dir / 'cpp', log, count)
            # No scoring from diagnostic features. Recheck each release run
            # against exactly the same reference and labels, outside timing.
            result = validate(args, task, root / 'fp32' / task, root / 'fp32' / task, mixed=True)
            pair = result['pairs']['pth_vs_engine']
            agree = pair.get('observed_agreement', pair['agreement'])
            if (
                not result['passed']
                or result['timestamps'] != plan['validation']
                or result['metrics']['engine'] != gt
                or agree != agreement
            ):
                raise ValueError('Non-reproducible release results for ' + key)
            rounds[key].append(times)
            print('timing', n + 1, key, stats(times)['p50_ms'], flush=True)
    save(a.output / 'timings.json', rounds)
    for row in rows:
        if row['id'] in rounds:
            row['initial_latency'] = row['latency']
            row['times_ms'] = [x for samples in rounds[row['id']] for x in samples]
            row['latency'] = stats(row['times_ms'])
    return {mode: stats([x for samples in rounds[mode] for x in samples]) for mode in base}


def main():
    a = arguments()
    plan = prepare(a)
    if a.plan_only:
        return
    import torch

    plan['device'] = torch.cuda.get_device_name(0)
    out = a.output
    if out.exists() and any(out.iterdir()):
        if not a.resume or not (out / 'plan.json').exists() or plan != load(out / 'plan.json'):
            raise ValueError('Use a fresh output or --resume with the identical plan')
        if (out / 'best.json').exists():
            raise ValueError('Search already completed. Use a new output for another search')
    out.mkdir(parents=True, exist_ok=True)
    save(out / 'plan.json', plan)
    save(out / 'status.json', dict(status='incomplete'))
    a.logs.mkdir(exist_ok=True)
    os.environ.update(
        MPLCONFIGDIR=str(a.logs / 'mpl'),
        XDG_CACHE_HOME=str(a.logs / 'cache'),
        NUMBA_CACHE_DIR=str(a.logs / 'numba'),
        CUBLAS_WORKSPACE_CONFIG=':4096:8',
        # Multi-thread CPU reductions can vary across OCC reference passes.
        # This affects verification only. Timing is measured on the GPU.
        BEV_ORT_THREADS='1' if a.task == 'occ' else '4',
    )
    with tempfile.TemporaryDirectory(prefix='mixed-int8-') as tmp:
        root = Path(tmp)
        base = inputs(a, root, plan)
        folder = out / 'trials'
        folder.mkdir(exist_ok=True)
        rows = []
        for case in plan['cases']:
            run_case(a, root, plan, base, case, rows)
        refine_search(a, root, plan, base, rows)
        latency = retime(a, root, plan, base, rows)
        if source_inputs(a, plan['source']['config'], plan['evaluation']) != plan['sources']:
            raise ValueError('Dataset or checkpoint changed during search')
        finish(a, plan, base, rows, latency)


if __name__ == '__main__':
    main()
