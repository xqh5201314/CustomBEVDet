"""Check a mixed-search winner before replaying its frozen engine and diagnostic graph."""

from collections import Counter

from .cli import engine_files, onnx_dir, verify_files
from .common import MODES, calibration_rows, digest, load, stats
from .evidence import source_inputs, verify_score
from .mixed_policy import check_precision, choose, policies, ranking
from .mixed_report import pool_identical


def conv_types(layers, names):
    """Match only exact inspector tokens, including horizontally fused heads."""
    out = {}
    for layer in layers['Layers']:
        if 'Conv' not in layer['LayerType'] or 'Weights' not in layer:
            continue
        parts = set(layer['Name'].replace(' || ', ' + ').split(' + '))
        for name in parts.intersection(names):
            if name in out:
                raise ValueError('Ambiguous engine layer ' + name)
            out[name] = dict(weight=layer['Weights']['Type'], fused=layer['Name'])
    return out


def manifest(root, task, mode):
    folder = root / mode / task
    seal = load(folder / 'manifest.json')
    files = {str(p.relative_to(root)) for p in engine_files(root, task, mode)}
    if (
        seal['task'] != task
        or seal['mode'] != mode
        or set(seal['sha256']) != files
        or seal['onnx'] != str((onnx_dir(root, task, mode) / 'model.onnx').relative_to(root))
    ):
        raise ValueError('Incomplete engine manifest ' + mode)
    verify_files(root, seal['sha256'])
    layers = load(folder / 'layers.json')['Layers']
    counts = Counter(
        x['Weights']['Type'] for x in layers if 'Conv' in x['LayerType'] and 'Weights' in x
    )
    if counts != seal['weights'] or not counts or (mode == 'fp32' and set(counts) != {'Float'}):
        raise ValueError('Inspector weight mismatch ' + mode)
    return seal


def rerank(search, plan, summary, cases):
    """Recreate the final ranking from initial trials and separate, per-round samples."""
    rows = load(search / 'progress.json')
    timings = load(search / 'timings.json')
    frames = len(plan['validation'])
    n = frames * plan['repeats']
    baselines = {'fp32', 'fp16'}.intersection(plan['source']['config']['modes'])
    passed = {r['id'] for r in rows if r['status'] == 'passed'}
    settings = ('warmup', 'repeats', 'rounds', 'objective', 'thresholds')
    if (
        min(frames, plan['repeats'], plan['rounds']) < 1
        or plan['warmup'] < 0
        or summary['frames'] != frames
        or any(summary[k] != plan[k] for k in settings)
        or len(rows) != len(cases)
        or len({r['id'] for r in rows}) != len(rows)
        or set(timings) != baselines | passed
    ):
        raise ValueError('Incomplete search trials or retiming settings')
    for key, rounds in timings.items():
        if len(rounds) != plan['rounds'] or any(len(samples) != n for samples in rounds):
            raise ValueError('Incomplete timing rounds for ' + key)
        if key in baselines:
            measured = stats(x for samples in rounds for x in samples)
            if measured != summary['baselines'][key]['latency']:
                raise ValueError('Baseline timing mismatch for ' + key)
    for row, case in zip(rows, cases):
        code, mode = case['id'], case['mode']
        if (
            mode not in MODES
            or not mode.startswith('int8')
            or code != '{}_{:03d}'.format(mode, len(row['fallback']))
            or row['id'] != code
            or row['mode'] != mode
            or row['fallback'] != case['policy']['fallback']
            or row['status'] not in ('passed', 'failed')
            or len(row['times_ms']) != n
            or row['latency'] != stats(row['times_ms'])
        ):
            raise ValueError('Search trial mismatch for ' + code)
        if code in passed:
            times = [x for samples in timings[code] for x in samples]
            row.update(initial_latency=row['latency'], times_ms=times, latency=stats(times))
    pool_identical(rows)
    if rows != summary['results']:
        raise ValueError('Search results differ from recorded trials or timing rounds')
    return choose(rows, plan['objective'])


def select(a, record):
    """Resolve via canonical trial IDs only. Old searches can be replayed without trusting GT."""
    search, task = a.winner, a.task
    plan = load(search / 'plan.json')
    summary = load(search / 'search.json')
    best = load(search / 'best.json')
    status = load(search / 'status.json')
    code, mode = best['id'], best['mode']
    cases = plan['cases'] + (
        load(search / 'refinements.json') if (search / 'refinements.json').exists() else []
    )
    chosen = rerank(search, plan, summary, cases)
    if (
        plan['source'] != record
        or task != summary['task']
        or mode not in a.config['modes']
        or mode not in MODES
        or not mode.startswith('int8')
        or not status['status'] == summary['status'] == 'passed'
        or not chosen
        or not chosen['id'] == summary['winner'] == status['winner'] == code
        or chosen['mode'] != mode
        or chosen['sha256'] != best['engine_sha256']
        or chosen['latency'] != best['latency']
        or chosen.get('timing_sources', [code]) != best.get('timing_sources', [code])
        or best['objective'] != plan['objective']
        or best['thresholds'] != plan['thresholds']
        or summary['deployment'] != best
        or summary['split'] != 'val'
        or plan['lidar_dim'] != a.lidar_dim
        or best['engine'] != f'trials/{code}/{mode}/{task}/model.engine'
        or best['policy'] != f'trials/{code}/policy.json'
    ):
        raise ValueError('Search winner or source mismatch')
    trial = search / 'trials' / code
    if trial.resolve() != trial:
        raise ValueError('Unexpected candidate directory')
    model = trial / mode / task
    seal = manifest(trial, task, mode)
    hashes = seal['sha256']
    if hashes[f'{mode}/{task}/model.engine'] != best['engine_sha256']:
        raise ValueError('Winner SHA mismatch')
    for key in (
        'calib/manifest.json',
        'libcustom_pool.so',
        f'{mode}/{task}/model.json',
        f'{mode}/{task}/frustum.f32',
        seal['onnx'],
    ):
        if mode == 'int8_qdq' and key == seal['onnx']:
            continue
        if hashes[key] != record['sha256'][key.replace(mode + '/', 'fp32/')]:
            raise ValueError('Different source artifact ' + key)

    audit_path = a.audit / 'audit.json'
    audit = load(audit_path)
    baseline = manifest(a.out, task, mode)
    if (
        digest(audit_path) != plan['audit_sha256']
        or audit['config'] != a.config
        or audit['split'] != 'val'
        or audit['task'] != task
        or any(
            audit['engines'][key]['release_sha256'] != m['sha256'][f'{key}/{task}/model.engine']
            for key, m in [('fp32', a.manifests['fp32']), (mode, baseline)]
        )
    ):
        raise ValueError('Search audit or source engine mismatch')
    names = set(load(a.out / 'fp32' / task / 'convs.json'))
    original = load(a.out / 'policy.json')
    order = ranking(
        original,
        load(a.out / 'sensitivity.json'),
        audit,
        mode,
        conv_types(load(a.out / mode / task / 'layers.json'), names),
        plan['layer_weight'],
    )
    policy = load(trial / 'policy.json')
    actual = conv_types(load(model / 'layers.json'), names)
    if (
        order != plan['orders'][mode]
        or chosen['fallback'] != policy['fallback']
        or [c for c in cases if c['id'] == code] != [dict(id=code, mode=mode, policy=policy)]
        or policy != list(policies(original, order, [len(policy['fallback'])]))[-1]
        or actual != load(trial / 'precision.json')
        or set(actual) != names
        or check_precision(policy, actual)
    ):
        raise ValueError('Winner precision policy or inspector mismatch')
    calib = load(a.out / 'calib/manifest.json')
    if [r['timestamp'] for r in calib] != [
        r['timestamp'] for r in calibration_rows(a.data, a.config['calib_frames'])
    ]:
        raise ValueError('Different training calibration set')
    if mode == 'int8_qdq':
        qdq = load(model / 'calibration.json')
        if qdq['nodes'] != sorted(policy['quantize']) or qdq['frames'] != len(calib):
            raise ValueError('Winner Q/DQ calibration mismatch')

    validation, sealed = check_trial(a, trial, plan, best, chosen)
    a.candidate = trial
    a.manifests[mode] = seal
    a.modes = ['fp32', mode]
    a.sources = (
        validation
        if a.split == 'val'
        else source_inputs(a, a.config, dict(split=a.split, labels=True))
    )
    a.selected = dict(
        id=code,
        mode=mode,
        engine=best['engine'],
        engine_sha256=best['engine_sha256'],
        policy=policy,
        policy_sha256=hashes['policy.json'],
        onnx_sha256=hashes[seal['onnx']],
        manifest_sha256=digest(model / 'manifest.json'),
        search_evidence='verified' if sealed else 'legacy',
        plan_sha256=digest(search / 'plan.json'),
        best_sha256=digest(search / 'best.json'),
        timings_sha256=digest(search / 'timings.json'),
        timing_sources=chosen.get('timing_sources', [code]),
        audit_sha256=plan['audit_sha256'],
        sources=a.sources,
        release_status='not_evaluated',
    )


def check_trial(a, trial, plan, best, chosen):
    code, mode = best['id'], best['mode']
    model = trial / mode / a.task
    validation = source_inputs(a, a.config, dict(split='val', labels=True))
    if validation['timestamps'] != plan['validation']:
        raise ValueError('Search validation order mismatch')
    comparison = load(trial / 'comparison.json')
    score = comparison['results'][mode]
    row = load(trial / 'trial.json')
    if (
        comparison['inputs'] != a.config
        or comparison['task'] != a.task
        or load(trial / 'status.json')['status'] != 'passed'
        or not score['metrics']['engine'] == row['gt'] == chosen['gt'] == best['metrics']
        or not score['agreement'] == row['agreement'] == chosen['agreement'] == best['agreement']
        or score != load(model / 'alignment.json')
        or not score['status'] == comparison['status'] == row['status'] == 'passed'
        or row['id'] != code
        or row['mode'] != mode
        or row['sha256'] != best['engine_sha256']
        or row['fallback'] != chosen['fallback']
        or row['latency'] != chosen['initial_latency']
        or row['latency'] != stats(row['times_ms'])
        or score['timestamps'] != plan['validation']
    ):
        raise ValueError('Winner trial mismatch')
    # Do not silently downgrade incomplete newer evidence to the legacy format.
    sealed = (
        any(k in plan for k in ('sources', 'evaluation'))
        or 'evidence' in score
        or 'release_status' in best
        or 'evaluation' in comparison
    )
    if sealed:
        if (
            plan['sources'] != validation
            or plan['evaluation'] != comparison['evaluation']
            or comparison['limits'] != plan['thresholds']
            or comparison['performance'][mode]['times_ms'] != row['times_ms']
        ):
            raise ValueError('Changed search inputs')
        verify_score(trial, mode, comparison, validation)
    return validation, sealed
