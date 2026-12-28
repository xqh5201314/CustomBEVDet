"""Winner selection, replay routing and report safeguards without TensorRT or a GPU."""

from collections import Counter
import os
import sys
from types import SimpleNamespace

import pytest

from tools.custom_bev.quantization import layer_audit as audit
from tools.custom_bev.quantization.cli import engine_files, hashes, onnx_dir
from tools.custom_bev.quantization.common import digest, load, save, stats
from tools.custom_bev.quantization.evidence import bind_score, source_inputs
from tools.custom_bev.quantization.layer_winner import manifest, rerank, select
from tools.custom_bev.quantization.mixed_policy import policies, ranking


def experiment(tmp, mode='int8_entropy', legacy=False):
    out = tmp / 'quant'
    search = out / 'mixed_search'
    code = mode + '_001'
    trial = search / 'trials' / code
    a = SimpleNamespace(
        out=out,
        winner=search,
        task='det',
        audit=out / 'layer_audit',
        study=tmp / 'study',
        data=tmp / 'data',
        weights='best.pth',
        split='val',
        lidar_dim=5,
        max_drop=None,
        min_agreement=None,
        output=tmp / 'report',
        logs=tmp / 'report/logs',
    )
    for d in [a.audit, a.study / 'det', a.data, a.logs, out / 'calib', trial / 'calib']:
        d.mkdir(parents=True)
    (a.study / 'det/best.pth').write_bytes(b'checkpoint')
    save(
        a.data / 'frames.json',
        [
            dict(timestamp=1, cams=dict(camera='a')),
            dict(timestamp=2, cams=dict(camera='b'), split='val', anns='gt'),
        ],
    )
    for name in ('calib.json', 'a', 'b', 'gt'):
        (a.data / name).write_text(name)
    cfg = a.config = dict(
        task='det',
        weights=a.weights,
        modes=['fp32', mode],
        calib_frames=1,
        checkpoint_sha256=digest(a.study / 'det/best.pth'),
        frames_sha256=digest(a.data / 'frames.json'),
    )
    policy = dict(quantize=['a', 'b'], protect={})
    sensitivity = dict(layers=[dict(name=n, relative_l2=v) for n, v in zip('ab', [2, 1])])
    save(out / 'policy.json', policy)
    save(out / 'sensitivity.json', sensitivity)
    for root in (out, trial):
        save(root / 'calib/manifest.json', [dict(timestamp=1)])
        (root / 'libcustom_pool.so').write_bytes(b'plugin')

    def model(root, key, types):
        folder = root / key / 'det'
        graph = onnx_dir(root, 'det', key) / 'model.onnx'
        folder.mkdir(parents=True)
        graph.parent.mkdir(parents=True, exist_ok=True)
        graph.write_text(root.name if key == 'int8_qdq' else 'FP32')
        (folder / 'model.engine').write_text(root.name + key)
        (folder / 'frustum.f32').write_text('frustum')
        save(folder / 'model.json', dict(task='det', epoch=3))
        layers = dict(
            Layers=[
                dict(Name=n, LayerType='Conv', Weights=dict(Type=t)) for n, t in zip('ab', types)
            ]
        )
        save(folder / 'layers.json', layers)
        if key == 'int8_qdq':
            save(
                folder / 'calibration.json',
                dict(nodes=load(root / 'policy.json')['quantize'], frames=1),
            )
        seal = dict(
            mode=key,
            task='det',
            epoch=3,
            weights=Counter(types),
            onnx=str(graph.relative_to(root)),
            sha256=hashes(root, engine_files(root, 'det', key)),
        )
        save(folder / 'manifest.json', seal)
        return audit.conv_types(layers, set('ab'))

    model(out, 'fp32', ['Float', 'Float'])
    original = model(out, mode, ['Int8', 'Int8'])
    base = out / 'fp32/det'
    save(base / 'convs.json', ['a', 'b'])
    a.manifests = {'fp32': manifest(out, 'det', 'fp32')}
    record = dict(
        config=cfg,
        sha256=hashes(
            out,
            [base / name for name in ('convs.json', 'model.json', 'frustum.f32', 'model.onnx')]
            + [
                out / name
                for name in (
                    'policy.json',
                    'sensitivity.json',
                    'calib/manifest.json',
                    'libcustom_pool.so',
                )
            ],
        ),
    )
    save(out / 'run.json', record)
    source = dict(
        config=cfg,
        split='val',
        task='det',
        layer_frames=[0],
        engines={
            m: dict(release_sha256=digest(out / m / 'det/model.engine')) for m in cfg['modes']
        },
        production=[dict(model=mode, diagnostic_rel_l2=0.2)],
        layers=[
            dict(
                kind='layer',
                op='Conv',
                pair='pth vs ' + mode,
                name=n,
                relative_l2=v,
                frames=1,
                release_weight='Int8',
                diagnostic_weight='Int8',
            )
            for n, v in zip('ab', [2, 1])
        ],
    )
    save(a.audit / 'audit.json', source)
    order = ranking(policy, sensitivity, source, mode, original)
    selected = list(policies(policy, order, [1]))[-1]
    save(trial / 'policy.json', selected)
    save(trial / 'precision.json', model(trial, mode, ['Half', 'Int8']))
    folder = trial / mode / 'det'
    engine = folder / 'model.engine'
    row = dict(
        id=code,
        mode=mode,
        sha256=digest(engine),
        status='passed',
        int8=1,
        half=1,
        agreement=1,
        gt=dict(mAP=0.1),
        latency=stats([1]),
        times_ms=[1],
        fallback=['a'],
    )
    save(trial / 'trial.json', row)
    save(trial / 'status.json', dict(status='passed'))
    save(search / 'progress.json', [row])
    save(search / 'timings.json', {'fp32': [[7], [8]], code: [[2], [4]]})
    retimed = dict(row, times_ms=[2, 4], initial_latency=row['latency'], latency=stats([2, 4]))
    settings = dict(warmup=1, repeats=1, rounds=2, objective='p50_ms', thresholds={})
    best = dict(
        id=code,
        mode=mode,
        engine=str(engine.relative_to(search)),
        engine_sha256=digest(engine),
        objective='p50_ms',
        thresholds={},
        agreement=1,
        metrics=row['gt'],
        latency=retimed['latency'],
        policy=str((trial / 'policy.json').relative_to(search)),
    )
    if not legacy:
        best.update(timing_sources=[code], release_status='not_evaluated')
    save(search / 'best.json', best)
    save(
        search / 'search.json',
        dict(
            status='passed',
            task='det',
            winner=code,
            results=[retimed],
            deployment=best,
            split='val',
            frames=1,
            baselines={'fp32': dict(latency=stats([7, 8]))},
            **settings,
        ),
    )
    save(search / 'status.json', dict(status='passed', winner=code))
    plan = dict(
        source=record,
        audit_sha256=digest(a.audit / 'audit.json'),
        validation=[2],
        lidar_dim=5,
        orders={mode: order},
        cases=[dict(id=code, mode=mode, policy=selected)],
        layer_weight=0.5,
        **settings,
    )
    score = dict(
        status='passed',
        frames=1,
        timestamps=[2],
        epoch=3,
        engine_bytes=engine.stat().st_size,
        agreement=1,
        metrics=dict(engine=row['gt']),
        weights={'Half': 1, 'Int8': 1},
        onnx=load(folder / 'manifest.json')['onnx'],
    )
    comparison = dict(status='passed', task='det', inputs=cfg, results={mode: score})
    if not legacy:
        evaluation = dict(split='val', labels=True, lidar_dim=5)
        sources = source_inputs(a, cfg, evaluation)
        performance = {'pth': dict(device='cpu'), mode: dict(times_ms=[1])}
        plan.update(sources=sources, evaluation=evaluation)
        comparison.update(evaluation=evaluation, limits={}, performance=performance)
        bind_score(trial, mode, score, cfg, evaluation, {}, sources, performance)
    save(folder / 'alignment.json', score)
    save(trial / 'comparison.json', comparison)
    save(search / 'plan.json', plan)
    return a, record, trial


@pytest.mark.parametrize('mode', ['int8_entropy', 'int8_minmax', 'int8_qdq'])
def test_real_engine_and_matching_diagnostic_graph(tmp_path, monkeypatch, mode):
    a, record, trial = experiment(tmp_path, mode, legacy=mode == 'int8_minmax')
    select(a, record)
    assert a.selected['search_evidence'] == ('legacy' if mode == 'int8_minmax' else 'verified')
    assert a.modes == ['fp32', mode]
    assert a.selected['policy']['fallback'] == ['a']
    assert a.selected['timing_sources'] == [trial.name]
    assert a.selected['timings_sha256'] == digest(a.winner / 'timings.json')
    assert a.selected['engine_sha256'] != digest(a.out / mode / 'det/model.engine')
    root, diag = tmp_path / 'release', tmp_path / 'diagnostic'
    a.onnx_modes = [m for m in a.modes if m in ('fp32', 'int8_qdq')]
    runs = []

    def run(log, *cmd):
        runs.append(cmd)
        if log.name == 'runner.log':
            (root / 'custom_infer').write_bytes(b'compiled')

    def validate(*args, **kwargs):
        return dict(
            passed=True,
            errors=[],
            frames=1,
            timestamps=[2],
            pairs=dict(pth_vs_engine=dict(agreement=1)),
        )

    monkeypatch.setattr(audit, 'run', run)
    monkeypatch.setitem(
        sys.modules, 'tools.custom_bev.validate', SimpleNamespace(validate=validate)
    )
    audit.production(a, root)
    audit.diagnostics(a, root, diag)
    assert (root / 'fp32/det/model.engine').resolve() == a.out / 'fp32/det/model.engine'
    assert (root / mode / 'det/model.engine').resolve() == trial / mode / 'det/model.engine'
    assert (diag / 'policy.json').resolve() == trial / 'policy.json'
    assert (diag / 'calib').resolve() == a.out / 'calib'
    assert (diag / 'fp32/det/model.onnx').resolve() == a.out / 'fp32/det/model.onnx'
    if mode == 'int8_qdq':
        assert (diag / mode / 'det/model.onnx').resolve() == trial / mode / 'det/model.onnx'
    assert [c[1] for c in runs if c[0] == root / 'custom_infer'] == [
        root / m / 'det' for m in a.modes
    ]
    assert runs[-1][-1] == diag / 'fp32.json' and runs[-1][3] == mode


@pytest.mark.parametrize(
    'fault',
    [
        'omitted_faster_trial',
        'duplicate_case',
        'missing_round',
        'wrong_repeat_count',
        'changed_retime',
        'edited_summary',
        'wrong_pool',
        'stale_settings',
    ],
)
def test_reject_incomplete_or_inconsistent_search_timings(tmp_path, fault):
    a, record, trial = experiment(tmp_path)
    search, code = a.winner, trial.name
    summary = load(search / 'search.json')
    best = summary['deployment']
    timings = load(search / 'timings.json')
    if fault == 'omitted_faster_trial':
        initial = load(trial / 'trial.json')
        faster = dict(initial, id=initial['mode'] + '_000', fallback=[], sha256='another')
        save(search / 'progress.json', [initial, faster])
        save(
            search / 'refinements.json',
            [dict(id=faster['id'], mode=faster['mode'], policy=dict(fallback=[]))],
        )
        timings[faster['id']] = [[0.1], [0.2]]
    elif fault == 'duplicate_case':
        save(search / 'refinements.json', load(search / 'plan.json')['cases'])
    elif fault == 'missing_round':
        timings[code] = [[2, 4]]
    elif fault == 'wrong_repeat_count':
        timings[code] = [[2, 4], []]
    elif fault == 'changed_retime':
        timings[code] = [[1], [4]]
    elif fault == 'edited_summary':
        best['latency'] = stats([0.1, 0.2])
        summary['results'][0].update(times_ms=[0.1, 0.2], latency=best['latency'])
    elif fault == 'wrong_pool':
        best['timing_sources'] = [code, 'another']
    else:
        summary['rounds'] = 1
    save(search / 'timings.json', timings)
    save(search / 'search.json', summary)
    save(search / 'best.json', best)
    with pytest.raises(ValueError):
        select(a, record)


def test_same_engine_pools_all_retimes_before_tie_breaking(tmp_path):
    a, _, trial = experiment(tmp_path)
    search, code = a.winner, trial.name
    plan, summary = load(search / 'plan.json'), load(search / 'search.json')
    first = load(trial / 'trial.json')
    second = dict(first, id=first['mode'] + '_000', fallback=[])
    ids = [code, second['id']]
    cases = plan['cases'] + [dict(id=second['id'], mode=second['mode'], policy=dict(fallback=[]))]
    save(search / 'progress.json', [first, second])
    timings = load(search / 'timings.json')
    timings[second['id']] = [[6], [8]]
    save(search / 'timings.json', timings)
    # The two policies produced byte-identical engines. Their final latencies must tie.
    summary['results'] = [
        dict(
            row,
            initial_latency=row['latency'],
            individual_latency=stats(samples),
            times_ms=[2, 4, 6, 8],
            latency=stats([2, 4, 6, 8]),
            timing_sources=ids,
        )
        for row, samples in [(first, [2, 4]), (second, [6, 8])]
    ]
    assert rerank(search, plan, summary, cases)['id'] == second['id']
    summary['results'][0].update(times_ms=[2, 4], latency=stats([2, 4]))
    with pytest.raises(ValueError, match='timing rounds'):
        rerank(search, plan, summary, cases)


@pytest.mark.parametrize(
    'fault',
    ['engine', 'policy', 'precision', 'audit', 'source', 'data', 'path', 'evidence', 'manifest'],
)
def test_reject_changed_inputs_before_inference(tmp_path, fault):
    a, record, trial = experiment(tmp_path)
    folder = trial / 'int8_entropy/det'
    if fault == 'engine':
        (folder / 'model.engine').write_bytes(b'other')
    elif fault == 'policy':
        save(
            trial / 'policy.json',
            dict(quantize=['a'], protect=dict(b='mixed_search'), fallback=['b']),
        )
        path = folder / 'manifest.json'
        seal = load(path)
        seal['sha256']['policy.json'] = digest(trial / 'policy.json')
        save(path, seal)
    elif fault == 'precision':
        save(trial / 'precision.json', {})
    elif fault == 'audit':
        save(a.audit / 'audit.json', dict(load(a.audit / 'audit.json'), extra=True))
    elif fault == 'source':
        record['sha256'] = {}
    elif fault == 'data':
        (a.data / 'gt').write_text('different')
    elif fault == 'path':
        path = a.winner / 'best.json'
        save(path, dict(load(path), id='../other'))
    elif fault == 'evidence':
        path = trial / 'comparison.json'
        data = load(path)
        data['performance']['int8_entropy']['times_ms'] = [0.1]
        save(path, data)
    else:
        path = folder / 'manifest.json'
        save(path, dict(load(path), sha256={}))
    with pytest.raises(ValueError):
        select(a, record)


def test_winner_output_and_failed_state(tmp_path, monkeypatch):
    a, record, trial = experiment(tmp_path)
    before = digest(a.audit / 'audit.json')
    (trial / 'policy.json').write_text('{}')
    argv = [
        'audit-layers',
        '--study',
        a.study,
        '--data',
        a.data,
        '--out',
        a.out,
        '--winner',
        a.winner,
        '--frames',
        0,
    ]
    monkeypatch.setattr(sys, 'argv', list(map(str, argv)))
    monkeypatch.setattr(os, 'environ', os.environ.copy())
    with pytest.raises(SystemExit, match='policy.json'):
        audit.main()
    status = a.winner / 'layer_audit/status.json'
    assert load(status)['status'] == 'failed'
    assert digest(a.audit / 'audit.json') == before
    with pytest.raises(SystemExit):
        audit.arguments()
    assert load(status)['status'] == 'failed'


def test_release_outputs_are_not_diagnostic_activations(tmp_path, monkeypatch):
    import numpy as np
    from tools.custom_bev.quantization.layer_metrics import summarize
    from tools.custom_bev.quantization.layer_report import report

    mode = 'int8_entropy'
    a, record, _ = experiment(tmp_path)
    select(a, record)
    a.onnx_modes = ['fp32']
    a.max_rel_l2, a.min_cosine, a.fp32_rel_l2 = 1.5, None, 1e-4
    base = a.out / 'fp32/det'
    work = tmp_path / 'frame'
    work.mkdir()
    for name in ('torch', 'onnx'):
        (base / name).mkdir()
        np.savez(base / name / '0.npz', timestamp=2, out=np.array([1.0], 'f4'))
    save(base / 'model.json', dict(output_names=['out']))
    plan = [dict(name='out', op='Conv', tensor='out')]
    save(tmp_path / 'fp32.json', plan)
    for key, v in [('fp32', 1.0), (mode, 2.0)]:
        folder = a.out / key / 'det/cpp/0'
        folder.mkdir(parents=True)
        np.array([v], 'f4').tofile(folder / 'out.f32')

    def run(log, *cmd):
        label = log.stem[:-2]
        folder = work / label
        folder.mkdir()
        save(folder / 'shapes.json', dict(out=[1]))
        np.array([3.0 if label == mode else 1.0], 'f4').tofile(folder / 'out.f32')

    def capture(*args):
        return dict(out=np.array([1.0], 'f4'))

    monkeypatch.setattr(audit, 'run', run)
    monkeypatch.setitem(
        sys.modules, 'tools.custom_bev.quantization.layer_torch', SimpleNamespace(capture=capture)
    )
    rows = summarize(audit.frame_diffs(a, a.out, tmp_path, work, None, [2], 0))
    stats_by_kind = {r['kind']: r['relative_l2'] for r in rows if mode in r['pair']}
    assert stats_by_kind == dict(release=1.0, layer=2.0, endpoint=0.5)
    metrics = dict(mAP=0.1)
    score = dict(
        frames=1,
        timestamps=[2],
        epoch=3,
        pairs={},
        metrics=dict(pth=metrics, onnx=metrics, engine=metrics),
        status='review',
    )
    engines = {
        mode: dict(
            release_layers={'a': dict(weight='Half')}, diagnostic_layers={'a': dict(weight='Float')}
        )
    }
    with pytest.raises(SystemExit, match='Precision checks failed'):
        report(a, {'fp32': score, mode: score}, engines, plan, [0], rows)
    summary = load(a.output / 'audit.json')
    assert summary['status'] == 'failed'
    assert summary['engines'][mode]['changed_weights'] == ['a']
    assert summary['winner'] == a.selected
    assert '__DATA__' not in (a.output / 'index.html').read_text()
