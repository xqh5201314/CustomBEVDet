"""Search invariants that must not depend on TensorRT tactic choice."""

import copy
import csv
import json
from types import SimpleNamespace

import pytest

from tools.custom_bev.quantization.common import digest, load, save, stats
from tools.custom_bev.quantization.mixed_policy import (
    check_gt,
    check_precision,
    choose,
    policies,
    ranking,
    ranks,
)
from tools.custom_bev.quantization.mixed_report import finish, pool_identical, write_report
from tools.custom_bev.quantization.mixed_search import refinement, run_case

MODE = 'int8_minmax'


def inputs():
    policy = {'quantize': ['a', 'b', 'c', 'd'], 'protect': {'head': 'manual', 'neck': 'default'}}
    sensitivity = {
        'layers': [dict(name=n, relative_l2=v) for n, v in zip('abcd', [0.4, 0.01, 0.2, 0.1])]
    }
    actual = {n: dict(weight='Int8' if n != 'd' else 'Half') for n in 'abcd'}
    layers = [
        dict(
            kind='layer',
            op='Conv',
            name=n,
            relative_l2=v,
            pair='pth vs ' + MODE,
            frames=2,
            release_weight=actual[n]['weight'],
            diagnostic_weight='Int8' if n != 'c' else 'Half',
        )
        for n, v in zip('abcd', [0.01, 0.6, 0.2, 0.1])
    ]
    audit = dict(
        layers=layers, layer_frames=[0, 7], production=[dict(model=MODE, diagnostic_rel_l2=0.2)]
    )
    return policy, sensitivity, audit, MODE, actual


def test_combines_ranks_excludes_real_half_and_discounts_diagnostic_shift():
    assert ranks(dict(x=0, y=1, z=1)) == {'x': 0.0, 'y': 0.75, 'z': 0.75}
    args = inputs()
    assert [r['name'] for r in ranking(*args, layer_weight=0)] == ['a', 'c', 'b']
    assert [r['name'] for r in ranking(*args, layer_weight=1)] == ['b', 'c', 'a']
    rows = {r['name']: r for r in ranking(*args)}
    assert rows['a']['effective_layer_weight'] == pytest.approx(0.5 / 1.2)
    assert rows['c']['effective_layer_weight'] == pytest.approx(0.25 / 1.2)
    assert set(rows) == {'a', 'b', 'c'}


def test_fail_closed_on_missing_stale_or_nonfinite_evidence():
    for broken in ['missing', 'duplicate', 'stale', 'nan', 'negative', 'wrong_precision']:
        args = inputs()
        rows = args[2]['layers']
        if broken == 'missing':
            rows.pop(0)
        elif broken == 'duplicate':
            rows.append(rows[0])
        elif broken == 'stale':
            rows[0]['frames'] = 1
        elif broken == 'wrong_precision':
            rows[0]['release_weight'] = 'Half'
        elif broken == 'nan':
            rows[0]['relative_l2'] = float('nan')
        else:
            args[1]['layers'][0]['relative_l2'] = -1
        with pytest.raises(ValueError):
            ranking(*args)


def test_original_policy_immutable_prefixes_unique_and_always_int8():
    args = inputs()
    before = copy.deepcopy(args[0])
    result = list(policies(args[0], ranking(*args), [99, 1, 1, 0, 3]))
    assert [len(r['fallback']) for r in result] == [0, 1, 2]
    assert args[0] == before
    for item in result:
        assert item['protect']['head'] == 'manual'
        assert item['protect']['neck'] == 'default'
        assert not set(item['quantize']) & set(item['protect'])
        assert set(item['quantize']) & set('abc')
    assert set(result[1]['quantize']) > set(result[2]['quantize'])


def test_verify_effective_precision_and_gt():
    p = dict(quantize=['a'], protect={'b': 'mixed_search', 'c': 'manual'}, fallback=['b'])
    actual = {n: dict(weight=w) for n, w in zip('abc', ['Int8', 'Half', 'Float'])}
    assert check_precision(p, actual) == []
    actual['b']['weight'] = 'Int8'
    assert len(check_precision(p, actual)) == 2
    actual['a']['weight'] = actual['b']['weight'] = 'Half'
    assert 'No actual INT8 convolutions' in check_precision(p, actual)
    del actual['c']
    assert any('Unmapped' in error for error in check_precision(p, actual))
    result = dict(metrics=dict(pth={'mAP': 1e-5, 'NDS': 5e-6}, engine={'mAP': 0.0, 'NDS': 5e-6}))
    assert check_gt(result, 'det', 0.95) == ['mAP below relative retention limit']
    result['metrics']['engine']['mAP'] = 9.5e-6
    assert check_gt(result, 'det', 0.95) == []
    result['metrics']['engine']['NDS'] = None
    assert check_gt(result, 'det', 0.95)
    assert check_gt(result, 'occ', 0.95)


def candidate(k, elapsed, passed=True):
    return dict(
        id=f'{MODE}_{k:03d}',
        mode=MODE,
        fallback=[str(i) for i in range(k)],
        int8=12 - k,
        half=k,
        status='passed' if passed else 'failed',
        errors=[] if passed else ['GT failed'],
        agreement=0.95,
        latency=stats(elapsed),
        times_ms=elapsed,
        gt={'miou': 0.5, 'occupied_iou': 0.7},
        delta={'miou': 0.0, 'occupied_iou': 0.0},
        sha256='ab',
    )


def test_choose_actual_speed_after_all_constraints():
    bad = candidate(0, [1.0, 1.0], False)
    only_half = candidate(12, [0.4, 0.4])
    median = candidate(1, [2.0, 2.0, 10.0])
    tail = candidate(2, [3.0, 3.0, 3.0])
    assert choose([bad, only_half], 'p50_ms') is None
    rows = [bad, only_half, tail, median]
    assert choose(rows, 'p50_ms') == median
    assert choose(rows, 'p95_ms') == tail
    median['times_ms'] = [0.01]
    with pytest.raises(ValueError, match='measurements'):
        choose(rows, 'p50_ms')


def test_identical_plans_share_retime_samples_but_not_rejected_measurements():
    x, y, bad = candidate(4, [2.0, 3.0]), candidate(2, [8.0, 9.0]), candidate(3, [1.0, 1.0], False)
    third = dict(candidate(6, [4.0, 4.0]), sha256='different')
    pool_identical([x, y, bad, third])
    assert x['latency'] == y['latency'] == stats([2.0, 3.0, 8.0, 9.0])
    assert x['timing_sources'] == [x['id'], y['id']]
    assert 'timing_sources' not in bad
    assert choose([x, y, third], 'p50_ms') == third
    with pytest.raises(ValueError, match='different scores'):
        pool_identical([x, dict(y, agreement=0.5)])


def test_refine_uses_observed_winner_or_adds_protection():
    order = [dict(name=str(n)) for n in range(12)]
    plan = dict(
        orders={MODE: order},
        objective='p50_ms',
        cases=[
            dict(
                mode=MODE, policy=dict(quantize=[r['name'] for r in order], protect={}, fallback=[])
            )
        ],
    )
    rows = [candidate(0, [2], False), candidate(4, [3]), candidate(8, [4])]
    assert len(refinement(plan, rows)['policy']['fallback']) == 2
    rows[1:] = [candidate(4, [3], False), candidate(8, [4], False)]
    assert len(refinement(plan, rows)['policy']['fallback']) == 11
    rows.append(candidate(11, [4], False))
    assert refinement(plan, rows) is None


def test_report_does_not_recommend_failed_candidate(tmp_path):
    row = candidate(0, [3.0], False)
    summary = dict(results=[row], task='occ', winner=None, orders={MODE: [dict(name='b', score=1)]})
    write_report(tmp_path, summary)
    with (tmp_path / 'summary.csv').open() as f:
        assert list(csv.DictReader(f))[0]['winner'] == 'False'
    assert json.loads((tmp_path / 'search.json').read_text())['winner'] is None
    assert not (tmp_path / 'best.json').exists()
    assert '__DATA__' not in (tmp_path / 'index.html').read_text()


def test_no_feasible_search_produces_report_and_no_package(tmp_path):
    args = SimpleNamespace(
        task='occ', output=tmp_path, objective='p50_ms', warmup=1, repeats=1, rounds=2
    )
    plan = dict(
        device='mock',
        validation=[1],
        thresholds={'max_drop': 0.005},
        orders={MODE: [dict(name='conv', score=0.5)]},
    )
    gt = dict(miou=0.7, occupied_iou=0.8)
    base = {'fp32': dict(metrics=dict(pth=gt, engine=gt), agreement=1.0)}
    with pytest.raises(SystemExit, match='No eligible'):
        finish(args, plan, base, [candidate(0, [2.0], False)], {'fp32': stats([3.0])})
    assert load(tmp_path / 'status.json')['status'] == 'no_feasible_candidate'
    assert not (tmp_path / 'best.json').exists()
    assert not (tmp_path / 'deploy').exists()


def test_resume_rechecks_policy_accuracy_and_timing(tmp_path, monkeypatch):
    a = SimpleNamespace(task='occ', output=tmp_path)
    row = candidate(0, [2.5])
    row.update(int8=1, half=0)
    folder = tmp_path / 'trials' / row['id']
    model = folder / MODE / 'occ'
    model.mkdir(parents=True)
    policy = dict(quantize=['unit'], protect={}, fallback=[])
    case = dict(id=row['id'], mode=MODE, policy=policy)
    save(folder / 'policy.json', policy)
    (model / 'model.engine').write_bytes(b'unit-test')
    row['sha256'] = digest(model / 'model.engine')
    save(folder / 'trial.json', row)
    save(
        model / 'layers.json',
        dict(Layers=[dict(Name='unit', LayerType='Conv', Weights={'Type': 'Int8'})]),
    )
    save(model / 'manifest.json', dict(sha256={MODE + '/occ/model.engine': row['sha256']}))
    save(folder / 'precision.json', {'unit': dict(weight='Int8', fused='unit')})
    alignment = dict(
        timestamps=[1],
        metrics=dict(pth=row['gt'], engine=row['gt']),
        agreement=row['agreement'],
        status='passed',
        errors=[],
    )
    alignment['engine_minus_pth'] = row['delta']
    save(model / 'alignment.json', alignment)
    save(folder / 'comparison.json', dict(results={MODE: alignment}, inputs={}, limits={}, evaluation={},
        performance={MODE: dict(times_ms=row['times_ms'])}))
    # File and score binding have separate integration tests. Isolate resume checks here.
    monkeypatch.setattr('tools.custom_bev.quantization.mixed_search.verify_score',
                        lambda *args: load(model / 'alignment.json'))
    result = []

    def resume():
        run_case(a, None, dict(validation=[1], sources={}, source={'config': {}}, thresholds={}, evaluation={}), {'fp32': alignment}, case, result)

    resume()
    assert result == [row]
    save(folder / 'trial.json', dict(row, agreement=0.0))
    with pytest.raises(ValueError, match='Resume'):
        resume()
    save(folder / 'trial.json', dict(row, times_ms=[0.1]))
    with pytest.raises(ValueError, match='Resume'):
        resume()
    save(folder / 'trial.json', row)
    save(folder / 'policy.json', dict(policy, quantize=[]))
    with pytest.raises(ValueError, match='Resume'):
        resume()
    (model / 'model.engine').write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed'):
        resume()


def test_search_only_selects_a_candidate_by_default(tmp_path):
    row = candidate(1, [3.0])
    folder = tmp_path / 'trials' / row['id'] / MODE / 'occ'
    folder.mkdir(parents=True)
    (folder / 'model.engine').write_bytes(b'test')
    row['sha256'] = digest(folder / 'model.engine')
    args = SimpleNamespace(task='occ', output=tmp_path, objective='p50_ms', warmup=1,
                           repeats=1, rounds=1, diagnostic=False)
    plan = dict(device='mock', validation=[1], objective='p50_ms', thresholds={'max_drop': 0.005},
                orders={MODE: [dict(name='conv', score=0.5)]})
    base = {'fp32': dict(metrics=dict(pth=row['gt'], engine=row['gt']), agreement=1.0)}
    finish(args, plan, base, [row], {'fp32': stats([4.0])})
    best = load(tmp_path / 'best.json')
    assert best['id'] == row['id'] and best['release_status'] == 'not_evaluated'
    assert best['package'] is None and not list(tmp_path.rglob('*.zip'))
