"""Only fresh held-out results can qualify for a production package."""

from copy import deepcopy
import pytest
from tools.custom_bev.quantization.common import stats
from tools.custom_bev.quantization.mixed_policy import check_gt
from tools.custom_bev.quantization.release_policy import check_release, validate_policy


def example(kind='det'):
    meta = {'task': 'det' if kind == 'det' else 'occ'}
    minimum = {
        'det': {'mAP': 0.2, 'NDS_custom': 0.3},
        'binary': {'occupied_iou': 0.2},
        'three': {'miou': 0.3, 'obstacle_iou': 0.2, 'occupied_iou': 0.4},
        'semantic': {'miou': 0.3, 'occupied_iou': 0.4},
    }[kind]
    policy = dict(
        min_gt=minimum,
        max_drop=0.005,
        min_retention=0.95,
        min_agreement=0.9,
        min_frames=2,
        min_scenes=2,
        max_p95_ms=10,
    )
    if kind == 'det':
        meta['supervised'] = dict(yaw=True, velocity=True)
        policy['max_decoded'] = dict(
            center_m=0.2, size_m=0.5, yaw_rad=0.1, speed_mps=0.3, score=0.05
        )
    else:
        meta['occ_mode'] = kind
    pairs = {}
    for name in ('pth_vs_onnx', 'pth_vs_engine', 'onnx_vs_engine'):
        pairs[name] = dict(
            agreement=0.99,
            observed_agreement=0.98,
            decoded_max={k: 0.0 for k in policy.get('max_decoded', {})},
        )
    result = dict(
        status='passed',
        integrity_ok=True,
        errors=[],
        frames=2,
        timestamps=[1, 2],
        engine_decode=dict(passed=True, frames=2),
        pairs=pairs,
        metrics={k: dict(minimum) for k in ('pth', 'onnx', 'engine')},
    )
    evaluation = dict(split='test', labels=True, scenes=2, repeats=2)
    times = [1.0, 3.0, 4.0, 10.0]
    return result, meta, evaluation, policy, dict(stats(times), times_ms=times)


@pytest.mark.parametrize('kind', ['det', 'binary', 'three', 'semantic'])
def test_all_backends_must_meet_release_floor(kind):
    args = example(kind)
    assert check_release(*args)['status'] == 'passed'
    for backend in ['pth', 'onnx', 'engine']:
        for value in [0, None, float('nan'), 1.5]:
            changed = deepcopy(args)
            metric = next(iter(changed[3]['min_gt']))
            changed[0]['metrics'][backend][metric] = value
            assert check_release(*changed)['status'] == 'failed'


def test_same_xy_bad_geometry_and_empty_gt_never_suffice():
    args = example()
    score = args[0]
    score['pairs']['pth_vs_engine'].update(agreement=1.0)
    score['pairs']['pth_vs_engine']['decoded_max'].update(size_m=16.0, speed_mps=40.0)
    for m in score['metrics'].values():
        m.update(mAP=0.0, NDS_custom=0.0)
    release = check_release(*args)
    assert release['status'] == 'failed'
    assert all(any(key in e for e in release['errors']) for key in ('speed_mps', 'size_m', 'mAP'))
    assert check_gt(score, 'det', 1.0) == []  # Relative loss alone would accept the pair.


@pytest.mark.parametrize(
    'idx,key,value',
    [
        (0, 'status', 'review'),
        (0, 'integrity_ok', False),
        (0, 'engine_decode', {}),
        (2, 'split', 'val'),
        (2, 'labels', False),
        (2, 'scenes', 1),
        (3, 'min_frames', 3),
        (3, 'max_p95_ms', 9.99),
        (4, 'times_ms', [1]),
        (4, 'p95_ms', 0.1),
    ],
)
def test_release_rejects_incomplete_evidence(idx, key, value):
    args = example()
    args[idx][key] = value
    assert check_release(*args)['status'] == 'failed'


def test_occ_uses_only_observed_agreement_and_required_class():
    args = example('three')
    args[0]['pairs']['pth_vs_engine']['observed_agreement'] = 0.2
    assert check_release(*args)['status'] == 'failed'
    args = example('three')
    args[0]['metrics']['engine']['obstacle_iou'] = None
    assert check_release(*args)['status'] == 'failed'


def test_policy_must_be_explicit_and_task_specific():
    _, meta, _, p, _ = example()
    for patch in [
        dict(max_decoded={}),
        dict(min_gt={'mAP': 0.1}),
        dict(min_agreement=0),
        dict(min_scenes=0),
        dict(min_frames=True),
        dict(max_dropp=0.3),
        dict(min_gt=dict(mAP=0, NDS=0.1)),
        dict(max_p95_ms=float('inf')),
    ]:
        with pytest.raises(ValueError):
            validate_policy(meta, dict(p, **patch))
    with pytest.raises(ValueError):
        validate_policy(dict(task='occ', occ_mode='unknown'), p)


def test_floating_point_boundary():
    metric = {'mAP': 1.0000000000000004, 'NDS': 1.0000000000000002}
    scores = {'metrics': dict(pth=metric, engine=metric)}
    assert check_gt(scores, 'det', 0.95) == []
    metric['mAP'] = 1.0001
    assert check_gt(scores, 'det', 0.95)


def test_latency_memory_and_conversion_constraints():
    args = example('semantic')
    args[3]['max_device_delta_mib'] = 400
    assert check_release(*args)['status'] == 'failed'
    args[4]['device_delta_mib'] = 400
    assert check_release(*args)['status'] == 'passed'
    args[0]['metrics']['pth']['miou'] += .02
    assert check_release(*args)['status'] == 'failed'


def test_release_only_uses_known_candidate_paths(tmp_path):
    from tools.custom_bev.quantization.release import copy_candidate, select
    from tools.custom_bev.quantization.common import save, digest

    source = tmp_path / 'search'
    trial = source / 'trials' / 'one'
    model = trial / 'fp16' / 'occ'
    model.mkdir(parents=True)
    (model / 'model.engine').write_bytes(b'search winner')
    best = dict(id='one', mode='fp16', engine_sha256=digest(model / 'model.engine'))
    save(source / 'best.json', best)
    save(source / 'plan.json', dict(source=dict(config=dict(task='occ'))))
    assert select(source, None) == (trial, 'fp16', {'task': 'occ'})
    save(model / 'manifest.json', dict(task='occ', mode='fp16', sha256={'../other': 'bad'}))
    with pytest.raises(ValueError, match='manifest'):
        copy_candidate(trial, tmp_path / 'out', 'fp16', 'occ')
    (model / 'model.engine').write_bytes(b'different')
    with pytest.raises(ValueError, match='winner'):
        select(source, None)
