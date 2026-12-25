"""CPU checks for calibration isolation, sensitivity policies and acceptance reports."""

import numpy as np
import pytest
import torch

from tools.custom_bev.quantization.cli import verify_files
from tools.custom_bev.quantization.common import (
    INDEX,
    calibration_rows,
    feed,
    input_manifest,
    policy,
    save,
    stats,
    cache_path,
)
from tools.custom_bev.quantization.probe import fake_int8
from tools.custom_bev.quantization.report import evaluate
from tools.custom_bev.validate import approximate_boxes


def test_training_only_and_overlap(tmp_path):
    path = tmp_path / 'frames.json'
    a = dict(timestamp=10, split='train', cams={'front': 'a.jpg'})
    b = dict(timestamp=11, split='val', cams={'front': 'b.jpg'})
    save(path, [b, a])
    assert calibration_rows(tmp_path, 8) == [a]
    for bad in (dict(b, timestamp=10), dict(b, cams={'front': './a.jpg'})):
        save(path, [a, bad])
        with pytest.raises(ValueError, match='overlap'):
            calibration_rows(tmp_path, 1)
    save(path, [b])
    with pytest.raises(ValueError, match='train split'):
        calibration_rows(tmp_path, 3)


def test_feed_rejects_bad_geometry_and_stale_cache(tmp_path):
    meta = dict(input_size=[32, 32], cameras=['A'], bins=2, dims=[4, 4, 2])
    d = tmp_path / '0'
    d.mkdir()
    (d / 'timestamp.txt').write_text('1')
    np.ones((1, 3, 32, 32), 'f4').tofile(str(d / 'img.f32'))
    for k, arr in zip(INDEX, [[1, 2, 3], [1, 2, 3], [0, 0, 6], [0, 2], [2, 1]]):
        np.array(arr, 'i4').tofile(str(d / (k + '.i32')))
    rows = input_manifest(tmp_path, [dict(timestamp=1)])
    assert rows[0]['points'] == 3 and rows[0]['cells'] == 2
    verify_files(d, rows[0]['sha256'])
    assert feed(tmp_path, 0, meta)['img'].shape == (1, 3, 32, 32)
    np.array([1, 2, 8], 'i4').tofile(str(d / 'ranks_depth.i32'))
    with pytest.raises(ValueError, match='range'):
        feed(tmp_path, 0, meta)
    with pytest.raises(ValueError, match='changed'):
        verify_files(d, rows[0]['sha256'])
    np.array([1, 1], 'i4').tofile(str(d / 'interval_lengths.i32'))
    with pytest.raises(ValueError, match='Bad calibration'):
        feed(tmp_path, 0, meta)
    with pytest.raises(ValueError, match='order'):
        input_manifest(tmp_path, [dict(timestamp=2)])


def test_cache_changes_with_scale_inputs_policy_and_algorithm(tmp_path):
    files = [
        'fp32/occ/model.onnx',
        'calib/manifest.json',
        'policy.json',
        'libcustom_pool.so',
        'build_engine',
    ]
    for name in files:
        file = tmp_path / name
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_bytes(b'abc')
    current = cache_path(tmp_path, 'occ', 'int8_minmax')
    assert current != cache_path(tmp_path, 'occ', 'int8_entropy')
    for name in files:
        (tmp_path / name).write_bytes(b'xyz')
        new = cache_path(tmp_path, 'occ', 'int8_minmax')
        assert current != new
        current = new


def test_sensitive_layers_are_selected_by_name_after_structural_protection():
    names = [
        'img_backbone.layer3.0.conv1',
        'img_backbone.layer2.0.conv2',
        'bev_encoder.stages.1.0.conv1',
        'bev_encoder.stages.1.0.downsample',
        'view.depth_net',
        'voxel_head',
        'pts_bbox_head.task_heads.0.reg',
    ]
    layers = [dict(name=name, relative_l2=i) for i, name in enumerate(names)]
    rules = policy(layers, 1, protect=r'layer2\.')
    assert rules['quantize'] == names[:1]
    assert rules['protect'][names[1]] == 'manual'
    assert rules['protect'][names[2]] == 'sensitivity'
    assert all(rules['protect'][k] == 'default' for k in names[3:])
    assert set(policy(layers, 0, scope='image')['quantize']) == set(names[:2])
    with pytest.raises(ValueError, match='matches'):
        policy(layers, 1, 'wrong_name')
    with pytest.raises(ValueError, match='no INT8'):
        policy(layers, 3)


def test_symmetric_fake_quant_channel_scale_saturation_and_zero():
    tensor = torch.tensor([[0.0, 128.0, -130.0], [0.0, 1.0, -2.0], [0.0, 0.0, 0.0]])
    scales = torch.tensor([[127.0], [1.0], [0.0]])
    got = fake_int8(tensor, scales)
    assert torch.allclose(got, torch.tensor([[0.0, 127.0, -127.0], [0.0, 1.0, -1.0], [0.0, 0.0, 0.0]]))
    assert torch.isfinite(got).all()


def test_latency_samples():
    r = stats([2, 1, 4, 3])
    assert (r['p50_ms'], r['p95_ms'], r['fps']) == (2.5, 4.0, 400.0)
    for invalid in [[], [0], [np.nan], [np.inf]]:
        with pytest.raises(ValueError):
            stats(invalid)


def test_box_agreement_handles_changed_counts_classes_and_distance():
    a, b = np.zeros((2, 11)), np.zeros((3, 11))
    a[:, 2] = [1, 3]
    b[:, 2] = [1.499, 3.5, 3]
    b[2, 0] = 1
    result = {}
    mask = {'yaw': True, 'velocity': True}
    diff = approximate_boxes(a, b, result, mask)
    assert result == {'matched': 1, 'reference': 2, 'candidate': 3}
    assert diff['center_m'] == pytest.approx(0.499)
    assert not approximate_boxes(a[:0], b, result, mask)
    assert result['matched'] == 1 and result['candidate'] == 6


def test_ungated_mixed_precision_never_claims_accuracy_pass():
    def report():
        return dict(
            errors=[],
            passed=True,
            pairs={'pth_vs_engine': dict(agreement=0.999, observed_agreement=0.96)},
            metrics={'pth': dict(miou=0.3), 'engine': dict(miou=0.29)},
        )

    assert evaluate(report(), 'occ', 'int8_qdq', None, None)['status'] == 'review'
    assert evaluate(report(), 'occ', 'fp16', 0.01, 0.96)['status'] == 'passed'
    fail = evaluate(report(), 'occ', 'int8_minmax', 0.009, 0.98)
    assert len(fail['errors']) == 2 and fail['status'] == 'failed'
    failed = report()
    failed.update(passed=False, errors=['bad index tensor'])
    assert evaluate(failed, 'occ', 'fp16', None, None)['status'] == 'failed'


def test_deployment_bundle_files_and_hashes(tmp_path):
    import hashlib
    import json
    import zipfile
    from tools.custom_bev.quantization.package import package

    d = tmp_path / 'fp16' / 'occ'
    d.mkdir(parents=True)
    (d / 'model.engine').write_bytes(b'engine')
    (d / 'frustum.f32').write_bytes(b'frustum')
    (tmp_path / 'libcustom_pool.so').write_bytes(b'plugin')
    (tmp_path / 'private.pth').write_bytes(b'private')
    save(d / 'model.json', dict(cameras=['front'], input_size=[32, 64], layout='BCZYX'))
    score = dict(status='review')
    save(d / 'alignment.json', score)
    save(tmp_path / 'status.json', score)
    save(
        tmp_path / 'comparison.json',
        dict(
            task='occ',
            status='review',
            results={'fp16': score},
            inputs=dict(checkpoint_sha256='fake'),
            performance={'pth': dict(device='mock')},
        ),
    )
    save(
        d / 'manifest.json',
        dict(
            mode='fp16',
            task='occ',
            epoch=1,
            inputs={},
            outputs={},
            weights={},
            preprocess='RGB',
            sha256={'fp16/occ/model.engine': hashlib.sha256(b'engine').hexdigest()},
        ),
    )
    with zipfile.ZipFile(package(tmp_path, 'fp16')) as z:
        assert set(z.namelist()) == {
            'model.engine',
            'model.json',
            'libcustom_pool.so',
            'frustum.f32',
            'deployment.json',
            'LICENSE-BEVPoolV2',
        }
        info = json.loads(z.read('deployment.json'))
        assert info['acceptance'] == 'review' and info['input_shape'] == [1, 3, 32, 64]
        assert all(hashlib.sha256(z.read(k)).hexdigest() == h for k, h in info['sha256'].items())
    (d / 'model.engine').write_bytes(b'stale engine')
    with pytest.raises(ValueError, match='changed'):
        package(tmp_path, 'fp16')
