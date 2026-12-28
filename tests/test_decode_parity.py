"""The detector, ORT and C++ must resolve the same ties before pruning boxes."""
import json
import shlex
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import mmcv
import numpy as np
import pytest
import torch
from mmdet3d.core.bbox import LiDARInstance3DBoxes
from mmdet3d.models import build_detector

from custom_bev.dataset import public_boxes
from custom_bev.model import detector_config
from tools.custom_bev import validate


@pytest.fixture(scope='module')
def detector():
    cfg = mmcv.Config.fromfile('configs/bevdet_r50.py')
    cfg.pc_range = [-12., -8., -4., 12., 8., 4.]
    cfg.bev_step = 1.
    cfg.classes = ['car', 'barrier']
    cfg.score_threshold = .5
    params = detector_config(cfg)
    params.pts_bbox_head.bbox_coder.max_num = 4
    return build_detector(params).eval()


@pytest.fixture
def raw():
    arrays = {name: np.zeros((1, n, 16, 24), 'f4')
              for name, n in dict(reg=2, height=1, dim=3, rot=2, vel=2, heatmap=2).items()}
    # Background is exactly at threshold. Five tied candidates compete for
    # three slots. The higher class wins first, then the larger row-major cell.
    arrays['heatmap'][0, 0, 11, 15] = 2
    arrays['heatmap'][0, 0, 14, 18] = 1
    arrays['heatmap'][0, 0, 6, 11] = 1
    arrays['heatmap'][0, 1, 6, [7, 10, 11]] = 1
    arrays['height'][0, 0, 6, 11] = -1.25
    arrays['dim'][0, :, 6, 11] = np.log([2., 4., 1.5])
    arrays['rot'][0, :, 6, 11] = [-1., 0.]
    arrays['vel'][0, :, 6, 11] = [-3., 4.]
    return arrays


def test_global_topk_and_circle_nms_preserve_ties_and_geometry(detector, raw, monkeypatch):
    head = detector.pts_bbox_head
    decoded = validate.decode_onnx(head, raw)
    # Cells x=11 and x=10 are exactly one metre apart. Only x=11 survives.
    np.testing.assert_array_equal(decoded[:, [0, 2, 3]], [[0, 3, 3], [1, -1, -2], [1, -5, -2]])
    np.testing.assert_allclose(decoded[:, 1], 1 / (1 + np.exp([-2., -1., -1.])), atol=1e-7)
    np.testing.assert_allclose(decoded[1, 4:], [-1.25, 4., 2., 1.5, 0., -3., 4.], atol=1e-6)
    # Exercise CenterPoint's real test path on a batch, including an empty frame.
    batch = {k: torch.from_numpy(np.concatenate([v, np.zeros_like(v)])) for k, v in raw.items()}
    monkeypatch.setattr(head, 'forward', lambda x: [[batch]])
    a, b = detector.simple_test_pts(None, [dict(box_type_3d=LiDARInstance3DBoxes)] * 2)
    actual = np.column_stack([a['labels_3d'], a['scores_3d'], public_boxes(a['boxes_3d'])])
    np.testing.assert_array_equal(actual, decoded)
    assert len(b['scores_3d']) == 0


def test_nms_tied_classes_range_and_score_cutoff(detector, raw):
    heat = raw['heatmap']
    heat.fill(0)
    heat[0, :, 3, 5] = 1.
    heat[0, 0, 2, 12] = 1.
    heat[0, 1, 2, 4] = 2.
    raw['height'][0, 0, 2, 4] = 4.01
    decoded = validate.decode_onnx(detector.pts_bbox_head, raw)
    np.testing.assert_array_equal(decoded[:, [0, 2, 3]], [[1, -7, -5], [0, 0, -6]])
    heat.fill(0)
    assert validate.decode_onnx(detector.pts_bbox_head, raw).shape == (0, 11)


def test_cpp_decoder_on_cpu(tmp_path, detector, raw):
    """Run decode.hpp directly, without TensorRT or a GPU, on the same heads."""
    if not shutil.which('g++') or not shutil.which('pkg-config'):
        pytest.skip('C++ compiler and pkg-config required')
    for cv in ('opencv4', 'opencv'):
        flags = subprocess.run(['pkg-config', '--cflags', cv, 'eigen3', 'yaml-cpp'],
                               capture_output=True, text=True)
        if not flags.returncode:
            break
    else:
        pytest.skip('OpenCV, Eigen and yaml-cpp development headers required')
    source = tmp_path / 'decode.cpp'
    source.write_text("""
#include "decode.hpp"
int main(int argc, char** argv) {
    const auto data = YAML::LoadFile(argv[1]);
    custom_bev::savePredictions(data["heads"].as<custom_bev::Outputs>(), data["meta"], argv[2]);
}
""")
    exe = tmp_path / 'decode'
    subprocess.run(['g++', '-std=c++17', '-ffp-contract=off', '-I', Path(validate.__file__).parent,
                    *shlex.split(flags.stdout), source, '-lyaml-cpp', '-o', exe], check=True)
    meta = dict(task='det', classes=['car', 'barrier'], dims=[24, 16, 8], step=1., topk=4,
                pc_range=[-12, -8, -4, 12, 8, 4], threshold=.5, nms_distance_squared=1.,
                max_boxes=100, supervised=dict(yaw=True, velocity=True))

    def run():
        sample = tmp_path / 'sample.json'
        heads = {name: v.ravel().tolist() for name, v in raw.items()}
        sample.write_text(json.dumps(dict(heads=heads, meta=meta)))
        subprocess.run([exe, sample, tmp_path], check=True)
        actual = validate.read_boxes(tmp_path / 'boxes.csv')
        expected = validate.decode_onnx(detector.pts_bbox_head, raw)
        np.testing.assert_array_equal(actual[:, :2].astype('f4'), expected[:, :2].astype('f4'))
        np.testing.assert_allclose(actual[:, 2:], expected[:, 2:], atol=1e-6)
        return actual

    assert len(run()) == 3
    # The correctly rounded FP32 sigmoid of 1e-7 is exactly .5.
    raw['heatmap'].fill(1e-7)
    assert len(run()) == 0


@pytest.mark.parametrize('mixed', [False, True])
def test_same_engine_tensor_requires_ordered_boxes(tmp_path, monkeypatch, detector, raw, mixed):
    head = detector.pts_bbox_head
    monkeypatch.setattr(validate, 'decoder', lambda path: head)
    path = tmp_path / 'det'
    cpp = path / 'cpp/0'
    cpp.mkdir(parents=True)
    (path / 'torch').mkdir()
    (path / 'onnx').mkdir()
    (path / 'model.json').write_text(json.dumps(dict(
        output_names=list(raw), epoch=1, supervised=dict(yaw=True, velocity=True))))
    (path / 'torch/count.txt').write_text('1')
    (cpp / 'timestamp.txt').write_text('7')
    inputs = {k: np.zeros(1, 'i4') for k in validate.INDEX}
    inputs['img'] = np.zeros(1, 'f4')
    for name, array in {**raw, **inputs}.items():
        array.tofile(str(cpp / (name + ('.i32' if name in validate.INDEX else '.f32'))))
    boxes = validate.decode_onnx(head, raw)
    np.savez(str(path / 'torch/0.npz'), timestamp=7, boxes=boxes, **inputs, **raw)
    np.savez(str(path / 'onnx/0.npz'), timestamp=7, **raw)
    args = SimpleNamespace(build=tmp_path, study=tmp_path, weights='best.pth', labels=False)

    def check(rows):
        np.savetxt(str(cpp / 'boxes.csv'), rows, delimiter=',', fmt='%.9g', comments='',
                   header='label,score,x,y,z,length,width,height,yaw,vx,vy')
        return validate.validate(args, 'det', mixed=mixed)

    # Hungarian matching across backends would incorrectly accept a permutation.
    bad = check(boxes[::-1])
    assert not bad['passed'] and not bad['engine_decode']['passed']
    good = check(boxes)
    assert good['passed'] and good['engine_decode']['passed']
    assert good['engine_decode']['boxes'] == len(boxes)
    assert good['engine_decode']['frames'] == 1
    if mixed:
        # An allowed precision change to the raw engine values must appear in
        # the CSV too. Replaying either reference backend here would miss it.
        raw['reg'][:, 0] += .02
        raw['reg'].tofile(str(cpp / 'reg.f32'))
        assert not check(boxes)['passed']
        updated = validate.decode_onnx(head, raw)
        assert check(updated)['passed']
        assert not check(updated[:-1])['passed']


@pytest.mark.parametrize('binary', [True, False])
def test_voxel_mismatch_preserves_unobserved_ties_and_limits(binary):
    from custom_bev.occ_metrics import decode_occupancy
    from tools.custom_bev.validate import BACKENDS, voxel_examples
    raw, predictions = {}, {}
    for backend in BACKENDS:
        value = .49999997 if backend == 'engine' else .5
        prob = np.full((1, 1, 3), value, dtype=np.float32)
        if not binary:
            prob = np.stack([prob, 1 - prob, np.zeros_like(prob)])
        raw[backend] = {'probability': prob[None]}
        predictions[backend] = decode_occupancy(prob)
    target = np.array([[[255, 1, 0]]])
    rows = voxel_examples(raw, predictions, target, 6, 99, .5, 2)
    assert len(rows) == 2 and rows[0]['gt'] == 255 and rows[1]['gt'] == 1
    assert rows[0]['zyx'] == [0, 0, 0] and rows[1]['zyx'] == [0, 0, 1]
    assert rows[0]['pth']['label'] != rows[0]['engine']['label']
    assert rows[0]['pth']['margin'] == 0 and rows[0]['engine']['margin'] < 1e-6
    assert voxel_examples(raw, predictions, None, 6, 99, .5, 1)[0]['gt'] is None
    assert voxel_examples(raw, predictions, None, 6, 99, .5, 0) == []
    json.dumps(rows, allow_nan=False)
