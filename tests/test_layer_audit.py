"""CPU regression tests for auditing shared activations and release accuracy."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from tools.custom_bev.quantization.layer_audit import activations, conv_types
from tools.custom_bev.quantization.layer_metrics import measure, summarize, verdict
from tools.custom_bev.quantization.layer_onnx import plan
from tools.custom_bev.quantization.layer_report import scores


def test_activation_error_and_zero_cases():
    x = np.array([0, 3, 4], 'f4')
    y = np.array([0, 0, 4], 'f4')
    value = measure(x, y)
    assert value['mae'] == 1 and value['max_abs'] == 3
    assert value['relative_l2'] == pytest.approx(0.6)
    assert value['cosine'] == pytest.approx(0.8)
    assert value['sqnr_db'] == pytest.approx(10 * np.log10(25 / 9))
    assert measure(x, -x)['cosine'] == pytest.approx(-1.0)
    assert measure(x, x)['sqnr_db'] is None
    assert measure(x * 0, x * 0)['cosine'] == 1
    assert measure(x * 0, x)['cosine'] == 0
    assert measure(x, x + 1e-6)['relative_l2'] > 0
    for bad in (x[:-1], x.astype('f8'), x + np.nan, x + np.inf):
        with pytest.raises(ValueError):
            measure(x, bad)


def test_worst_frame_and_precision_gates():
    args = SimpleNamespace(fp32_rel_l2=1e-4, max_rel_l2=None, min_cosine=None)
    x = np.array([0.01, 1.0], 'f4')
    small, large = measure(x, x + 1e-6), measure(x, x[::-1])
    assert verdict(small, True, args) == 'passed'
    assert verdict(large, True, args) == 'failed'
    assert verdict(large, False, args) == 'review'
    args.min_cosine = 0.9
    assert verdict(large, False, args) == 'failed'
    args.min_cosine, args.max_rel_l2 = None, 0.2
    assert verdict(large, False, args) == 'failed'
    assert verdict(small, False, args) == 'passed'
    base = dict(
        name='C',
        op='Conv',
        tensor='x',
        order=1,
        kind='layer',
        pair='pth vs fp32',
        shape=[2],
        timestamp=100,
    )
    rows = [
        dict(base, frame=0, status='passed', **small),
        dict(base, frame=1, status='failed', **large),
    ]
    result = summarize(rows)[0]
    assert result['worst_frame'] == 1 and result['status'] == 'failed'
    assert result['mae'] == pytest.approx((small['mae'] + large['mae']) / 2)
    rows[1]['shape'] = [1, 2]
    with pytest.raises(ValueError, match='shape'):
        summarize(rows)


def test_activation_plan_excludes_shape_and_weight_constants():
    def node(name, op, *inputs):
        return SimpleNamespace(name=name, output=[name], op_type=op, input=inputs)

    nodes = [
        node('shape', 'Shape', 'img'),
        node('dims', 'Gather', 'shape', 'axis'),
        node('q', 'QuantizeLinear', 'img'),
        node('dq', 'DequantizeLinear', 'q'),
        node('w', 'DequantizeLinear', 'initializer'),
        node('conv', 'Conv', 'dq', 'w'),
        node('out', 'Reshape', 'conv', 'dims'),
    ]
    model = SimpleNamespace(graph=SimpleNamespace(node=nodes, output=[SimpleNamespace(name='out')]))
    mapping = plan(model)
    assert [r['tensor'] for r in mapping] == ['dq', 'conv', 'out']
    assert mapping[0]['source'] == 'img'
    nodes.append(node('extra', 'UnsupportedOp', 'out'))
    with pytest.raises(ValueError, match='Unmapped'):
        plan(model)
    nodes[-1] = node('out', 'Relu', 'conv')
    with pytest.raises(ValueError, match='Ambiguous'):
        plan(model)


def test_missing_tensor_and_wrong_size_are_fatal(tmp_path):
    plan_rows = [dict(tensor='1')]
    file = tmp_path / 'shapes.json'
    file.write_text('{}')
    with pytest.raises(ValueError, match='Missing'):
        activations(tmp_path, plan_rows)
    file.write_text(json.dumps({'1': [2, 2]}))
    np.ones(3, 'f4').tofile(str(tmp_path / '1.f32'))
    with pytest.raises(ValueError):
        activations(tmp_path, plan_rows)


def test_inspector_horizontal_fusion_exact_match():
    layer = dict(
        Name='42 + head.a + relu || head.b + relu2',
        LayerType='CaskConvolution',
        Weights={'Type': 'Half'},
    )
    result = conv_types({'Layers': [layer]}, {'head.a', 'head.b', 'head'})
    assert set(result) == {'head.a', 'head.b'} and result['head.a']['weight'] == 'Half'
    with pytest.raises(ValueError, match='Ambiguous'):
        conv_types({'Layers': [layer, layer]}, {'head.b'})


def test_qdq_gt_loss_is_checked_separately_from_engine():
    args = SimpleNamespace(
        task='occ', modes=['fp32', 'int8_qdq'], max_drop=0.01, min_agreement=0.95
    )
    gt = dict(miou=0.5, occupied_iou=0.8)
    pairs = {
        key: dict(agreement=0.99, observed_agreement=0.985, max_abs={'probability': 0.1})
        for key in ('pth_vs_engine', 'pth_vs_onnx')
    }
    ref = dict(status='passed', frames=1, metrics=dict(pth=gt, onnx=gt, engine=gt), pairs=pairs)
    qdq = dict(ref, metrics=dict(pth=gt, onnx=dict(gt, miou=0.45), engine=gt))
    rows = {row['model']: row for row in scores(args, dict(fp32=ref, int8_qdq=qdq))}
    assert rows['onnx_qdq']['status'] == 'failed'
    assert rows['int8_qdq']['status'] == 'passed'
    assert rows['onnx_qdq']['agreement'] == 0.985
    assert rows['onnx_qdq']['delta_miou'] == pytest.approx(-0.05)
