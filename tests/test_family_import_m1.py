"""Folded M1 import can be tested on CPU without the large SDK weights."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from custom_bev.family.import_m1 import _state, import_weights
from custom_bev.family.profiles import get


def test_only_m1_accepts_onnx():
    try:
        import_weights(SimpleNamespace(profile=get('m0')), 'unused.onnx')
    except ValueError as exc:
        assert 'M1' in str(exc)
    else:
        raise AssertionError('M0 unexpectedly accepted M1 weights')


@unittest.skipUnless(importlib.util.find_spec('onnx'), 'requires the ONNX export environment')
class TestM1(unittest.TestCase):
    def setUp(self):
        import onnx
        from onnx.helper import make_node

        self.model = nn.Module()
        self.model.profile = get('m1')
        self.model.backbone = nn.Module()
        self.model.backbone.conv1 = nn.Conv2d(1, 2, 1, bias=False)
        self.model.backbone.bn1 = nn.BatchNorm2d(2)
        self.model.neck = nn.Sequential(nn.Conv2d(2, 2, 1, bias=False), nn.BatchNorm2d(2))
        self.model.head = nn.Conv2d(2, 2, 1)
        self.model.linear = nn.Linear(2, 3)
        self.model.eval()

        graph = onnx.GraphProto()
        for name, shape in [('backbone.conv1', (2, 1)), ('neck.0', (2, 2)), ('head', (2, 2))]:
            weight, bias = name + '.weight', name + '.bias'
            graph.initializer.extend([
                onnx.numpy_helper.from_array(np.full((*shape, 1, 1), 2., 'f4'), weight),
                onnx.numpy_helper.from_array(np.array([3., -1.], 'f4'), bias),
            ])
            graph.node.append(make_node('Conv', ['x', weight, bias], [name]))
        graph.initializer.extend([
            onnx.numpy_helper.from_array(np.arange(6, dtype='f4').reshape(2, 3), 'anonymous'),
            onnx.numpy_helper.from_array(np.array([.5, .6, .7], 'f4'), 'linear.bias'),
        ])
        graph.node.extend([
            make_node('MatMul', ['x', 'anonymous'], ['prod']),
            make_node('Add', ['linear.bias', 'prod'], ['logits']),
        ])
        self.graph = graph

    def test_folded_bn_and_transposed_linear(self):
        m = self.model
        m.load_state_dict(_state(m, self.graph), strict=True)
        x = torch.tensor([[[[2.]]]])
        y = m.backbone.bn1(m.backbone.conv1(x))
        np.testing.assert_allclose(y.detach().numpy().ravel(), [7., 3.])
        for conv in (m.neck, m.head):
            np.testing.assert_allclose(conv(y).detach().numpy().ravel(), [23., 19.])
        pred = m.linear(y.flatten(1))
        np.testing.assert_allclose(pred.detach().numpy(), [[9.5, 19.6, 29.7]], rtol=1.e-6)

    def test_incomplete_or_wrong_shape(self):
        bad = self.graph.initializer[-2]
        bad.dims[1] = 4
        with self.assertRaisesRegex(ValueError, 'shape'):
            _state(self.model, self.graph)
        bad.dims[1] = 3
        del self.graph.node[0]
        with self.assertRaisesRegex(ValueError, 'Unresolved'):
            _state(self.model, self.graph)

    def test_reject_different_graph_before_modifying_model(self):
        import onnx
        before = self.model.head.weight.detach().clone()
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / 'wrong.onnx'
            onnx.save(onnx.helper.make_model(self.graph), str(path))
            with self.assertRaisesRegex(ValueError, '217 nodes'):
                import_weights(self.model, path)
        self.assertTrue(torch.equal(self.model.head.weight, before))
