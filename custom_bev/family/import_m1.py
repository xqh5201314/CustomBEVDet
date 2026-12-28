"""Recover FlashOCC M1 initialization from the SDK's unfused-head ONNX.

The exported convolutions already include BatchNorm scaling. Put their bias in
the following BatchNorm and set its evaluation scale to one. This recovers the
inference function, not the original training statistics or optimizer state.
"""
from collections import Counter

import numpy as np
import torch
from torch import nn


def _batch_norm_name(name):
    parent, _, leaf = name.rpartition('.')
    if leaf.startswith('conv'):
        return parent + '.bn' + leaf[4:]
    # ResNet downsample and the BEV neck use Conv, BatchNorm in Sequential.
    return parent + '.' + str(int(leaf) + 1)


def _state(model, graph):
    import onnx

    modules = dict(model.named_modules())
    initializers = {t.name: t for t in graph.initializer}
    if len(initializers) != len(graph.initializer):
        raise ValueError('Duplicate ONNX initializer')
    state = {}

    def resolve(name, shape):
        source = initializers.get(name)
        if source is None or tuple(source.dims) != tuple(shape):
            raise ValueError(f'Missing or wrong shape for {name}, expected {tuple(shape)}')
        if source.data_location == onnx.TensorProto.EXTERNAL:
            raise ValueError(f'Expected embedded M1 weights for {name}')
        values = onnx.numpy_helper.to_array(source)
        if values.dtype.kind != 'f' or not np.isfinite(values).all():
            raise ValueError(f'Invalid M1 parameter {name}')
        return torch.from_numpy(values.copy())

    for node in graph.node:
        if node.op_type != 'Conv':
            continue
        if len(node.input) != 3:
            raise ValueError(f'Expected a folded convolution at {node.name}')
        _, weight, bias = node.input
        name = weight.rpartition('.')[0]
        conv = modules.get(name)
        if (not isinstance(conv, nn.Conv2d) or weight != name + '.weight'
                or bias != name + '.bias' or weight in state):
            raise ValueError(f'Unknown or duplicate M1 convolution at {node.name}')
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        if (attrs.get('strides', [1, 1]) != list(conv.stride)
                or attrs.get('pads', [0] * 4) != list(conv.padding) * 2
                or attrs.get('dilations', [1, 1]) != list(conv.dilation)
                or attrs.get('group', 1) != conv.groups):
            raise ValueError(f'Incompatible M1 convolution at {node.name}')
        state[weight] = resolve(weight, conv.weight.shape)
        beta = resolve(bias, (conv.out_channels,))
        if conv.bias is not None:
            state[bias] = beta
            continue

        key = _batch_norm_name(name)
        bn = modules.get(key)
        if not isinstance(bn, nn.BatchNorm2d) or bn.num_features != conv.out_channels:
            raise ValueError(f'No BatchNorm for folded convolution {name}')
        state[key + '.weight'] = torch.ones_like(bn.weight)
        state[key + '.bias'] = beta
        state[key + '.running_mean'] = torch.zeros_like(bn.running_mean)
        state[key + '.running_var'] = torch.full_like(bn.running_var, 1. - bn.eps)
        state[key + '.num_batches_tracked'] = torch.zeros_like(bn.num_batches_tracked)

    # The two MatMul initializers are unnamed numbers. Follow their Add consumers
    # to the named biases rather than depending on the exporter-generated numbers.
    for node in graph.node:
        if node.op_type != 'MatMul':
            continue
        adds = [n for n in graph.node if n.op_type == 'Add' and node.output[0] in n.input]
        if len(adds) != 1 or len(node.input) != 2:
            raise ValueError(f'Cannot resolve M1 linear layer at {node.name}')
        bias, = [key for key in adds[0].input if key != node.output[0]]
        name = bias.rpartition('.')[0]
        linear = modules.get(name)
        if not isinstance(linear, nn.Linear) or bias != name + '.bias' or bias in state:
            raise ValueError(f'Unknown or duplicate M1 linear layer at {node.name}')
        state[bias] = resolve(bias, linear.bias.shape)
        state[name + '.weight'] = resolve(node.input[1], linear.weight.shape[::-1]).T

    missing = set(model.state_dict()) - set(state)
    if missing:
        raise ValueError(f'Unresolved M1 parameters {sorted(missing)}')
    return state


def import_weights(model, path):
    """Load the SDK M1 graph into a matching FamilyModel without changing mode."""
    if model.profile.name != 'flashocc_m1':
        raise ValueError('Expected a FlashOCC M1 model')
    try:
        import onnx
    except ImportError as exc:
        raise ImportError('Loading FlashOCC M1 ONNX weights requires onnx') from exc
    graph = onnx.load(str(path), load_external_data=False).graph
    counts = Counter(n.op_type for n in graph.node)
    if (len(graph.node) != 217 or counts['Conv'] != 77 or counts['MatMul'] != 2
            or counts['bev_pool_v2'] != 1 or counts['BatchNormalization']
            or tuple(i.name for i in graph.input) != model.profile.inputs
            or tuple(o.name for o in graph.output) != model.profile.outputs
            or tuple(d.dim_value for d in graph.input[0].type.tensor_type.shape.dim)
            != (6, 3, *model.profile.size)):
        raise ValueError('Expected SDK FlashOCC M1 with 217 nodes and an unfused occupancy head')
    model.load_state_dict(_state(model, graph), strict=True)
