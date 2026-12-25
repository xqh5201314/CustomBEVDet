"""Capture the real export graph before in-place ReLU or residual updates."""

from collections import defaultdict, deque
from unittest.mock import patch

import torch
from torch.nn import functional as F

from .probe import tensors


def folded_module(modules, row):
    # Conv + inference BatchNorm appears as a single ONNX Conv. Use its
    # post-BN result, before any in-place mutation by the next operation.
    name = row['name']
    conv = modules[name]
    if not isinstance(conv, torch.nn.Conv2d):
        raise ValueError('Expected Conv2d ' + name)
    if not row['folded']:
        return conv
    parent, _, child = name.rpartition('.')
    norm = '1' if child == '0' else child.replace('conv', 'bn')
    layer = modules[parent + '.' + norm]
    if not isinstance(layer, torch.nn.BatchNorm2d):
        raise ValueError('Unexpected folded norm ' + name)
    return layer


@torch.no_grad()
def capture(graph, rows, inputs):
    modules = dict(graph.model.named_modules())
    outputs = {row['tensor']: row for row in rows}
    pending, values, handles = defaultdict(deque), {}, []

    def record(row, value):
        key = row['tensor']
        if key in values or value.dtype != torch.float32:
            raise ValueError('Invalid or duplicate PyTorch activation ' + key)
        values[key] = value.detach().to('cpu', copy=True).contiguous().numpy()

    def observe(op, value):
        if not pending[op]:
            raise ValueError('Unmatched Torch operation ' + op)
        record(pending[op].popleft(), value)

    def before_relu(module, args):
        # ResNet reuses one ReLU module in a block. The input to its final
        # call is the residual sum, which the in-place activation destroys.
        parent = outputs[pending['Relu'][0]['inputs'][0]]
        if parent['op'] == 'Add':
            record(parent, args[0])

    def after_relu(module, args, output):
        observe('Relu', output)

    interpolate = F.interpolate

    def resize(*args, **kwargs):
        value = interpolate(*args, **kwargs)
        observe('Resize', value)
        return value

    try:
        for row in rows:
            if row['op'] == 'Conv':
                module = folded_module(modules, row)
                handles.append(module.register_forward_hook(lambda m, args, x, r=row: record(r, x)))
            elif row['op'] == 'Add':
                if outputs[row['inputs'][1]]['op'] == 'Resize':
                    handles.append(
                        modules['img_neck.fpn_convs.0'].register_forward_pre_hook(
                            lambda m, args, r=row: record(r, args[0])
                        )
                    )
            else:
                pending[row['op']].append(row)
        for module in modules.values():
            if isinstance(module, torch.nn.ReLU):
                handles.append(module.register_forward_pre_hook(before_relu))
                handles.append(module.register_forward_hook(after_relu))
            elif isinstance(module, torch.nn.MaxPool2d):
                handles.append(
                    module.register_forward_hook(lambda m, args, x: observe('MaxPool', x))
                )
        handles.append(
            modules['bev_encoder.fusion'].register_forward_pre_hook(
                lambda m, args: observe('Concat', args[0])
            )
        )
        graph.observe = observe
        with patch.object(F, 'interpolate', resize):
            graph(*tensors(inputs))
    finally:
        for handle in handles:
            handle.remove()
        graph.__dict__.pop('observe', None)
    if set(values) != set(outputs):
        raise ValueError('Missing Torch tensors ' + str(set(outputs) - set(values)))
    return values
