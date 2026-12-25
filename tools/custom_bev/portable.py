"""Add an ONNX function for runtimes without the native bev_pool_v2 plugin."""
import sys
import json
from pathlib import Path

import onnx
from onnx import TensorProto, helper, shape_inference, version_converter


def pool_function(channels, height, width):
    # Each point contributes one row. ScatterND with reduction=add accumulates
    # duplicate BEV indices. Only the TRT kernel needs the interval shortcuts.
    node = helper.make_node

    def shape(name, values):
        tensor = helper.make_tensor(name, TensorProto.INT64, [len(values)], values)
        return node('Constant', [], [name], value=tensor)

    ops = [
        shape('flat', [-1]), shape('matrix', [-1, channels]), shape('column', [-1, 1]),
        shape('grid', [height * width, channels]), shape('bhwc', [1, height, width, channels]),
        node('Reshape', ['depth', 'flat'], ['depths']),
        node('Reshape', ['context', 'matrix'], ['vectors']),
        node('Gather', ['depths', 'rd'], ['d']),
        node('Gather', ['vectors', 'rf'], ['f']),
        node('Reshape', ['d', 'column'], ['weights']),
        node('Mul', ['weights', 'f'], ['contribution']),
        node('ConstantOfShape', ['grid'], ['zeros']),
        node('Cast', ['rb'], ['ids'], to=TensorProto.INT64),
        node('Reshape', ['ids', 'column'], ['indices']),
        node('ScatterND', ['zeros', 'indices', 'contribution'], ['sum'], reduction='add'),
        node('Reshape', ['sum', 'bhwc'], ['result']),
    ]
    return helper.make_function('custom', 'bev_pool_v2',
                                ['depth', 'context', 'rd', 'rf', 'rb', 'starts', 'lengths'],
                                ['result'], ops, [helper.make_opsetid('', 16)],
                                attributes=['output_height', 'output_width', 'output_z'])


def restore_names(model):
    markers = {n.output[0]: n for n in model.graph.node if n.op_type == 'ConvName' and n.domain == 'custom'}
    if not markers:
        return
    names = set()
    for n in model.graph.node:
        if n.op_type == 'Conv':
            tag = markers[n.input[0]]
            name = next(a.s.decode() for a in tag.attribute if a.name == 'module')
            if not name or name in names:
                raise ValueError('Unmapped or reused convolution: ' + name)
            n.name = name
            names.add(name)
        for i, value in enumerate(n.input):
            while value in markers:
                value = markers[value].input[0]
            n.input[i] = value
    for n in markers.values():
        model.graph.node.remove(n)
    for value in list(model.graph.value_info):
        if value.name in markers:
            model.graph.value_info.remove(value)


def convert(src, dst):
    model = onnx.load(str(src))
    restore_names(model)
    model = version_converter.convert_version(model, 16)
    model.ir_version = 8
    pool, = [n for n in model.graph.node if n.domain == 'custom' and n.op_type == 'bev_pool_v2']
    attr = {a.name: a.i for a in pool.attribute}
    info = shape_inference.infer_shapes(model).graph.value_info
    context = next(t for t in info if t.name == pool.input[1])
    channels = context.type.tensor_type.shape.dim[3].dim_value
    if channels <= 0 or attr['output_z'] != 1:
        raise ValueError('Expected single-slab pooling and static context channels')
    model.functions.append(pool_function(channels, attr['output_height'], attr['output_width']))
    onnx.checker.check_model(model)
    onnx.save(model, str(dst))
    if any(n.name.startswith('img_backbone.') for n in model.graph.node):
        Path(dst).with_name('convs.json').write_text(json.dumps(
            [n.name for n in model.graph.node if n.op_type == 'Conv'], indent=2))
    print('ONNX model with portable pooling ->', dst)


if __name__ == '__main__':
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
