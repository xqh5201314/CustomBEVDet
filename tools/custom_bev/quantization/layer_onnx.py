"""Build a strict float data-path map and expose ORT outputs in memory only."""

import argparse
import re
from pathlib import Path

from tools.custom_bev.quantization.common import load, save

OPS = {
    'Conv',
    'Relu',
    'MaxPool',
    'Add',
    'Resize',
    'Concat',
    'Slice',
    'Softmax',
    'Transpose',
    'bev_pool_v2',
    'Reshape',
    'Sigmoid',
}


def plan(model):
    # Follow only the image data path. Shape, constants, weights and integer
    # geometry are not activations. Each activation Q/DQ has its own entry.
    known = {'img'}
    quantized, rows = {}, []
    for n in model.graph.node:
        if n.op_type in ('Constant', 'Shape'):
            continue
        if n.op_type == 'QuantizeLinear' and n.input[0] in known:
            quantized[n.output[0]] = n.input[0]
            continue
        dq = n.op_type == 'DequantizeLinear' and n.input[0] in quantized
        if not dq and not any(key in known for key in n.input):
            continue
        if (not dq and n.op_type not in OPS) or len(n.output) != 1:
            raise ValueError('Unmapped activation operator ' + n.name)
        name = n.output[0]
        if name in known or not re.fullmatch(r'[A-Za-z0-9_.-]+', name):
            raise ValueError('Ambiguous or unsupported tensor name ' + name)
        known.add(name)
        row = dict(name=n.name, op=n.op_type, tensor=name, inputs=list(n.input))
        if dq:
            row['source'] = quantized[n.input[0]]
        if n.op_type == 'Conv':
            row['folded'] = not n.input[1].startswith('model.')
        rows.append(row)
    if not rows or not all(t.name in known for t in model.graph.output):
        raise ValueError('Incomplete activation graph')
    return rows


def prepare(root, task, dest, modes):
    import onnx

    baseline = None
    for mode in modes:
        source = root / mode / task
        rows = plan(onnx.load(str(source / 'model.onnx')))
        common = {r['tensor']: (r['name'], r['op']) for r in rows if 'source' not in r}
        if mode == 'fp32':
            baseline = common
            convs = [r['name'] for r in rows if r['op'] == 'Conv']
            if len(set(convs)) != len(convs) or set(convs) != set(load(source / 'convs.json')):
                raise ValueError('Named Conv coverage mismatch')
        elif common != baseline:
            raise ValueError('ModelOpt changed shared activation identities')
        save(dest / (mode + '.json'), rows)


def capture(root, task, dest, modes, frame):
    import numpy as np
    import onnx
    import onnxruntime as ort

    with np.load(root / 'fp32' / task / 'torch' / (str(frame) + '.npz')) as z:
        feed = {
            k: z[k]
            for k in (
                'img',
                'ranks_depth',
                'ranks_feat',
                'ranks_bev',
                'interval_starts',
                'interval_lengths',
            )
        }
    for mode in modes:
        rows = load(dest / (mode + '.json'))
        model = onnx.load(str(root / mode / task / 'model.onnx'))
        existing = {info.name for info in model.graph.output}
        for row in rows:
            if row['tensor'] not in existing:
                model.graph.output.append(
                    onnx.helper.make_tensor_value_info(row['tensor'], onnx.TensorProto.FLOAT, None)
                )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        session = ort.InferenceSession(
            model.SerializeToString(), sess_options=opts, providers=['CPUExecutionProvider']
        )
        names = [r['tensor'] for r in rows]
        d = dest / ('onnx' if mode == 'fp32' else 'onnx_qdq')
        d.mkdir()
        shapes = {}
        for key, x in zip(names, session.run(names, feed)):
            if x.dtype != np.float32:
                raise ValueError('Unexpected activation type ' + key)
            shapes[key] = x.shape
            x.tofile(d / (key + '.f32'))
        save(d / 'shapes.json', shapes)
        del session


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('task')
    p.add_argument('dest', type=Path)
    p.add_argument('modes', nargs='+')
    p.add_argument('--frame', type=int)
    a = p.parse_args()
    if a.frame is None:
        prepare(a.root, a.task, a.dest, a.modes)
    else:
        capture(a.root, a.task, a.dest, a.modes, a.frame)
