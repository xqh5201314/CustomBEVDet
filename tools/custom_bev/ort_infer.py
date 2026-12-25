"""Run the actual model.onnx through ONNX Runtime with no TensorRT provider."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort


def run(directory, source, graph=None):
    meta = json.loads((directory / 'model.json').read_text())
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(os.environ.get('BEV_ORT_THREADS', '4'))
    if opts.intra_op_num_threads < 1:
        raise ValueError('BEV_ORT_THREADS must be positive')
    print('ONNX Runtime intra-op threads', opts.intra_op_num_threads)
    sess = ort.InferenceSession(str(graph or directory / 'model.onnx'), sess_options=opts,
                                providers=['CPUExecutionProvider'])
    dest = directory / 'onnx'
    dest.mkdir(exist_ok=True)
    inputs = {x.name: x for x in sess.get_inputs()}
    count = int((directory / 'torch' / 'count.txt').read_text())
    if count <= 0:
        raise ValueError('No reference frames')
    for i in range(count):
        if source == 'cpp':
            folder = directory / 'cpp' / str(i)
            feed = {k: np.fromfile(folder / (k + '.i32'), dtype=np.int32)
                    for k in inputs if k != 'img'}
            feed['img'] = np.fromfile(folder / 'img.f32', dtype=np.float32).reshape(inputs['img'].shape)
            ts = int((folder / 'timestamp.txt').read_text())
        else:
            with np.load(directory / 'torch' / f'{i}.npz') as inp:
                feed = {k: inp[k] for k in inputs}
                ts = int(inp['timestamp'])
        names = meta['output_names']
        result = dict(zip(names, sess.run(names, feed)))
        if not all(np.isfinite(x).all() for x in result.values()):
            raise ValueError('ONNX Runtime returned nonfinite output')
        np.savez(dest / f'{i}.npz', timestamp=ts, **result)
        print(meta['task'], i, [x.shape for x in result.values()])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('build', type=Path)
    p.add_argument('--source', choices=['torch', 'cpp'], default='torch')
    p.add_argument('--tasks', choices=['det', 'occ'], nargs='+', default=['det', 'occ'])
    p.add_argument('--graph', type=Path, help='Explicit ONNX graph for one frozen candidate')
    args = p.parse_args()
    if args.graph and len(args.tasks) != 1:
        p.error('--graph requires exactly one task')
    print('ONNX Runtime', ort.__version__, 'CPU')
    for task in args.tasks:
        run(args.build / task, args.source, args.graph)
