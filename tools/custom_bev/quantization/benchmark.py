"""Benchmark the exported PyTorch forward or a portable ONNX on identical host tensors."""

import argparse
import time
from pathlib import Path

import numpy as np

from tools.custom_bev.quantization.common import INDEX, load, save, stats


def make_runner(args, path, meta):
    if args.checkpoint:
        import torch
        from tools.custom_bev.quantization.probe import graph, tensors
        from custom_bev.model import configure_occ_inference

        configure_occ_inference()
        model = graph(args.checkpoint, args.task)

        @torch.no_grad()
        def run(values):
            output = model(*tensors(values))
            if args.task == 'occ':
                output = [output]
            return [a.cpu().numpy() for a in output]

        return run, dict(
            runtime='PyTorch', version=str(torch.__version__), device=torch.cuda.get_device_name(0)
        )
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    sess = ort.InferenceSession(
        str(path / 'model.onnx'), sess_options=options, providers=['CPUExecutionProvider']
    )
    if [inp.name for inp in sess.get_inputs()] != ['img', *INDEX]:
        raise ValueError('Wrong ONNX bindings')
    if [out.name for out in sess.get_outputs()] != meta['output_names']:
        raise ValueError('Wrong ONNX outputs')
    return (lambda values: sess.run(None, values)), dict(
        runtime='ONNX Runtime', version=ort.__version__, device='CPU', threads=4
    )


def measure(args):
    base = args.out / 'fp32' / args.task
    src = base / 'torch'
    folder = args.out / args.mode / args.task
    meta = load(base / 'model.json')
    run, info = make_runner(args, folder, meta)
    dest = folder / ('torch' if args.checkpoint else 'onnx')
    dest.mkdir(exist_ok=True)
    times, maximum = [], 0.0
    for i in range(int((src / 'count.txt').read_text())):
        with np.load(str(src / f'{i}.npz')) as ref:
            values = {k: ref[k] for k in ('img', *INDEX)}
            for j in range(-args.warmup, args.repeats):
                start = time.perf_counter()
                outputs = run(values)
                elapsed = (time.perf_counter() - start) * 1000
                if j >= 0:
                    times.append(elapsed)
            arrays = dict(zip(meta['output_names'], outputs))
            for name, value in arrays.items():
                expected = ref[name]
                if value.shape != expected.shape or not np.isfinite(value).all():
                    raise ValueError('Invalid output ' + name)
                maximum = max(maximum, float(np.abs(value - expected).max()))
            if not args.checkpoint:
                np.savez(str(dest / f'{i}.npz'), timestamp=ref['timestamp'], **arrays)
    report = dict(
        info,
        **stats(times),
        max_abs_vs_reference=maximum,
        warmup=args.warmup,
        repeats=args.repeats,
        times_ms=times,
    )
    save(dest / 'benchmark.json', report)
    print(info, 'p50', report['p50_ms'], 'ms. Max abs vs PTH', maximum)
    if args.checkpoint and maximum > 2e-5:
        raise ValueError('Export forward differs from MMDet3D reference')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('task')
    p.add_argument('mode')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--warmup', type=int, required=True)
    p.add_argument('--repeats', type=int, required=True)
    measure(p.parse_args())
