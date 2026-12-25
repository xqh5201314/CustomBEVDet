"""Isolate W8A8 sensitivity of each named convolution on training inputs."""

import argparse
import csv
from pathlib import Path
import mmcv
import numpy as np
import torch
from mmdet3d.models import build_detector

from custom_bev.model import configure_occ_inference, detector_config
from tools.custom_bev.export import Graph, RANKS
from tools.custom_bev.quantization.common import feed, load, save, policy


def graph(checkpoint, task):
    ckpt = torch.load(str(checkpoint), map_location='cpu')
    cfg = mmcv.Config(ckpt['config'])
    if cfg.get('task', 'det') != task:
        raise ValueError('Checkpoint task mismatch')
    model = build_detector(detector_config(cfg))
    model.load_state_dict(ckpt['state_dict'], strict=True)
    return Graph(model, task).eval().cuda()


def tensors(values):
    return tuple(torch.from_numpy(values[k]).cuda() for k in ['img'] + RANKS)


def fake_int8(x, maximum):
    step = maximum.clamp(min=1e-12) / 127
    return (x / step).round().clamp_(-127, 127) * step


@torch.no_grad()
def analyze(args):
    configure_occ_inference()
    root = args.out
    src = root / 'fp32' / args.task
    meta = load(src / 'model.json')
    names = load(src / 'convs.json')
    model = graph(args.checkpoint, args.task)
    modules = dict(model.model.named_modules())
    layers = {k: modules[k] for k in names}
    if len(layers) != len(names) or not all(isinstance(m, torch.nn.Conv2d) for m in layers.values()):
        raise ValueError('Expected unique PyTorch convolution names')
    batches = load(root / 'calib/manifest.json')
    n = min(args.frames, len(batches))
    ids = np.linspace(0, len(batches) - 1, n, dtype=int).tolist()
    maxima = {k: torch.zeros((), device='cuda') for k in layers}
    handles = []
    for name, layer in layers.items():

        def capture(module, inputs, name=name):
            maxima[name] = torch.maximum(maxima[name], inputs[0].abs().max())

        handles.append(layer.register_forward_pre_hook(capture))
    for i in range(len(batches)):
        model(*tensors(feed(root / 'calib', i, meta)))
    for handle in handles:
        handle.remove()
    rows = []
    # Limit GPU memory independently of the number of probe frames.
    errs = {k: [] for k in layers}
    for i in ids:
        inputs = tensors(feed(root / 'calib', i, meta))
        ref = model(*inputs)
        references = [ref] if args.task == 'occ' else list(ref)
        scales = [a.norm().clamp(min=1.0e-6) for a in references]
        for name, layer in layers.items():
            weight = layer.weight.detach().clone()
            maximum = weight.abs().flatten(1).max(1).values[:, None, None, None]
            # Per-output-channel scaling commutes with inference BN folding.
            layer.weight.copy_(fake_int8(weight, maximum))
            hook = layer.register_forward_pre_hook(lambda m, x: (fake_int8(x[0], maxima[name]),))
            try:
                result = model(*inputs)
            finally:
                hook.remove()
                layer.weight.copy_(weight)
            outputs = [result] if args.task == 'occ' else list(result)
            diffs = [(a - b).abs() for a, b in zip(references, outputs)]
            relative = torch.stack([d.norm() / s for d, s in zip(diffs, scales)]).mean()
            peak = torch.stack([d.max() for d in diffs]).max()
            if args.task == 'occ':

                def decode(t):
                    return t.argmax(1) if t.ndim == 5 else t >= 0.5

                drift = (decode(ref) != decode(result)).float().mean()
            else:
                drift = (ref[-1].sigmoid() - result[-1].sigmoid()).abs().mean()
            errs[name].append(torch.stack((relative, peak, drift)))
        print('Isolated W8A8 probe', i, len(layers), 'convolutions')
    for name in layers:
        values = torch.stack(errs[name]).cpu().numpy()
        rows.append(
            dict(
                name=name,
                activation_max=float(maxima[name]),
                relative_l2=float(values[:, 0].mean()),
                max_abs=float(values[:, 1].max()),
                decision_drift=float(values[:, 2].mean()),
            )
        )
    rows.sort(key=lambda r: (-r['relative_l2'], r['name']))
    selection = policy(rows, args.top, args.protect, args.scope)
    for row in rows:
        row['protection'] = selection['protect'].get(row['name'], '')
    save(
        root / 'sensitivity.json',
        dict(
            frames=[batches[i]['timestamp'] for i in ids],
            calibration_frames=len(batches),
            drift='voxel_flip' if args.task == 'occ' else 'heatmap_sigmoid_mae',
            layers=rows,
        ),
    )
    with (root / 'sensitivity.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save(root / 'policy.json', selection)
    print('INT8 candidates', len(selection['quantize']), 'highest drift', rows[0])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('task', choices=['det', 'occ'])
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--frames', type=int, default=4)
    p.add_argument('--top', type=int, default=3)
    p.add_argument('--protect', default='')
    p.add_argument('--scope', default='backbones')
    analyze(p.parse_args())
