"""Export the SDK ABI, optionally calibrating image convolutions with ModelOpt."""
import copy
import inspect
import os
import shutil
import tempfile
from pathlib import Path
import subprocess
import sys

import torch
from torch import nn

from ..geometry import read_json, write_json
from .model import Deploy
from .pipeline import cache, frames, inputs
from .profiles import RANKS


def _fold(module):
    # All following pairs are on the same branch in blocks.py.
    for child in module.children():
        _fold(child)
    pairs = [('conv' + i, 'bn' + i) for i in ('', '1', '2', '3')]
    pairs.append(('atrous_conv', 'bn'))
    if isinstance(module, nn.Sequential):
        pairs.extend((str(i), str(i + 1)) for i in range(len(module) - 1))
    for left, right in pairs:
        conv, bn = getattr(module, left, None), getattr(module, right, None)
        if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
            setattr(module, left, nn.utils.fuse_conv_bn_eval(conv, bn))
            setattr(module, right, nn.Identity())


def calibrate(model, args):
    import modelopt.torch.quantization as mtq
    _fold(model)
    candidates = [k for k, layer in model.named_modules()
                  if isinstance(layer, nn.Conv2d) and k.startswith('img_backbone.')]
    layers = [k for k in candidates if k not in args.fp16_layer]
    if not layers or set(args.fp16_layer) - set(candidates):
        raise ValueError('Check --fp16-layer names. At least one image convolution must remain.')
    cfg = copy.deepcopy(mtq.INT8_DEFAULT_CFG)
    # Explicit allowlist. Do not quantize attention, depth, temporal operations or heads.
    cfg['quant_cfg'] = {'default': {'enable': False}}
    for name in layers:
        for kind, axis in [('input', None), ('weight', 0)]:
            cfg['quant_cfg'][f'{name}.{kind}_quantizer'] = dict(num_bits=8, axis=axis, enable=True)
    batch = frames(args, 'train', model.profile)

    def forward_loop(net):
        history = None
        for pair in batch:
            x = inputs(args.root, model.profile, pair, args.device, history)
            history = cache(net(x), model.profile, history if pair[1] is not None else None)

    quant = mtq.quantize(model, cfg, forward_loop=forward_loop)
    write_json(args.work_dir / 'calibration.json', dict(
        model=model.profile.name, convolutions=layers, fp16=args.fp16_layer,
        samples=[dict(scene=f.get('scene'), timestamp=f['timestamp']) for f, _ in batch]))
    return quant


def example(profile, device):
    h, w = profile.size
    grid = profile.grid
    data = {'img': torch.zeros(6, 3, h, w)}
    for k in RANKS:
        data[k] = torch.arange(8, dtype=torch.int32)
    data['interval_lengths'].fill_(1)
    if profile.cam_params:
        data['cam_params'] = torch.zeros(1, 6, 27)
    if profile.temporal:
        data.update(adj_feats=torch.zeros(1, profile.adj_num, profile.temporal_channels, grid, grid),
                    transforms=torch.tensor([[[1., 0., 0., 0., 1., 0.]]]).repeat(1, profile.adj_num, 1),
                    flag=torch.zeros(1, 1, dtype=torch.int32))
    if profile.stereo:
        data.update(prev_stereo_feat=torch.zeros(6, profile.stereo_channels, h // 4, w // 4),
                    curr2adjsensor=torch.eye(4).expand(1, 6, 4, 4).contiguous())
    return tuple(data[k].to(device) for k in profile.inputs)


def check_graph(path, p):
    import onnx
    graph = onnx.load(str(path)).graph
    if tuple(v.name for v in graph.input) != p.inputs or tuple(v.name for v in graph.output) != p.outputs:
        raise ValueError(f'{path} has different bindings from {p.name}')
    ops = {n.op_type for n in graph.node}
    expected = {'bev_pool_v2'}
    if p.temporal:
        expected.update(('AlignBEV', 'GatherBEV'))
    if p.stereo:
        expected.add('StereoCostVolume')
    if expected - ops:
        raise ValueError(f'Missing SDK operators: {expected - ops}')
    return ops


@torch.no_grad()
def export(args, model):
    model.eval()
    p = model.profile
    if args.int8:
        model = calibrate(model, args)
    elif args.fp16_layer:
        raise ValueError('--fp16-layer requires --int8')
    path = args.work_dir / (p.name + ('.qdq' if args.int8 else '') + '.onnx')
    options = {}
    signature = inspect.signature(torch.onnx.export).parameters
    if 'dynamo' in signature:
        options['dynamo'] = False
    if 'enable_onnx_checker' in signature:
        options['enable_onnx_checker'] = False
    torch.onnx.export(Deploy(model).eval(), example(p, args.device), str(path),
                      input_names=list(p.inputs), output_names=list(p.outputs), opset_version=17 if model.swin else 13,
                      dynamic_axes={k: {0: 'ranks' if k.startswith('ranks') else 'intervals'}
                                    for k in RANKS}, **options)
    ops = check_graph(path, p)
    # Decomposed LayerNorm squares in FP16 overflow for the high-resolution Swin features.
    if model.swin and 'LayerNormalization' not in ops:
        raise ValueError('Swin-B requires native LayerNormalization (opset 17)')
    if args.int8 and not {'QuantizeLinear', 'DequantizeLinear'} <= ops:
        raise ValueError('ModelOpt did not emit Q/DQ nodes')
    print(path)
    if args.fuse and p.task != 'det' and not p.voxel:
        fused = path.with_suffix('.fused.onnx')
        subprocess.run([sys.executable, '-B', str(args.sdk / 'tools/fuse_occhead_onnx.py'),
                        '--input', str(path), '--output', str(fused), '--output-name', 'cls_occ_label'],
                       check=True)
        if 'TRT_FusedOccHead' not in check_graph(fused, p):
            raise ValueError('OCC head fusion failed')
        path = fused
    return path


def build(args, profile, path):
    """Use the installed SDK compiler and YAML as read-only dependencies."""
    ops = check_graph(path, profile)
    if profile.size[0] == 512 and 'LayerNormalization' not in ops:
        raise ValueError('Re-export this Swin model using opset 17 before FP16 compilation')
    precision = 'int8' if 'QuantizeLinear' in ops else 'fp16'
    config = args.sdk / 'cfgs' / (profile.config + '.yaml')
    if profile.task == 'joint':
        import yaml
        data = yaml.safe_load(config.read_text())
        data['sampling'] = profile.sampling
        data['grid_config']['depth'] = list(profile.depth)
        data['bev_range'] = [-40, -40, -5, 40, 40, 3]
        config = args.work_dir / 'bevdepth_pano_joint.yaml'
        config.write_text(yaml.safe_dump(data, sort_keys=False))
    output = args.work_dir / (Path(path).stem + '.' + precision + '.engine')
    if output.exists():
        raise FileExistsError(f'Use a fresh --work-dir to avoid stale engines: {output}')
    binary = args.sdk / 'build/export'
    env = dict(os.environ, LD_LIBRARY_PATH=str(binary.parent) + ':' + os.getenv('LD_LIBRARY_PATH', ''))
    source = Path(path).resolve()
    with tempfile.TemporaryDirectory() as directory:
        graph = source
        if str(source).startswith('/mnt/') and source.stat().st_size >= 512 * 1024**2:
            # WSL DrvFS can return a short read to the TRT C++ parser for large
            # embedded ONNX files. Keep the manifest pointing to the durable graph.
            graph = Path(directory) / source.name
            shutil.copyfile(str(source), str(graph))
        subprocess.run([str(binary), str(graph), str(output), str(config), '--' + precision],
                       check=True, env=env, cwd=str(args.work_dir))
        if graph != source:
            manifest = output.with_suffix('.engine.manifest.json')
            write_json(manifest, dict(read_json(manifest), onnx_file=str(source)))
    if not output.is_file() or not output.stat().st_size:
        raise RuntimeError(f'Missing engine {output}')
    print(output)
    return output
