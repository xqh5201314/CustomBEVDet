"""Optional bridge to the existing C++ runtime's Sparse4D ONNX exporter."""
import importlib.util
from pathlib import Path

import torch

from ..geometry import write_json
from .model import Stream, project_anchor, relative_motion
from .deploy_v1 import R101Export, flatten, inputs_v1

INPUTS = ['img', 'lidar2img', 'image_wh', 'time_interval', 'temp_instance_feature',
          'temp_anchor', 'mask', 'track_id']
OUTPUTS = ['pred_instance_feature', 'pred_anchor', 'pred_class_score']


def definitions(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_wrapper(model, exporter_path, sparse_repo, device):
    runtime = definitions(exporter_path)
    if model.version == 'v1':
        v1 = definitions(exporter_path.with_name('sparse4d_v1_model.py'))
        return R101Export(runtime, v1, model).to(device).eval()
    cfg = Path(sparse_repo) / 'dataset/config/sparse4d_temporal_r50_1x1_bs1_256x704_mini.py'
    # Construct the runtime model without unpickling any checkpoint in the external script.
    ref, _ = runtime._build_sparse4d_model(str(sparse_repo), str(cfg), model.version, None, True)
    weights = model.state_dict()
    # v2 stores fixed offsets in the config, v3 includes them in the checkpoint.
    if model.version == 'v2':
        weights['head.instance_bank.anchor_handler.fix_scale'] = torch.zeros(1, 3)
        for i in range(0, 36, 7):
            weights[f'head.layers.{i}.kps_generator.fix_scale'] = model.head.layers[i].kps_generator.fix_scale
    ref.load_state_dict(weights, strict=True)
    return runtime.UnifiedSparse4DOnnx(ref.to(device).eval(), 6, 256, 704).to(device).eval()


def bindings(stream, image, projection, meta, version):
    mask = 0
    features = image.new_zeros(600, 256)
    anchors = image.new_zeros(600, 11)
    tracks = image.new_full((1, 900), -1, dtype=torch.int32)
    dt, relative = relative_motion(stream.previous, meta)
    if stream.memory is not None and relative is not None:
        mask = 1
        features, past, _, ids = stream.memory
        anchors = project_anchor(past, image.new_tensor(relative), dt, legacy=version == 'v3')
        tracks[0, :600] = ids
    return (image.contiguous(), projection[None], image.new_tensor([[[704., 256.]] * 6]),
            image.new_tensor([dt]), features[None], anchors[None], image.new_tensor([mask], dtype=torch.int32), tracks)


@torch.no_grad()
def export(model, ds, args, dest):
    import onnx
    wrapper = build_wrapper(model, args.exporter, args.sparse_repo, args.device)
    stream = Stream()
    v1 = model.version == 'v1'
    h4 = model.history_len == 4
    if v1:
        input_names = INPUTS[:4]
        names = ['pred_anchor', 'pred_class_score']
        if h4:
            input_names += ['hist_feats', 'hist_lidar2img', 'hist_T_cur2temp',
                             'hist_time_intervals', 'hist_valid_mask']
            names.insert(0, 'curr_mc_ms_feat')
    else:
        input_names = INPUTS
        names = OUTPUTS + (['pred_quality_score'] if model.version == 'v3' else []) + ['pred_track_id']
    rows = []
    dest.mkdir(parents=True, exist_ok=True)
    for i in range(min(len(ds), args.limit or model.history_len or 3)):
        image, projection, meta = ds[i]
        image, projection = image.to(args.device), projection.to(args.device)
        inputs = (inputs_v1(stream, image, projection, meta, model.history_len) if v1 else
                  bindings(stream, image, projection, meta, model.version))
        actual = wrapper(*inputs)
        out = model(image, projection, meta, stream)
        wanted = [out['boxes'], out['logits']]
        if h4:
            wanted.insert(0, flatten(stream.history[-1][1]))
        elif not v1:
            wanted.insert(0, out['features'])
        if out['quality'] is not None:
            wanted.append(out['quality'])
        if not v1:
            wanted.append(inputs[-1][0])
        if len(actual) != len(wanted):
            raise ValueError('Unexpected output count')
        mask = inputs[-1].tolist() if h4 else (0 if v1 else int(inputs[6]))
        row = dict(timestamp=meta['timestamp'], mask=mask, errors={})
        for name, value, expected in zip(names, actual, wanted):
            if value.shape != (1, *expected.shape):
                raise ValueError(f'Incorrect {name} shape {value.shape}')
            diff = (value[0] - expected).abs().float()
            row['errors'][name] = dict(max_abs=float(diff.max()), mean_abs=float(diff.mean()))
        print(row, flush=True)
        rows.append(row)
        del wanted, actual, out, value, diff, expected
    write_json(dest / 'pytorch_parity.json', rows)
    for row in rows:
        for name, e in row['errors'].items():
            if not (e['max_abs'] < .01 and e['mean_abs'] < .0001):
                raise ValueError(f'Parity failed on {name}: {e}')
    stem = f'v1_r101_h{model.history_len}' if v1 else f'{model.version}_r50'
    path = dest / f'sparse4d_{stem}.onnx'
    # Torch 2.0 folds ONNX index constants on CPU, even with a CUDA trace.
    # Keep the parity pass on the requested device, then trace on CPU.
    if inputs[0].device.type != 'cpu':
        wrapper.cpu()
        inputs = tuple(t.cpu() for t in inputs)
    torch.onnx.export(wrapper, inputs, str(path), input_names=input_names, output_names=names,
                      opset_version=16, do_constant_folding=True)
    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    if ([x.name for x in graph.graph.input] != input_names or [x.name for x in graph.graph.output] != names
            or sum(n.op_type == 'DeformableAttentionAggrPlugin' for n in graph.graph.node) != (24 if h4 else 6)
            or sum(n.op_type == 'ModulatedDeformConv2dPlugin' for n in graph.graph.node) != (26 if v1 else 0)):
        raise ValueError('Unexpected Sparse4D graph bindings or DFA plugin count')
    print(path, flush=True)
