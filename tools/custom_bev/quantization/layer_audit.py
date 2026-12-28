"""Audit GT, production outputs and shared activations of a quantize run."""

import argparse
from collections import Counter
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace

import numpy as np

from .cli import HERE, TOOLS, ORT, VAD, run, validate_calibration, verify_files, onnx_dir
from .common import MODES, digest, load, save
from .report import evaluate
from .evidence import source_inputs
from .layer_winner import conv_types, manifest, select


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True, help='Existing quantize run')
    p.add_argument(
        '--study', type=Path, required=True, help='Checkpoint root containing det/ or occ/'
    )
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--winner', type=Path, help='Audit the winner of this mixed_search directory')
    p.add_argument('--audit', type=Path, help='Original search audit, default OUT/layer_audit')
    p.add_argument('--output', type=Path, help='Default (WINNER or OUT)/layer_audit')
    p.add_argument(
        '--modes',
        nargs='+',
        choices=MODES,
        help='Subset of engines in this run. FP32 is always included',
    )
    p.add_argument('--frames', type=int, default=2, help='Evenly sampled layer frames, 0 for all')
    p.add_argument('--split', default='val', choices=['val', 'test'])
    p.add_argument('--lidar-dim', type=int, default=5)
    p.add_argument('--max-drop', type=float, help='Maximum GT metric decrease, absolute fraction')
    p.add_argument('--min-agreement', type=float, help='Minimum task agreement vs PyTorch')
    p.add_argument('--fp32-rel-l2', type=float, default=1e-4)
    p.add_argument('--max-rel-l2', type=float, help='Mixed precision, worst frame per layer')
    p.add_argument('--min-cosine', type=float, help='Mixed precision, worst frame per layer')
    a = p.parse_args()
    if (
        a.frames < 0
        or a.lidar_dim < 3
        or any(
            x is not None and not 0 <= x <= 1 for x in (a.max_drop, a.min_agreement, a.min_cosine)
        )
        or any(x is not None and not 0 <= x < float('inf') for x in (a.fp32_rel_l2, a.max_rel_l2))
    ):
        p.error('Invalid sample count or threshold')
    a.out, a.study, a.data = a.out.resolve(), a.study.resolve(), a.data.resolve()
    if a.winner:
        if a.modes:
            p.error('--winner selects FP32 and the winning mode automatically')
        a.winner = a.winner.resolve()
        a.audit = (a.audit or a.out / 'layer_audit').resolve()
    elif a.audit:
        p.error('--audit is only for --winner')
    a.output = (a.output or (a.winner or a.out) / 'layer_audit').resolve()
    if a.winner and (
        a.output in (a.winner, a.audit) or a.output.exists() and any(a.output.iterdir())
    ):
        p.error('Use a fresh --output directory for winner audits')
    if a.output == a.out:
        p.error('Use a dedicated report directory, separate from the quantize run')
    a.output.mkdir(parents=True, exist_ok=True)
    a.logs = a.output / 'logs'
    a.logs.mkdir(exist_ok=True)
    os.environ.update(MPLCONFIGDIR=str(a.output / 'mpl'), CUBLAS_WORKSPACE_CONFIG=':4096:8')
    save(a.output / 'status.json', dict(status='incomplete'))
    return a


def prepare(a):
    record = load(a.out / 'run.json')
    a.config = cfg = record['config']
    if a.modes and set(a.modes).difference(cfg['modes']):
        raise ValueError('Requested engine missing from this run')
    requested = a.modes or cfg['modes']
    a.task, a.weights = cfg['task'], cfg['weights']
    a.modes = [m for m in MODES if m in cfg['modes'] and (m == 'fp32' or m in requested)]
    a.checkpoint = a.study / a.task / a.weights
    if (
        a.task not in ('occ', 'det')
        or not a.modes
        or a.modes[0] != 'fp32'
        or any(m not in MODES for m in cfg['modes'])
        or digest(a.checkpoint) != cfg['checkpoint_sha256']
        or digest(a.data / 'frames.json') != cfg['frames_sha256']
    ):
        raise ValueError('Run, checkpoint or dataset mismatch')
    verify_files(a.out, record['sha256'])
    if a.winner:
        a.manifests = {'fp32': manifest(a.out, a.task, 'fp32')}
        select(a, record)
        os.environ.update(
            BEV_ORT_THREADS='1' if a.task == 'occ' else '4',
            NUMBA_CACHE_DIR=str(a.logs / 'numba'),
            XDG_CACHE_HOME=str(a.logs / 'cache'),
        )
    else:
        a.manifests = {m: manifest(a.out, a.task, m) for m in a.modes}
    a.onnx_modes = [m for m in a.modes if m in ('fp32', 'int8_qdq')]
    if any(m.startswith('int8') for m in a.modes):
        validate_calibration(a.out, a.task)


def source(a, mode):
    return a.out if mode == 'fp32' else getattr(a, 'candidate', a.out)


def production(a, root):
    """Repeat full inference on labeled data. Never modify the release plans or old scores."""
    from tools.custom_bev.validate import validate

    task = a.task
    base = root / 'fp32' / task
    runner = a.out / 'custom_infer'
    if getattr(a, 'winner', None):
        root.mkdir(parents=True, exist_ok=True)
        (root / 'libcustom_pool.so').symlink_to(a.candidate / 'libcustom_pool.so')
        run(a.logs / 'runner.log', 'env', 'OUT=' + str(root), 'bash', TOOLS / 'build.sh', 'runner')
        runner = root / 'custom_infer'
        a.selected['runner_sha256'] = digest(runner)
    for mode in a.modes:
        d = root / mode / task
        d.mkdir(parents=True)
        for key in ('model.json', 'frustum.f32', 'model.engine', 'model.onnx', 'convs.json'):
            src = source(a, mode) / mode / task / key
            if src.is_file():
                (d / key).symlink_to(src)
    run(
        a.logs / 'reference.log',
        VAD,
        TOOLS / 'reference.py',
        root / 'fp32',
        a.study,
        a.data,
        a.split,
        '--weights',
        a.weights,
        '--lidar-dim',
        a.lidar_dim,
        '--tasks',
        task,
        '--labels',
    )
    for mode in a.onnx_modes:
        if mode != 'fp32':
            (root / mode / task / 'torch').symlink_to(base / 'torch')
        run(
            a.logs / ('ort_' + mode + '.log'),
            ORT,
            TOOLS / 'ort_infer.py',
            root / mode,
            '--tasks',
            task,
        )
    reports = {}
    for mode in a.modes:
        d = root / mode / task
        run(
            a.logs / ('release_' + mode + '.log'),
            runner,
            d,
            a.data,
            a.split,
            d / 'cpp',
            '--dump',
        )
        args = SimpleNamespace(
            build=root / mode,
            study=a.study,
            weights=a.weights,
            data=a.data,
            split=a.split,
            labels=True,
        )
        result = validate(args, task, base, onnx_dir(root, task, mode), mixed=mode != 'fp32')
        if not result['passed']:
            save(a.logs / ('failed_alignment_' + mode + '.json'), result)
            raise ValueError('Release alignment failure ' + str(result['errors']))
        reports[mode] = evaluate(result, task, mode, a.max_drop, a.min_agreement)
        if getattr(a, 'winner', None) and result['timestamps'] != a.sources['timestamps']:
            raise ValueError('Unexpected replay timestamps')
        if result['timestamps'] != reports['fp32']['timestamps']:
            raise ValueError('Mismatched release timestamps')
        print('release', mode, result['frames'], 'agreement', result['agreement'], flush=True)
    save(a.output / 'production.json', reports)
    return reports


def diagnostics(a, root, d):
    """Build from immutable release ONNX, reusing policy and original calibration inputs."""
    d.mkdir()
    for key in ('policy.json', 'calib', 'libcustom_pool.so'):
        src = (a.out if key == 'calib' else getattr(a, 'candidate', a.out)) / key
        if src.exists():
            (d / key).symlink_to(src)
    if (a.out / 'timing.cache').exists():
        shutil.copyfile(a.out / 'timing.cache', d / 'timing.cache')
    run(a.logs / 'compile.log', 'env', 'OUT=' + str(d), 'bash', TOOLS / 'build.sh', 'builder')
    run(a.logs / 'mapping.log', ORT, HERE / 'layer_onnx.py', root, a.task, d, *a.onnx_modes)
    for mode in a.modes:
        path = d / mode / a.task
        path.mkdir(parents=True)
        if mode in a.onnx_modes:
            for name in ('model.json', 'model.onnx'):
                (path / name).symlink_to(root / mode / a.task / name)
        run(
            a.logs / ('debug_' + mode + '.log'),
            d / 'build_engine',
            d,
            a.task,
            mode,
            d / (mode + '.calib'),
            d / 'fp32.json',
        )


def inventory(a, d):
    info = {}
    names = set(load(a.out / 'fp32' / a.task / 'convs.json'))
    for mode in a.modes:
        path = d / mode / a.task
        layers = load(path / 'layers.json')
        weights = Counter(
            layer['Weights']['Type']
            for layer in layers['Layers']
            if 'Conv' in layer['LayerType'] and 'Weights' in layer
        )
        expected = dict(fp32='Float', fp16='Half').get(mode, 'Int8')
        if not weights[expected]:
            raise ValueError('No ' + expected + ' diagnostic convolution in ' + mode)
        record = a.manifests[mode]
        key = str(Path(mode) / a.task / 'model.engine')
        info[mode] = dict(
            release_weights=record['weights'],
            diagnostic_weights=weights,
            release_layers=conv_types(load(source(a, mode) / mode / a.task / 'layers.json'), names),
            diagnostic_layers=conv_types(layers, names),
            release_sha256=record['sha256'][key],
            diagnostic_sha256=digest(path / 'model.engine'),
        )
        if mode in ('int8_entropy', 'int8_minmax'):
            info[mode]['diagnostic_calibration_sha256'] = digest(d / (mode + '.calib'))
    return info


def activations(folder, rows):
    shapes = load(folder / 'shapes.json')
    if set(shapes) != {r['tensor'] for r in rows}:
        raise ValueError('Missing or extra activations ' + str(folder))
    return {
        key: np.memmap(folder / (key + '.f32'), dtype='f4', mode='r').reshape(shape)
        for key, shape in shapes.items()
    }


def frame_diffs(a, root, d, work, net, frames, i):
    from .layer_metrics import measure, verdict
    from .layer_torch import capture

    task = a.task
    base = root / 'fp32' / task
    common = load(d / 'fp32.json')
    names = load(base / 'model.json')['output_names']
    rows = []
    with np.load(base / 'torch' / (str(i) + '.npz')) as data:
        inputs = dict(data)
    stamp = int(inputs['timestamp'])
    if stamp != frames[i]:
        raise ValueError('Unexpected reference timestamp')
    maps = {'pth': capture(net, common, inputs)}

    def record(kind, pair, order, row, x, y, strict):
        metrics = measure(x, y)
        status = verdict(metrics, strict, a)
        rows.append(
            dict(
                frame=i,
                timestamp=stamp,
                kind=kind,
                pair=pair,
                order=order,
                name=row['name'],
                op=row['op'],
                tensor=row['tensor'],
                shape=list(x.shape),
                status=status,
                **metrics,
            )
        )

    def compare(ref, candidate):
        strict = candidate in ('onnx', 'fp32')
        for order, row in enumerate(common, 1):
            key = row['tensor']
            record(
                'layer',
                ref + ' vs ' + candidate,
                order,
                row,
                maps[ref][key],
                maps[candidate][key],
                strict,
            )

    def endpoint(mode, production):
        for order, name in enumerate(names, 1):
            row = dict(name=name, op='Output', tensor=name)
            record(
                'endpoint',
                mode + ' release vs diagnostic',
                order,
                row,
                production[name],
                maps[mode][name],
                mode in ('pth', 'onnx', 'fp32'),
            )

    def ort(mode):
        label = 'onnx' if mode == 'fp32' else 'onnx_qdq'
        plan = load(d / (mode + '.json'))
        run(
            a.logs / (label + '_' + str(i) + '.log'),
            ORT,
            HERE / 'layer_onnx.py',
            root,
            task,
            work,
            mode,
            '--frame',
            i,
        )
        maps[label] = activations(work / label, plan)
        with np.load(root / mode / task / 'onnx' / (str(i) + '.npz')) as z:
            endpoint(label, z)
        compare('pth', label)
        if mode == 'int8_qdq':
            compare('onnx', label)
            for order, row in enumerate(plan, 1):
                if 'source' in row:
                    src = row['source']
                    before = inputs['img'] if src == 'img' else maps[label][src]
                    record(
                        'rounding',
                        'onnx_qdq pre vs post',
                        order,
                        row,
                        before,
                        maps[label][row['tensor']],
                        False,
                    )

    def remove(label):
        del maps[label]
        shutil.rmtree(work / label)

    endpoint('pth', inputs)
    for mode in a.onnx_modes:
        shutil.copyfile(d / (mode + '.json'), work / (mode + '.json'))
    ort('fp32')
    for mode in a.modes:
        if mode == 'int8_qdq':
            ort(mode)
            remove('onnx')
        cpp = root / mode / task / 'cpp' / str(i)
        run(
            a.logs / (mode + '_' + str(i) + '.log'),
            d / 'build_engine',
            '--dump',
            d / mode / task / 'model.engine',
            cpp,
            work / mode,
        )
        maps[mode] = activations(work / mode, common)
        live = {
            name: np.fromfile(cpp / (name + '.f32'), dtype='f4').reshape(inputs[name].shape)
            for name in names
        }
        endpoint(mode, live)
        if a.winner:
            if mode == 'fp32':
                fp32_outputs = live
            else:
                for order, name in enumerate(names, 1):
                    row = dict(name=name, op='Output', tensor=name)
                    for ref, values in [('fp32', fp32_outputs), ('pth', inputs)]:
                        record(
                            'release',
                            ref + ' vs ' + mode,
                            order,
                            row,
                            values[name],
                            live[name],
                            False,
                        )
        compare('pth', mode)
        compare('onnx_qdq' if mode == 'int8_qdq' else 'onnx', mode)
        if mode != 'fp32':
            compare('fp32', mode)
            remove(mode)
    return rows


def audit(a, root, diag, reports):
    from custom_bev.model import configure_occ_inference
    from .probe import graph
    from .layer_metrics import summarize

    engines = inventory(a, diag)
    configure_occ_inference()
    net = graph(a.checkpoint, a.task)
    frames = reports['fp32']['timestamps']
    count = min(len(frames), a.frames or len(frames))
    ids = np.linspace(0, len(frames) - 1, count, dtype=int).tolist()
    all_rows = []
    for i in ids:
        with tempfile.TemporaryDirectory(prefix='frame-', dir=str(diag)) as tmp:
            rows = frame_diffs(a, root, diag, Path(tmp), net, frames, i)
        all_rows.extend(rows)
        print('frame', i, 'comparisons', len(rows), flush=True)
        save(a.output / 'frames.json', all_rows)
    from .layer_report import report

    if a.winner:
        for mode in a.modes:
            verify_files(source(a, mode), a.manifests[mode]['sha256'])
        if source_inputs(a, a.config, dict(split=a.split, labels=True)) != a.sources:
            raise ValueError('Data changed during replay')
    report(a, reports, engines, load(diag / 'fp32.json'), ids, summarize(all_rows))


def main():
    a = arguments()
    try:
        prepare(a)
        with tempfile.TemporaryDirectory(prefix='bev-audit-') as work:
            root, diag = Path(work) / 'release', Path(work) / 'diagnostics'
            reports = production(a, root)
            diagnostics(a, root, diag)
            audit(a, root, diag, reports)
    except (Exception, SystemExit) as exc:
        if load(a.output / 'status.json')['status'] != 'failed':
            save(a.output / 'status.json', dict(status='failed', errors=[str(exc)]))
        raise SystemExit(str(exc)) from exc


if __name__ == '__main__':
    main()
