"""Build and audit FP32, FP16, calibrated TRT INT8 and explicit ModelOpt INT8."""

import argparse
from collections import Counter
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys

from .common import MODES, INDEX, calibration_rows, input_manifest, load, save, digest, cache_path, feed

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
VAD = sys.executable
ORT = os.getenv('ORT_PYTHON', str(Path.home() / 'anaconda3/bin/python'))
MO = os.getenv('MO_PYTHON', str(Path.home() / 'anaconda3/envs/Model-Optimizer/bin/python'))


def run(log, *cmd, cwd=None):
    print('Running', ' '.join(map(str, cmd)), '->', log, flush=True)
    with log.open('w') as f:
        p = subprocess.run(list(map(str, cmd)), cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
    if p.returncode:
        print('\n'.join(log.read_text(errors='replace').splitlines()[-20:]), file=sys.stderr)
        raise SystemExit('Failed. See ' + str(log))


def checkpoint(a):
    return a.study / a.task / a.weights


def config(a):
    return dict(
        task=a.task,
        weights=a.weights,
        checkpoint_sha256=digest(checkpoint(a)),
        frames_sha256=digest(a.data / 'frames.json'),
        modes=a.modes,
        calib_frames=a.calib_frames,
        probe_frames=a.probe_frames,
        protect_top=a.protect_top,
        protect=a.protect,
        scope=a.scope,
    )


def hashes(out, files):
    return {str(p.relative_to(out)): digest(p) for p in files}


def verify_files(out, checksums):
    for key, checksum in checksums.items():
        if digest(out / key) != checksum:
            raise ValueError('Artifact changed: ' + key)


def seal_inputs(a, cfg):
    base = a.out / 'fp32' / a.task
    files = [a.out / n for n in ('build_engine', 'custom_infer', 'libcustom_pool.so')]
    files += [base / n for n in ('model.onnx', 'model.json', 'frustum.f32', 'convs.json')]
    if any(m.startswith('int8') for m in a.modes):
        files += [a.out / n for n in ('sensitivity.json', 'policy.json', 'calib/manifest.json')]
    save(a.out / 'run.json', dict(config=cfg, sha256=hashes(a.out, files)))


def prepare(a, cfg):
    root = a.out
    if root.exists() and any(root.iterdir()):
        raise ValueError('Use an empty --out for prepare/all, or --stage build/verify/report')
    root.mkdir(parents=True, exist_ok=True)
    base = root / 'fp32' / a.task
    base.mkdir(parents=True)
    run(root / 'compile.log', 'bash', TOOLS / 'build.sh', 'quantize')
    run(root / 'export.log', VAD, TOOLS / 'export.py', checkpoint(a), base, '--name-convs')
    run(root / 'portable.log', ORT, TOOLS / 'portable.py', base / 'trace.onnx', base / 'model.onnx')
    if load(base / 'model.json')['task'] != a.task:
        raise ValueError('Checkpoint task mismatch')
    if any(m.startswith('int8') for m in a.modes):
        rows = calibration_rows(a.data, a.calib_frames)
        calib = root / 'calib'
        run(
            root / 'calib.log',
            root / 'custom_infer',
            base,
            a.data,
            'train',
            calib,
            '--prepare',
            len(rows),
        )
        input_manifest(calib, rows)
        run(
            root / 'probe.log',
            VAD,
            '-u',
            HERE / 'probe.py',
            root,
            a.task,
            checkpoint(a),
            '--frames',
            a.probe_frames,
            '--top',
            a.protect_top,
            '--scope',
            a.scope,
            '--protect',
            a.protect,
        )
    seal_inputs(a, cfg)


def validate_calibration(root, task):
    calib = root / 'calib'
    meta = load(root / 'fp32' / task / 'model.json')
    for i, record in enumerate(load(calib / 'manifest.json')):
        p = calib / str(i)
        verify_files(p, record['sha256'])
        feed(calib, i, meta)


def onnx_dir(root, task, mode):
    return root / ('int8_qdq' if mode == 'int8_qdq' else 'fp32') / task


def engine_files(root, task, mode):
    d = root / mode / task
    files = [d / name for name in ('model.engine', 'model.json', 'frustum.f32', 'layers.json')]
    files.extend([root / 'libcustom_pool.so', onnx_dir(root, task, mode) / 'model.onnx'])
    if mode.startswith('int8'):
        files.extend([root / 'policy.json', root / 'calib/manifest.json'])
    if mode == 'int8_qdq':
        files.append(d / 'calibration.json')
    return files


def seal_engine(root, task, mode, require_int8=True):
    d = root / mode / task
    src = onnx_dir(root, task, mode)
    meta = load(d / 'model.json')
    layers = load(d / 'layers.json')['Layers']
    header = Path(os.environ['TRT_ROOT']) / 'include/NvInferVersion.h'
    macros = dict(
        re.findall(r'^#define NV_TENSORRT_(MAJOR|MINOR|PATCH|BUILD)\s+(\d+)', header.read_text(), re.M)
    )
    conv = [layer for layer in layers if 'Conv' in layer['LayerType'] and 'Weights' in layer]
    counts = Counter(layer['Weights']['Type'] for layer in conv)
    if not counts or (require_int8 and mode.startswith('int8') and not counts['Int8']):
        raise ValueError('No matching convolution weights in engine, inspect layers.json')
    if (mode == 'fp16' and not counts['Half']) or (mode == 'fp32' and set(counts) != {'Float'}):
        raise ValueError('Engine precision mismatch')
    save(
        d / 'manifest.json',
        dict(
            task=task,
            mode=mode,
            epoch=meta['epoch'],
            tensorrt='.'.join(macros[k] for k in ('MAJOR', 'MINOR', 'PATCH', 'BUILD')),
            weights=counts,
            onnx=str((src / 'model.onnx').relative_to(root)),
            sha256=hashes(root, engine_files(root, task, mode)),
            inputs=dict(img='float32 NCHW', **{key: 'int32 dynamic' for key in INDEX}),
            outputs={key: 'float32' for key in meta['output_names']},
            preprocess='OpenCV INTER_LINEAR RGB, full image, mean 123.675/116.28/103.53, std 58.395/57.12/57.375',
            bindings=load(d / 'layers.json').get('Bindings', []),
        ),
    )
    print(mode, 'actual Conv weight types', dict(counts))


def build(a):
    out = a.out
    base = out / 'fp32' / a.task
    if any(m.startswith('int8') for m in a.modes):
        validate_calibration(out, a.task)
    for mode in a.modes:
        dest = out / mode / a.task
        dest.mkdir(parents=True, exist_ok=True)
        if dest != base:
            for filename in ('frustum.f32', 'model.json'):
                shutil.copyfile(base / filename, dest / filename)
        if mode == 'int8_qdq':
            run(dest / 'quant.log', MO, '-u', HERE / 'modelopt_ptq.py', out, a.task, cwd=out)
        cache = cache_path(out, a.task, mode) if mode in ('int8_minmax', 'int8_entropy') else '-'
        run(dest / 'build.log', out / 'build_engine', out, a.task, mode, cache)
        # A search still scores a plan that completely fell back to FP16,
        # then rejects it based on the actual inspector output.
        seal_engine(out, a.task, mode, require_int8=not getattr(a, 'inspect_fallback', False))


def capture_fingerprint(a, sources):
    return dict(sources=sources, manifests={
        mode: digest(a.out / mode / a.task / 'manifest.json') for mode in a.modes
    })


def verify(a, sources):
    out = a.out
    timing = ['--warmup', a.warmup, '--repeats', a.repeats]
    run(
        out / 'reference.log',
        VAD,
        '-u',
        TOOLS / 'reference.py',
        out / 'fp32',
        a.study,
        a.data,
        a.split,
        '--weights',
        a.weights,
        '--lidar-dim',
        a.lidar_dim,
        '--tasks',
        a.task,
        *([] if a.no_labels else ['--labels']),
    )
    run(
        out / 'pth.log',
        VAD,
        '-u',
        HERE / 'benchmark.py',
        out,
        a.task,
        'fp32',
        '--checkpoint',
        checkpoint(a),
        *timing,
    )
    for mode in ('fp32', 'int8_qdq'):
        if mode in a.modes:
            d = out / mode / a.task
            run(d / 'ort.log', ORT, '-u', HERE / 'benchmark.py', out, a.task, mode, *timing)
    for mode in a.modes:
        d = out / mode / a.task
        run(
            d / 'bench.log',
            out / 'custom_infer',
            d,
            a.data,
            a.split,
            d / 'cpp',
            '--bench',
            a.warmup,
            a.repeats,
        )
    save(out / 'sources.json', sources)
    save(out / 'evaluation.json', verification_args(a))


def verification_args(a):
    return dict(
        split=a.split, warmup=a.warmup, repeats=a.repeats, labels=not a.no_labels, lidar_dim=a.lidar_dim
    )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=['det', 'occ'], required=True)
    p.add_argument('--study', type=Path, required=True, help='Root containing det/ or occ/')
    p.add_argument('--weights', default='best.pth')
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True, help='Separate directory per task and policy')
    p.add_argument('--stage', choices=['all', 'prepare', 'build', 'verify', 'report'], default='all')
    p.add_argument(
        '--modes', choices=MODES, nargs='+', default=list(MODES), help='FP32 is always included'
    )
    p.add_argument('--calib-frames', type=int, default=32)
    p.add_argument('--probe-frames', type=int, default=4)
    p.add_argument('--scope', choices=['image', 'backbones', 'all'], default='backbones')
    p.add_argument('--protect-top', type=int, default=3)
    p.add_argument('--protect', default='', help='Additional FP16 protection by module regex')
    p.add_argument('--split', choices=['val', 'test'], default='val')
    p.add_argument('--no-labels', action='store_true')
    p.add_argument('--lidar-dim', type=int, default=5)
    p.add_argument('--warmup', type=int, default=2)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--max-drop', type=float, help='Maximum metric drop vs FP32, fraction')
    p.add_argument('--min-agreement', type=float, help='Minimum PTH-engine agreement, fraction')
    return p


def main():
    p = parser()
    a = p.parse_args()
    if (
        min(a.probe_frames, a.calib_frames, a.repeats) < 1
        or min(a.protect_top, a.warmup) < 0
        or any(v is not None and not 0 <= v <= 1 for v in (a.max_drop, a.min_agreement))
        or (a.no_labels and a.max_drop is not None)
    ):
        p.error('Invalid calibration count, benchmark settings or acceptance limits')
    a.out, a.study, a.data = a.out.resolve(), a.study.resolve(), a.data.resolve()
    a.modes = [m for m in MODES if m == 'fp32' or m in a.modes]
    os.environ.update(
        OUT=str(a.out),
        MPLCONFIGDIR=str(a.out / 'mpl'),
        XDG_CACHE_HOME=str(a.out / 'mo_cache'),
        NUMBA_CACHE_DIR=str(a.out / 'numba'),
    )
    cfg = config(a)
    if a.stage in ('all', 'prepare'):
        prepare(a, cfg)
        if a.stage == 'prepare':
            return
    record = load(a.out / 'run.json')
    if record['config'] != cfg:
        raise ValueError('Use the same data, checkpoint and quantization options as prepare')
    verify_files(a.out, record['sha256'])
    save(a.out / 'status.json', dict(status='incomplete'))
    if a.stage != 'report':
        save(a.out / 'evaluation.json', {})
    if a.stage in ('all', 'build'):
        build(a)
        if a.stage == 'build':
            return
    for mode in a.modes:
        verify_files(a.out, load(a.out / mode / a.task / 'manifest.json')['sha256'])
    from .evidence import source_inputs

    if a.stage in ('all', 'verify'):
        verify(a, capture_fingerprint(a, source_inputs(a, cfg, verification_args(a))))
    if load(a.out / 'evaluation.json') != verification_args(a):
        raise ValueError('Run verify with the same split, labels and benchmark settings first')
    from .report import analyze

    sources = source_inputs(a, cfg, verification_args(a))
    if not (a.out / 'sources.json').exists() or capture_fingerprint(a, sources) != load(a.out / 'sources.json'):
        raise ValueError('Missing or changed evaluation sources. Run --stage verify again.')
    analyze(a, sources)


if __name__ == '__main__':
    main()
