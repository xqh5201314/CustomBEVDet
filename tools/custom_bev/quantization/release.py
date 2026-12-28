"""Replay one frozen quantize engine or search winner before packaging."""

import argparse
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

from .cli import ORT, TOOLS, VAD, engine_files, onnx_dir, run, verification_args, verify_files
from .common import MODES, digest, load, save
from .frame_perf import measure, write_report
from .evidence import bind_score, source_inputs
from .package import package
from .release_policy import check_release, validate_policy
from .report import evaluate


def select(root, mode):
    """Only use the search result to locate the engine. Never reuse its val score."""
    if mode:
        return root, mode, load(root / 'run.json')['config']
    best = load(root / 'best.json')
    candidate = root / 'trials' / best['id']
    cfg = load(root / 'plan.json')['source']['config']
    engine = candidate / best['mode'] / cfg['task'] / 'model.engine'
    if (
        candidate.resolve().parent != (root / 'trials').resolve()
        or best['mode'] not in MODES
        or digest(engine) != best['engine_sha256']
    ):
        raise ValueError('Search winner mismatch')
    return candidate, best['mode'], cfg


def copy_candidate(source, root, mode, task):
    folder = Path(mode) / task
    manifest = load(source / folder / 'manifest.json')
    expected = {str(p.relative_to(source)) for p in engine_files(source, task, mode)}
    if manifest['task'] != task or manifest['mode'] != mode or set(manifest['sha256']) != expected:
        raise ValueError('Invalid candidate manifest')
    for name in expected:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target)
    verify_files(root, manifest['sha256'])
    save(root / folder / 'manifest.json', manifest)
    return manifest


def replay(a, cfg):
    root, task, mode = a.out, a.task, a.mode
    model = root / mode / task
    manifest = load(model / 'manifest.json')
    meta = load(model / 'model.json')
    limits = load(a.policy)
    validate_policy(meta, limits)
    frames = load(a.data / 'frames.json')
    if not any(f.get('split') == a.split for f in frames):
        raise ValueError('No labeled ' + a.split + ' split. Use --diagnostic for val only.')
    evaluation = dict(verification_args(a), profile='file_to_prediction_v1')
    sources = source_inputs(a, cfg, evaluation)
    evaluation['scenes'] = sources['scenes']
    save(root / 'evaluation.json', evaluation)
    # Rebuild the reference decoder only. Use the selected engine and its original plugin.
    run(root / 'compile.log', 'bash', TOOLS / 'build.sh', 'runner')
    run(
        root / 'reference.log',
        VAD,
        TOOLS / 'reference.py',
        root / mode,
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
    run(
        root / 'runner.log',
        root / 'custom_infer',
        model,
        a.data,
        a.split,
        model / 'cpp',
        '--profile',
        a.warmup,
        a.repeats,
    )
    # Share only the model file with ORT. It uses the exact inputs sent by C++.
    graph = onnx_dir(root, task, mode) / 'model.onnx'
    run(
        root / 'ort.log',
        ORT,
        TOOLS / 'ort_infer.py',
        root / mode,
        '--source',
        'cpp',
        '--tasks',
        task,
        '--graph',
        graph,
    )
    import torch
    from tools.custom_bev.validate import validate

    score = validate(
        SimpleNamespace(
            build=root / mode,
            study=a.study,
            data=a.data,
            split=a.split,
            weights=a.weights,
            labels=True,
        ),
        task,
        mixed=mode != 'fp32',
    )
    if sources != source_inputs(a, cfg, evaluation):
        raise ValueError('Inputs changed during release verification')
    evaluate(score, task, mode, limits['max_drop'], limits['min_agreement'])
    score.update(
        weights=manifest['weights'],
        onnx=manifest['onnx'],
        engine_bytes=(model / 'model.engine').stat().st_size,
    )
    latency = measure(model / 'cpp', score['timestamps'], a.repeats)
    performance = {'pth': {'device': torch.cuda.get_device_name(0)}, mode: latency}
    release = score['release'] = check_release(score, meta, evaluation, limits, latency)
    bind_score(root, mode, score, cfg, evaluation, limits, sources, performance)
    write_report(root, mode, latency, evaluation, performance['pth']['device'],
                 score['evidence']['engine_sha256'])
    save(model / 'alignment.json', score)
    save(
        root / 'comparison.json',
        dict(
            status=release['status'],
            task=task,
            inputs=cfg,
            evaluation=evaluation,
            limits=limits,
            performance=performance,
            results={mode: score},
        ),
    )
    save(root / 'status.json', dict(release, alignment=score['status']))
    print('alignment', score['status'], 'release', release['status'], 'P95 ms', latency['p95_ms'])
    print('File to prediction (ms)', latency['profile']['summary']['stages']['e2e_ms'])
    for reason in score['errors'] + release['errors']:
        print('-', reason)
    if score['status'] != 'passed' or (not a.diagnostic and release['status'] != 'passed'):
        raise SystemExit('Acceptance failed. See ' + str(root / 'comparison.json'))
    package(root, mode, diagnostic=a.diagnostic)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True, help='quantize run or mixed_search folder')
    p.add_argument('--mode', choices=MODES, help='Required for quantize. Omit for mixed_search.')
    p.add_argument('--output', type=Path, required=True, help='New, empty verification folder')
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--study', type=Path, required=True)
    p.add_argument(
        '--policy', type=Path, required=True, help='Explicit acceptance thresholds (JSON)'
    )
    p.add_argument('--diagnostic', action='store_true', help='Use val and forbid formal release')
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--repeats', type=int, default=10)
    p.add_argument('--lidar-dim', type=int, default=5)
    a = p.parse_args()
    if a.warmup < 0 or a.repeats < 1 or a.lidar_dim < 3:
        p.error('Invalid benchmark or point cloud dimensions')
    source, a.mode, cfg = select(a.out.resolve(), a.mode)
    a.task, a.weights = cfg['task'], cfg['weights']
    if a.task not in ('det', 'occ') or a.mode not in cfg['modes']:
        p.error('Task or engine mode missing from original run')
    a.out, a.study, a.data = a.output.resolve(), a.study.resolve(), a.data.resolve()
    if a.out.exists() and any(a.out.iterdir()):
        p.error('Use an empty --output directory')
    a.split, a.no_labels = ('val' if a.diagnostic else 'test'), False
    a.out.mkdir(parents=True, exist_ok=True)
    save(a.out / 'status.json', dict(status='incomplete'))
    os.environ.update(
        OUT=str(a.out),
        MPLCONFIGDIR=str(a.out / 'mpl'),
        NUMBA_CACHE_DIR=str(a.out / 'numba'),
        BEV_ORT_THREADS='1',
    )
    try:
        copy_candidate(source, a.out, a.mode, a.task)
        replay(a, cfg)
    except (ValueError, OSError, KeyError, RuntimeError, SystemExit) as exc:
        if load(a.out / 'status.json')['status'] != 'failed':
            save(a.out / 'status.json', dict(status='failed', errors=[str(exc)]))
        raise SystemExit(str(exc)) from exc


if __name__ == '__main__':
    main()
