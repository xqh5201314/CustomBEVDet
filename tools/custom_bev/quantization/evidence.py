"""Bind measured scores to their model, dataset, settings and timings."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from .cli import engine_files, onnx_dir, verify_files
from .common import MODES, digest, load


def _hash(value):
    blob = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def source_inputs(a, cfg, evaluation):
    """Hash shared inputs once per evaluation, including the GT actually read by reference.py."""
    data, study = a.data.resolve(), a.study.resolve()
    split = evaluation['split']
    if (
        a.task != cfg['task']
        or a.weights != cfg['weights']
        or digest(study / a.task / a.weights) != cfg['checkpoint_sha256']
        or digest(data / 'frames.json') != cfg['frames_sha256']
    ):
        raise ValueError('Checkpoint or frames.json changed')
    meta = load(a.out / (getattr(a, 'mode', None) or 'fp32') / a.task / 'model.json')
    frames = load(data / 'frames.json')
    left = cfg['calib_frames'] if any(m.startswith('int8') for m in cfg['modes']) else 0
    files, seen, scenes, timestamps = {}, {}, set(), []

    def record(path):
        if path not in files:
            files[path] = digest(path)
        return files[path]

    def isolate(kind, key, part):
        if seen.setdefault((kind, key), part) != part:
            raise ValueError('Cross-split overlap in ' + kind)

    for frame in frames:
        part = frame.get('split', 'train')
        scene = frame.get('scene')
        calibration = part == 'train' and left > 0
        if split == 'test':
            if not isinstance(scene, str) or not scene.strip():
                raise ValueError('Test isolation requires named scenes in every split')
            isolate('scene', scene, part)
            isolate('timestamp', frame['timestamp'], part)
        elif part != split and not calibration:
            continue
        for name in frame['cams'].values():
            image = record(data / name)
            if split == 'test':
                # Also catches renamed copies, symlinks and hard links.
                isolate('image', image, part)
        if part != split and not calibration:
            continue
        record(data / frame.get('calib', 'calib.json'))
        if calibration:
            left -= 1
            continue
        timestamps.append(frame['timestamp'])
        if scene:
            scenes.add(scene)
        if not evaluation['labels']:
            continue
        if a.task == 'det':
            record(data / frame['anns'])
        elif meta.get('occ_mode') == 'semantic':
            from custom_bev.taxonomy import label_path

            record(label_path(data, frame))
        else:
            record(data / frame['lidar'])
            if meta.get('occ_mode') == 'three' and frame.get('point_labels'):
                record(data / frame['point_labels'])
    if not timestamps or (
        split == 'test' and not any(f.get('split', 'train') == 'train' for f in frames)
    ):
        raise ValueError('Missing evaluation frames or train split for test isolation')
    # frames.json binds the filenames and their order. Keep local paths out of the content hash.
    return dict(
        data=str(data),
        study=str(study),
        timestamps=timestamps,
        scenes=len(scenes),
        files_sha256=_hash(list(files.values())),
        checkpoint_sha256=cfg['checkpoint_sha256'],
        frames_sha256=cfg['frames_sha256'],
    )


def bind_score(root, mode, result, inputs, evaluation, limits, sources, performance):
    """Seal the final score after validation. Bind only timings available for this mode."""
    task = inputs['task']
    model = root / mode / task
    raw = (model / 'manifest.json').read_bytes()
    manifest = json.loads(raw)
    meta = load(model / 'model.json')
    onnx = str((onnx_dir(root, task, mode) / 'model.onnx').relative_to(root))
    required = {str(p.relative_to(root)) for p in engine_files(root, task, mode)}
    if (
        mode not in inputs['modes']
        or manifest['mode'] != mode
        or not manifest['task'] == meta['task'] == task
        or not manifest['epoch'] == meta['epoch'] == result['epoch']
        or not manifest['onnx'] == onnx == result['onnx']
        or manifest['weights'] != result['weights']
        or set(manifest['sha256']) != required
        or result['engine_bytes'] != (model / 'model.engine').stat().st_size
        or sources['timestamps'] != result['timestamps']
        or result['frames'] != len(sources['timestamps'])
        or evaluation.get('scenes', sources['scenes']) != sources['scenes']
        or any(inputs[k] != sources[k] for k in ('frames_sha256', 'checkpoint_sha256'))
    ):
        raise ValueError('Mismatched model or dataset evidence')
    verify_files(root, manifest['sha256'])
    evidence = dict(
        sources=sources,
        manifest_sha256=hashlib.sha256(raw).hexdigest(),
        engine_sha256=manifest['sha256'][str(Path(mode) / task / 'model.engine')],
        onnx_sha256=manifest['sha256'][onnx],
    )
    evidence['sha256'] = _hash(
        [evidence, inputs, evaluation, limits, performance['pth'], performance[mode], result]
    )
    result['evidence'] = evidence
    return result


def verify_score(root, mode, report, sources=None):
    """Recheck saved evidence. A resumed search may reuse its freshly checked dataset."""
    task = report['task']
    score = report['results'].get(mode, {})
    if task not in ('det', 'occ') or mode not in MODES or not score.get('evidence'):
        raise ValueError('Missing model evidence. Run verify-release before packaging.')
    if score != load(root / mode / task / 'alignment.json'):
        raise ValueError('Alignment and comparison evidence disagree')
    cfg, evaluation = report['inputs'], report['evaluation']
    if (
        cfg['task'] != task
        or (root / 'run.json').exists()
        and load(root / 'run.json')['config'] != cfg
        or (root / 'evaluation.json').exists()
        and load(root / 'evaluation.json') != evaluation
    ):
        raise ValueError('Mismatched run configuration evidence')
    candidate = dict(score)
    expected = candidate.pop('evidence')
    if sources is None:
        paths = expected['sources']
        args = SimpleNamespace(
            out=root,
            mode=mode,
            task=task,
            weights=cfg['weights'],
            data=Path(paths['data']),
            study=Path(paths['study']),
        )
        sources = source_inputs(args, cfg, evaluation)
    bind_score(
        root, mode, candidate, cfg, evaluation, report['limits'], sources, report['performance']
    )
    if candidate['evidence'] != expected:
        raise ValueError('Score evidence changed. Run verify-release again.')
    return score
