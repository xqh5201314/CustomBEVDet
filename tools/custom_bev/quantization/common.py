"""Shared, runtime-independent contract for calibration and model selection."""

import hashlib
import json
import re
from pathlib import Path

MODES = ('fp32', 'fp16', 'int8_entropy', 'int8_minmax', 'int8_qdq')
INDEX = ('ranks_depth', 'ranks_feat', 'ranks_bev', 'interval_starts', 'interval_lengths')


def load(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def calibration_rows(data, limit):
    frames = load(data / 'frames.json')
    train = [f for f in frames if f.get('split', 'train') == 'train']
    if limit < 1 or not train:
        raise ValueError('Need positive calibration count and a train split')
    selected = train[:limit]
    times = [f['timestamp'] for f in selected]
    if len(set(times)) != len(times):
        raise ValueError('Duplicate calibration timestamp')
    others = [f for f in frames if f.get('split', 'train') != 'train']
    scenes = {f.get('scene') for f in selected if f.get('scene')}
    if scenes.intersection(f.get('scene') for f in others):
        raise ValueError('Calibration/holdout overlap in scene')

    def paths(f):
        return {(data / s).resolve() for s in f['cams'].values()}

    held_out = {p for f in others for p in paths(f)}
    if set(times).intersection(f['timestamp'] for f in others) or any(
        paths(f) & held_out for f in selected
    ):
        raise ValueError('Calibration/holdout overlap in timestamp or image')
    return selected


def input_manifest(directory, rows):
    # Hash the actual model inputs, including dynamic per-frame geometry.
    records = []
    for i, frame in enumerate(rows):
        p = directory / str(i)
        if int((p / 'timestamp.txt').read_text()) != frame['timestamp']:
            raise ValueError('Calibration order mismatch')
        files = ['img.f32'] + [k + '.i32' for k in INDEX]
        sizes = [(p / f).stat().st_size for f in files]
        if (
            not all(s > 0 and s % 4 == 0 for s in sizes)
            or len(set(sizes[1:4])) != 1
            or sizes[4] != sizes[5]
        ):
            raise ValueError('Malformed calibration geometry')
        records.append(
            dict(
                timestamp=frame['timestamp'],
                points=sizes[1] // 4,
                cells=sizes[4] // 4,
                sha256={f: digest(p / f) for f in files},
            )
        )
    save(directory / 'manifest.json', records)
    return records


def feed(directory, index, meta):
    import numpy as np

    p = directory / str(index)
    x = {k: np.fromfile(str(p / (k + '.i32')), np.int32) for k in INDEX}
    x['img'] = np.fromfile(str(p / 'img.f32'), np.float32).reshape(
        len(meta['cameras']), 3, *meta['input_size']
    )
    rd, rf, rb, starts, lengths = [x[k] for k in INDEX]
    if (
        not len(rd)
        or len(rd) != len(rf)
        or len(rd) != len(rb)
        or not np.array_equal(starts, np.r_[0, np.flatnonzero(np.diff(rb)) + 1])
        or not np.array_equal(lengths, np.diff(np.r_[starts, len(rb)]))
        or np.any(rb[1:] < rb[:-1])
        or not np.isfinite(x['img']).all()
    ):
        raise ValueError('Bad calibration inputs')
    pixels = (meta['input_size'][0] // 16) * (meta['input_size'][1] // 16)
    for arr, bound in zip(
        (rd, rf, rb),
        (
            pixels * len(meta['cameras']) * meta['bins'],
            pixels * len(meta['cameras']),
            meta['dims'][0] * meta['dims'][1],
        ),
    ):
        if arr.min() < 0 or arr.max() >= bound:
            raise ValueError('Out of range pool index')
    return x


def protected(name):
    # Conservative policy. Model changes fail closed to higher precision.
    if name.startswith('img_backbone.layer'):
        return False
    if name.startswith('bev_encoder.stages.'):
        return 'downsample' in name or name == 'bev_encoder.stages.0.0.conv1'
    return True


def policy(rows, top, protect='', scope='backbones'):
    if top < 0 or scope not in ('backbones', 'image', 'all'):
        raise ValueError('Bad protection policy')
    extra = re.compile(protect) if protect else None
    if extra and not any(extra.search(r['name']) for r in rows):
        raise ValueError('No layer matches --protect')
    active, skipped = [], {}
    for r in sorted(rows, key=lambda item: (-item['relative_l2'], item['name'])):
        name = r['name']
        if extra and extra.search(name):
            skipped[name] = 'manual'
        elif scope != 'all' and (
            protected(name) or (scope == 'image' and not name.startswith('img_backbone.'))
        ):
            skipped[name] = 'default'
        else:
            active.append(name)
    if len(active) <= top:
        raise ValueError('Policy leaves no INT8 convolutions')
    skipped.update({k: 'sensitivity' for k in active[:top]})
    return dict(quantize=active[top:], protect=skipped, scope=scope, protect_top=top)


def stats(samples):
    values = sorted(float(x) for x in samples)
    if not values or not all(0 < x < float('inf') for x in values):
        raise ValueError('Invalid latency samples')
    n = len(values)
    mean = sum(values) / n
    return dict(
        samples=n,
        mean_ms=mean,
        p50_ms=(values[(n - 1) // 2] + values[n // 2]) / 2,
        p95_ms=values[(95 * n + 99) // 100 - 1],
        fps=1000 / mean,
    )


def cache_path(root, task, mode):
    folder = root / 'cache'
    folder.mkdir(exist_ok=True)
    sources = [
        'fp32/' + task + '/model.onnx',
        'calib/manifest.json',
        'policy.json',
        'libcustom_pool.so',
        'build_engine',
    ]
    h = hashlib.sha256()
    for name in sources:
        h.update(digest(root / name).encode())
    return folder / (mode + '-' + h.hexdigest() + '.calib')
