"""Self-contained comparison of matched validation frames in the BEV grid."""
import argparse
import json
import math
from pathlib import Path

from ..detection_metrics import index_frames
from ..geometry import grid_annotations, manifest, read_json, write_json
from . import CLASSES, WEIGHTS


def compact(items, protocol):
    packed = []
    for o in items:
        if o.get('score', 1.) < .05:
            continue
        xyz = o['translation']
        xy = xyz[:2]
        radius = protocol['class_radius_m'].get(o['category'])
        limits = protocol['pc_range']
        if radius is not None and math.hypot(*xy) >= radius:
            continue
        if any(xyz[j] < limits[j] or xyz[j] >= limits[j+3] for j in range(3)):
            continue
        length, width = o['size'][:2]
        values = [*xy, length, width, o.get('yaw'), *(o.get('velocity') or [0., 0.])]
        packed.append([CLASSES.index(o['category']), o.get('score', 1.), o.get('track_id'),
                       *[round(v, 4) if v is not None else None for v in values]])
    return packed


def build(data, runs, output, preview_index=None):
    frames = sorted([f for f in manifest(data) if f.get('split') == 'val'],
                    key=lambda f: (f.get('scene') or '', f['timestamp']))
    keys = [(f.get('scene'), f['timestamp']) for f in frames]
    scores, models = {}, {}
    reference = None
    for v in ('v1_h1', *WEIGHTS):
        root = runs / v / 'train'
        if not (root / 'run.json').exists():
            continue
        run = read_json(root / 'run.json')
        expected = 'v1_h1' if run.get('history_len') == 1 else run['version']
        if expected != v or run['limit'] or 'best_epoch' not in run:
            raise ValueError(f'{v}: expected a completed, full validation run')
        scores[v], models[v] = [], []
        for phase in ('baseline', f"epoch_{run['best_epoch']}"):
            path = root / phase
            report = read_json(path / 'nuscenes_metrics.json')
            protocol = dict(report['protocol'])
            temporal = protocol.pop('temporal_frames')
            signature = (protocol, report['gt'])
            if reference is None:
                reference = signature
            if signature != reference:
                raise ValueError('Inconsistent evaluation protocol or GT count')
            pred = index_frames(read_json(path / 'predictions.json'))
            if pred.keys() != set(keys):
                raise ValueError(f'{path}: validation frames differ')
            models[v].append([compact(pred[key], protocol) for key in keys])
            scores[v].append(dict(phase=phase, temporal=temporal, mAP=report['mAP'], NDS=report['NDS'],
                                  ap={c: report['per_class'][c]['AP_mean']
                                      for c in report['protocol']['classes']}))
    if not scores:
        raise ValueError(f'No training results in {runs}')
    summary = dict(frames=len(keys), gt=reference[1], protocol=reference[0], scores=scores)
    write_json(output / 'summary.json', summary)
    truth = [compact(grid_annotations(data, f), reference[0]) for f in frames]
    if sum(map(len, truth)) != summary['gt']:
        raise ValueError('Current validation annotations differ from the scored set')
    payload = dict(summary, classes=CLASSES, keys=keys, models=models, truth=truth)
    template = Path(__file__).with_name('report.html').read_text(encoding='utf-8')
    embedded = json.dumps(payload, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    (output / 'index.html').write_text(template.replace('__PAYLOAD__', embedded), encoding='utf-8')
    if preview_index is not None:
        from .preview import preview
        preview(payload, preview_index, output / 'preview.png')
    print(output / 'index.html')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data/mini_full_ego'))
    p.add_argument('--runs', type=Path, default=Path('work_dirs/sparse4d'))
    p.add_argument('--work-dir', type=Path, default=Path('build/sparse4d'))
    p.add_argument('--preview-index', type=int, help='Also render a PNG from this zero-based validation index')
    args = p.parse_args()
    build(args.data, args.runs, args.work_dir, args.preview_index)


if __name__ == '__main__':
    main()
