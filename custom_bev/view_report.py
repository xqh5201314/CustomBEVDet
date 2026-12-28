"""Validate paired front-view runs and render a self-contained, frame-aligned report."""
import argparse
import base64
import json
from pathlib import Path

import cv2
import mmcv
import numpy as np

from .detection_metrics import ground_truth, score_records
from .geometry import read_box, write_json
from .main import make_dataset
from .occ_metrics import confusion, occ_summary
from .report import best, read_run
from .resume import data_fingerprint


RIGS = ('mono', 'six')
METRICS = {'det': ('mAP', 'NDS'), 'occ': ('miou', 'obstacle_iou', 'ground_iou', 'free_iou')}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_pair(a, b):
    ignored = {'cameras', 'data_root', 'data_fingerprint'}
    diff = sorted(k for k in (set(a) | set(b)) - ignored if a.get(k) != b.get(k))
    require(not diff, f'Paired training settings differ: {diff}')
    require(a['cameras'] == ['CAM_FRONT'] and len(set(b['cameras'])) == 6
            and 'CAM_FRONT' in b['cameras'], 'Expected CAM_FRONT versus six views')
    require(a['supervision_cameras'] == ['CAM_FRONT'] and a['coordinate_frame'] == 'ego',
            'The paired study requires the same CAM_FRONT supervision in Ego')


def load_pair(root, data, task):
    runs = {}
    for rig in RIGS:
        settings, history = read_run(root, task, rig)
        config = settings['config']
        require(settings['cameras'] == config['cameras'] and config['task'] == task,
                f'{task}/{rig}: wrong cameras or task')
        cfg = mmcv.Config(config)
        train = make_dataset(cfg, data, 'train', cfg.cameras, training=True)
        val = make_dataset(cfg, data, 'val', cfg.cameras)
        require(data_fingerprint(train, val) == cfg.data_fingerprint,
                f'{task}/{rig}: data or calibration changed since training')
        require(len(train) == settings['train']['frames'] and len(val) == settings['val']['frames'],
                f'{task}/{rig}: frame count mismatch')
        keys = [(f.get('scene'), f['timestamp']) for f, *_ in val.records]
        runs[rig] = dict(config=config, history=history, keys=keys, train=len(train),
                         path=root / task / rig / 'epochs')
    check_pair(*(runs[r]['config'] for r in RIGS))
    require(runs['mono']['keys'] == runs['six']['keys'], 'Different validation frames')
    return runs, val


def verify_metrics(task, actual, expected):
    for key in METRICS[task]:
        a, b = actual[key], expected[key]
        require(a == b or (a is not None and b is not None and np.isclose(a, b, atol=1e-10, rtol=0)),
                f'{task}: recomputed {key} differs from history')


def detections(runs, data, epoch):
    cfg = runs['mono']['config']
    truth = list(ground_truth(data, 'val', cfg['supervision_cameras']))
    snapshots, scores = {}, {}
    for name, run in runs.items():
        records = json.loads((run['path'] / f'{epoch:03d}.json').read_text())
        require([(r.get('scene'), r['timestamp']) for r in records] == run['keys'],
                f'{name}: different detection frame order')
        score = score_records(truth, records, cfg['classes'], cfg['pc_range'], cfg['single_class'])
        verify_metrics('det', score, run['history'][epoch-1]['metrics'])
        snapshots[name], scores[name] = records, score
    return snapshots, scores


def occupancy(runs, epoch):
    cfg = runs['mono']['config']
    require(cfg['occ_mode'] == 'three', 'This comparison expects three-class OCC')
    target, output, scores = None, {}, {}
    for name, run in runs.items():
        with np.load(str(run['path'] / f'{epoch:03d}.npz'), allow_pickle=False) as snapshot:
            require(snapshot['timestamp'].tolist() == [stamp for _, stamp in run['keys']],
                    f'{name}: different OCC frame order')
            ref, pred = snapshot['target'], snapshot['pred']
        pc = cfg['pc_range']
        nx, ny = (round((pc[i+3] - pc[i]) / cfg['bev_step']) for i in (0, 1))
        require(ref.shape == (len(run['keys']), cfg['z_bins'], ny, nx), 'Wrong OCC tensor shape')
        require(target is None or np.array_equal(target, ref),
                'OCC ground truth or observed mask differs between rigs')
        require(pred.shape == ref.shape and np.array_equal(pred == 255, ref == 255),
                f'{name}: invalid OCC prediction mask')
        target, output[name] = ref, pred
        scores[name] = occ_summary(confusion(ref, pred, 3))
        verify_metrics('occ', scores[name], run['history'][epoch-1]['metrics'])
    return [target, output['mono'], output['six']], scores


def topdown(grid):
    """Forward at the top, left on the left. Obstacles have the highest priority."""
    labels = np.where(grid == 255, -1, grid.astype(np.int16)).max(axis=0)
    return labels[::-1, ::-1].T.astype('u1')


def png64(array):
    ok, encoded = cv2.imencode('.png', array)
    require(ok, 'Failed to encode occupancy preview')
    return base64.b64encode(encoded).decode('ascii')


def compact(box, category, score=1.):
    # JSON [x, y, l, w, yaw, category, confidence] in metres and radians.
    return [round(float(box[i]), 4) if np.isfinite(box[i]) else None for i in (0, 1, 3, 4, 6)] + [
        category, round(float(score), 5)]


def frame_data(ds, det, grids):
    frames = []
    for i, (frame, _, gt, labels) in enumerate(ds.records):
        boxes = [[compact(b, ds.CLASSES[c]) for b, c in zip(gt, labels)]]
        for name in RIGS:
            boxes.append([compact(read_box(o), o['category'], o['score'])
                          for o in det[name][i]['objects']])
        # Encode compact label maps losslessly. The browser palette is independent of PNG color.
        maps = [png64(topdown(grid[i])) for grid in grids]
        camera = ds.root / frame['cams']['CAM_FRONT']
        image = cv2.imread(str(camera), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        require(image is not None, f'Missing front image: {camera}')
        thumb = cv2.resize(image, (672, round(672 * image.shape[0] / image.shape[1])),
                           interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode('.jpg', thumb, [cv2.IMWRITE_JPEG_QUALITY, 82])
        require(ok, 'Failed to encode preview')
        frames.append(dict(stamp=str(frame['timestamp']), scene=frame.get('scene', ''),
                           front=base64.b64encode(encoded).decode('ascii'), boxes=boxes, occ=maps))
    return frames


def summarize(task, runs, scores, epoch):
    result = {}
    for rig, run in runs.items():
        rows = run['history']
        peak = best(rows)
        peak_by_metric = {}
        for key in METRICS[task]:
            valid = [r for r in rows if r['metrics'][key] is not None]
            if valid:
                item = max(valid, key=lambda r: r['metrics'][key])
                peak_by_metric[key] = dict(epoch=item['epoch'], value=item['metrics'][key])
        result[rig] = dict(
            peak_by_metric=peak_by_metric, cameras=run['config']['cameras'], fingerprint=run['config']['data_fingerprint'],
            train_frames=run['train'], val_frames=len(run['keys']), epoch=epoch,
            seconds=sum(r['seconds'] for r in rows), updates=rows[-1]['optimization']['updates'],
            skipped=sum(r['optimization']['skipped'] for r in rows),
            best_epoch=peak['epoch'], best_metrics=peak['metrics'], scores=scores[rig],
            curves={k: [r['metrics'][k] for r in rows] for k in METRICS[task]},
            losses={split: [r[split]['loss'] for r in rows] for split in ('train', 'val')})
    return result


def build(root, data, epoch=None):
    det, ds = load_pair(root, data, 'det')
    occ, _ = load_pair(root, data, 'occ')
    dcfg, ocfg = det['mono']['config'], occ['mono']['config']
    require(all(det[r]['config']['cameras'] == occ[r]['config']['cameras'] for r in RIGS),
            'Different camera order between tasks')
    require(det['mono']['keys'] == occ['mono']['keys'] and dcfg['epochs'] == ocfg['epochs'],
            'Both tasks must share the same ordered frames and epoch count')
    xy = [dcfg['pc_range'][i] for i in (0, 1, 3, 4)]
    require(xy == [ocfg['pc_range'][i] for i in (0, 1, 3, 4)] and
            dcfg['bev_step'] == ocfg['bev_step'], 'Different XY grids')
    if epoch is None:
        epoch = dcfg['epochs']
    require(1 <= epoch <= dcfg['epochs'], 'Epoch outside the recorded range')
    predictions, det_scores = detections(det, data, epoch)
    grids, occ_scores = occupancy(occ, epoch)
    summary = dict(epoch=epoch, epochs=dcfg['epochs'], xy=xy, step=dcfg['bev_step'],
                   seed=dcfg['seed'], supervision=dcfg['supervision_cameras'],
                   det=summarize('det', det, det_scores, epoch),
                   occ=summarize('occ', occ, occ_scores, epoch),
                   scenes=sorted({scene or '' for scene, _ in det['mono']['keys']}))
    frames = frame_data(ds, predictions, grids)
    return summary, frames


def curves(report, path):
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    font_path = Path('/mnt/c/Windows/Fonts/msyh.ttc')
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
    names = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ('Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei') if f in names), None)
    plt.rcParams.update({'font.family': font or 'DejaVu Sans', 'font.size': 11,
                         'axes.unicode_minus': False, 'text.color': '#183343'})
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.8))
    fig.subplots_adjust(top=.82, bottom=.09, left=.075, right=.97, wspace=.21, hspace=.52)
    fig.text(.035, .93, '前视验证集  /  逐轮精度' if font else 'Front-view validation by epoch',
             fontsize=20, weight='bold')
    labels = ('单目', '六相机') if font else ('CAM_FRONT', 'Six cameras')
    heads = [('det', 'mAP', 'BEV   mAP'), ('det', 'NDS', 'BEV   NDS'),
             ('occ', 'miou', 'OCC   mIoU'),
             ('occ', 'obstacle_iou', 'OCC   障碍物 IoU' if font else 'OCC   Obstacle IoU')]
    for ax, (task, key, title) in zip(axes.flat, heads):
        for i, rig in enumerate(RIGS):
            values = report[task][rig]['curves'][key]
            ax.plot(range(1, len(values) + 1), [np.nan if v is None else v for v in values],
                    ('o-', 's--')[i], color=('#066db5', '#bc5120')[i], lw=2.2,
                    ms=5.5, label=labels[i])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=2 if key == 'mAP' else 1))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
        ax.set_title(title, loc='left', size=14, weight='bold', pad=10)
        ax.set_ylim(bottom=0)
        ax.grid(axis='y', color='#dae3eb')
        ax.tick_params(length=0, pad=7, colors='#425b6b')
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), ncol=2, frameon=False,
               loc='upper right', bbox_to_anchor=(.98, .982))
    fig.savefig(str(path), dpi=144)
    plt.close(fig)


def render(out, report, frames):
    require(bool(frames), 'No validation frames')
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'comparison.json', report)
    curves(report, out / 'curves.png')
    # Use a frame with the median GT count, independent of either model's predictions.
    counts = [len(f['boxes'][0]) for f in frames]
    index = int(np.argmin(np.abs(counts - np.median(counts))))
    chart = base64.b64encode((out / 'curves.png').read_bytes()).decode('ascii')
    payload = json.dumps(dict(report=report, frames=frames, index=index),
                         ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    template = Path(__file__).with_name('view_report.html').read_text(encoding='utf-8')
    html = template.replace('CURVE_IMAGE', chart).replace('VIEW_REPORT_DATA', payload.replace('<', r'\u003c'))
    (out / 'index.html').write_text(html, encoding='utf-8')
    print(out / 'index.html')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('work_dirs/views404'))
    parser.add_argument('--data', type=Path, default=Path('data/mini_full_ego'))
    parser.add_argument('--out', type=Path, default=Path('build/views404'))
    parser.add_argument('--epoch', type=int, help='Use the same epoch for all four runs, default last')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    render(args.out, *build(args.root, args.data, args.epoch))


if __name__ == '__main__':
    main()
