"""Build training curves and a linked frame/epoch review from --record-val runs."""
import argparse
import base64
import json
import zlib
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from .dataset import LidarFrameDataset, manifest
from .views import view_options
from .detection_metrics import ground_truth, score_records, summary as score_summary
from .evaluate import match
from .strategy import selection_label
from .geometry import read_box, read_json, write_json
from .occ_metrics import confusion


def read_run(root, task, subdir=""):
    directory = root / task / subdir
    settings = read_json(directory / 'settings.json')
    history = read_json(directory / 'history.json')
    extension = '.json' if task == 'det' else '.npz'
    if not history or any('metrics' not in r or not
                          (directory / 'epochs' / (f"{r['epoch']:03d}" + extension)).is_file()
                          for r in history):
        raise ValueError(f'{task}: provide a complete run with --record-val enabled')
    if [r['epoch'] for r in history] != list(range(1, len(history) + 1)):
        raise ValueError(f'{task}: history must start at epoch 1 and have no gaps')
    if len(history) != settings['config']['epochs']:
        raise ValueError(f'{task}: training is still in progress')
    return settings, history


def best(rows):
    if 'best_epoch' in rows[-1]:
        return next(row for row in rows if row['epoch'] == rows[-1]['best_epoch'])
    if rows[-1].get('metrics', {}).get('miou') is not None:
        return max(rows, key=lambda r: (r['metrics']['miou'], r['epoch']))
    return min(rows, key=lambda r: r['val']['loss'])


def font_setup():
    # WSL can use the installed Windows fonts without copying system files.
    for name in ('msyh', 'msyhbd'):
        path = Path('/mnt/c/Windows/Fonts') / (name + '.ttc')
        if path.exists():
            font_manager.fontManager.addfont(str(path))
    plt.rcParams.update({'font.family': ['Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans'],
                         'axes.unicode_minus': False, 'font.size': 11,
                         'text.color': '#152D42', 'axes.labelcolor': '#52677B',
                         'xtick.color': '#52677B', 'ytick.color': '#52677B'})


def curves(root, histories, count):
    font_setup()
    three = 'miou' in histories[1][0]['metrics']
    only = not histories[0]
    occ_name = '三分类 OCC' if three else '二值 OCC'
    fig, axes = plt.subplots(2, 1 if only else 2, figsize=(10 if only else 14, 8.4), squeeze=False)
    fig.subplots_adjust(left=.102 if only else .064, right=.969, top=.816, bottom=.135, hspace=.59, wspace=.21)
    fig.text(.044, .927, ('' if only else 'BEV 检测与') + occ_name + ' 的训练表现', size=21, weight='bold')
    choice = '，'.join(task + ' ' + selection_label(rows)
                       for task, rows in zip(('检测', 'OCC'), histories) if rows)
    fig.text(.045, .875, f'按场景划分    /    {count[0]} 帧训练    {count[1]} 帧验证'
             f'      ·      {choice}，虚线标出选中轮次', color='#52677B', size=12)
    blue, amber, teal, purple = '#2768C9', '#D46925', '#008874', '#8950B6'
    for col, (title, rows) in enumerate(zip(('BEV 检测', occ_name), histories)):
        if not rows:
            continue
        column = axes[:, 0 if only else col]
        xp = [r['epoch'] for r in rows]
        chosen = best(rows)
        epoch = chosen['epoch']
        ticks = sorted(set([1, xp[-1]] + list(range(2, xp[-1], max(1, len(xp) // 7)))))
        for ax in column:
            ax.spines[['top', 'right', 'left']].set_visible(False)
            ax.spines['bottom'].set_color('#CAD5E0')
            ax.set_axisbelow(True)
            ax.grid(axis='y', color='#E3EAF1')
            ax.tick_params(length=0, pad=7, labelsize=10)
            ax.set_xticks(ticks)
            ax.set_xlim(.7, xp[-1] + .3)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.axvline(epoch, ls=(0, (3, 3)), lw=1.3, c='#8292A4')
        top, bottom = column
        # Validation has no depth labels. Compare task losses and show weighted CE separately.
        depth = [r['train'].get('loss_depth', 0.) for r in rows]
        task_loss = [r['train']['loss'] - d for r, d in zip(rows, depth)]
        top.plot(xp, task_loss, 'o-', color=blue, label='训练主任务', lw=2.2, ms=4.3)
        top.plot(xp, [r['val']['loss'] for r in rows], 'o-', color=amber,
                 label='验证主任务', lw=2.2, ms=4.3)
        if any('loss_depth' in r['train'] for r in rows):
            top.plot(xp, [r['train'].get('loss_depth', np.nan) for r in rows], 'o--',
                     color=teal, label='训练深度（加权）', lw=1.7, ms=3.7)
        val = chosen['val']['loss']
        top.scatter(epoch, val, color=amber, edgecolor='white', s=90, zorder=4, linewidths=1.5)
        top.set_title(f'{title}   /   损失', loc='left', pad=13, size=14, weight='bold')
        top.set_title(f'第 {epoch} 轮    验证损失  {val:.3f}', loc='right', pad=13, size=11, color=amber)
        top.margins(y=.19)
        top.legend(loc='upper right', frameon=True, framealpha=1, edgecolor='none',
                   ncol=3, fontsize=9)
        measures = ([('precision', '精确率', purple), ('recall', '召回率', teal)] if col == 0
                    else [('occupied_iou', '占用 IoU', teal)])
        if col == 1 and three:
            measures = [('miou', '三类 mIoU', blue), ('ground_iou', '地面 IoU', teal),
                        ('obstacle_iou', '障碍物 IoU', amber)]
        for key, label, color in measures:
            yy = [r['metrics'][key] for r in rows]
            bottom.plot(xp, yy, 'o-', color=color, lw=2.2, ms=4.3, label=label)
            if yy[epoch - 1] is not None:
                bottom.scatter(epoch, yy[epoch - 1], color=color, s=78, edgecolor='white', zorder=4)
        bottom.set_ylim(bottom=0, top=max(.01, bottom.get_ylim()[1] * 1.20))
        bottom.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        bottom.set_title('验证集   /   ' + ('同类目标中心匹配' if not col else '已观测体素占用'),
                         loc='left', pad=12, size=14, weight='bold')
        bottom.legend(loc='upper right', ncol=len(measures), frameon=False, fontsize=10)
        bottom.set_xlabel('训练轮次', labelpad=4)
    note = '' if only else '检测按同类目标的 XY 中心距离 ≤ 2 m 一对一匹配。'
    note += '三类 mIoU 包含空闲、地面、障碍物。' if three else '二值 OCC 阈值为 0.5。'
    fig.text(.044, .027, note + '仅统计当前帧激光观测到的三维体素。', size=10, color='#52677B')
    fig.savefig(str(root / 'training.png'), dpi=145, facecolor='white')
    plt.close(fig)


def xy_boxes(boxes, hits=()):
    # Only the drawing is rounded. Match first using full precision.
    return [[round(float(row[i]), 2) if np.isfinite(row[i]) else None
             for i in (0, 1, 3, 4, 6)] + [int(j in hits)] for j, row in enumerate(boxes)]


def pack(mask):
    return base64.b64encode(np.packbits(mask).tobytes()).decode('ascii')


def snapshot_data(root, data, settings, histories, rescore=False):
    occ_cfg = settings[1]['config']
    three = occ_cfg.get('occ_mode') == 'three'
    if histories[0]:
        det_cfg = settings[0]['config']
        # The detection overlay is planar. Only OCC uses the vertical extents.
        if (det_cfg['bev_step'] != occ_cfg['bev_step'] or
                any(det_cfg['pc_range'][i] != occ_cfg['pc_range'][i] for i in (0, 1, 3, 4))):
            raise ValueError('Both experiments must share the XY grid')
        if view_options(det_cfg) != view_options(occ_cfg):
            raise ValueError('Both experiments must share the supervision cameras')
        ds = LidarFrameDataset(data, 'val', det_cfg['classes'], det_cfg['input_size'],
                               det_cfg['pc_range'], single_class=det_cfg['single_class'],
                               cameras=settings[0]['cameras'], max_objs=det_cfg['max_objs'],
                               **view_options(det_cfg))
        items = [(f, xy_boxes(gt)) for f, _, gt, _ in ds.records]
    else:
        items = [(f, []) for f in manifest(data) if f.get('split') == 'val']
    frames = [dict(stamp=str(f['timestamp']), scene=f.get('scene', ''), gt=gt, det=[], occ=[])
              for f, gt in items]
    if not frames:
        raise ValueError('No validation frames')
    if rescore and histories[0]:
        truth = list(ground_truth(data, 'val', view_options(det_cfg)['supervision_cameras']))
    for row in histories[0]:
        epoch = row['epoch']
        pred = read_json(root / 'det' / 'epochs' / f'{epoch:03d}.json')
        if len(pred) != len(frames):
            raise ValueError(f'Incomplete detection epoch {epoch}')
        totals = Counter()
        for item, record, prediction in zip(frames, ds.records, pred):
            frame, _, gt, labels = record
            if (item['stamp'] != str(prediction['timestamp']) or
                    frame.get('scene') != prediction.get('scene')):
                raise ValueError('Detection frames are out of order')
            objs = prediction['objects']
            boxes = np.array([read_box(o) for o in objs], np.float32).reshape(-1, 9)
            scores = np.array([o['score'] for o in objs], np.float32)
            classes = np.array([ds.CLASSES.index(o['category']) for o in objs])
            pairs = []
            totals.update(match(gt, labels, boxes, classes, scores, pairs=pairs))
            item['det'].append(xy_boxes(boxes, set(p[0] for p in pairs)))
        if any(totals[k] != row['metrics'][k] for k in ('gt', 'predicted', 'matches')):
            raise ValueError(f'Detection statistics differ at epoch {epoch}')
        if rescore:
            scores = score_records(truth, pred, ds.CLASSES, ds.pc_range, ds.single_class)
            row['metrics'].update(score_summary(scores))
    volume = bytearray()
    for row in histories[1]:
        epoch = row['epoch']
        with np.load(str(root / 'occ' / 'epochs' / f'{epoch:03d}.npz')) as a:
            target, pred = a['target'], a['pred']
            if list(map(str, a['timestamp'])) != [f['stamp'] for f in frames]:
                raise ValueError('OCC frames are out of order')
        if target.shape != pred.shape or not np.array_equal(target == 255, pred == 255):
            raise ValueError('Mismatched occupancy supervision and prediction masks')
        # Bitplanes in [field,frame,z,y,x] order: known, then reference and
        # each prediction. Three-class mode stores a second plane for obstacles.
        if three and confusion(target, pred, 3).tolist() != row['metrics']['confusion_matrix']:
            raise ValueError(f'OCC class counts differ at epoch {epoch}')
        gt_hit = (target == 1) | (target == 2)
        pred_hit = (pred == 1) | (pred == 2)
        if epoch == 1:
            original = target
            volume.extend(np.packbits(target != 255, axis=-1).tobytes())
            volume.extend(np.packbits(gt_hit, axis=-1).tobytes())
            if three:
                volume.extend(np.packbits(target == 2, axis=-1).tobytes())
        elif not np.array_equal(original, target):
            raise ValueError('LiDAR supervision changed between epochs')
        volume.extend(np.packbits(pred_hit, axis=-1).tobytes())
        if three:
            volume.extend(np.packbits(pred == 2, axis=-1).tobytes())
        tp = (gt_hit & pred_hit).sum(axis=(1, 2, 3))
        union = (gt_hit | pred_hit).sum(axis=(1, 2, 3))
        if not np.isclose(tp.sum() / max(1, union.sum()), row['metrics']['occupied_iou']):
            raise ValueError(f'OCC statistics differ at epoch {epoch}')
        for i, item in enumerate(frames):
            if epoch == 1:
                item['surface'] = pack(gt_hit[i].any(0))
                item['known'] = pack((target[i] != 255).any(0))
                if three:
                    item['obstacle'] = pack((target[i] == 2).any(0))
            result = [pack(pred_hit[i].any(0)), int(tp[i]), int(union[i])]
            if three:
                result.append(pack((pred[i] == 2).any(0)))
            item['occ'].append(result)
    return dict(frames=frames, three=three, size=list(pred.shape[-2:]), bounds=occ_cfg['pc_range'],
                nz=pred.shape[1], volume=base64.b64encode(zlib.compress(volume, 9)).decode('ascii'),
                det=[r['metrics'] for r in histories[0]], occ=[r['metrics'] for r in histories[1]],
                best=[best(h)['epoch'] if h else 0 for h in histories],
                selection=[selection_label(h) if h else '' for h in histories],
                score=det_cfg['score_threshold'] if histories[0] else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('work_dirs/study'))
    p.add_argument('--data', type=Path, default=Path('data/mini'))
    p.add_argument('--output', type=Path, help='write report separately from the input runs')
    p.add_argument('--occ-only', action='store_true', help='only require ROOT/occ, without detection labels')
    p.add_argument('--rescore', action='store_true', help='recompute detection scores from saved JSON')
    args = p.parse_args()
    root = args.root
    if args.occ_only and args.rescore:
        p.error('--rescore is for detection')
    runs = {'occ': read_run(root, 'occ')}
    if runs['occ'][0]['config'].get('occ_mode') == 'semantic':
        from .semantic_report import semantic_report
        if not args.occ_only:
            p.error('Use --occ-only for the semantic OCC viewer')
        return semantic_report(args, *runs['occ'], best, font_setup)
    tasks = ('occ',) if args.occ_only else ('det', 'occ')
    if not args.occ_only:
        runs['det'] = read_run(root, 'det')
    settings, histories = zip(runs.get('det', (None, [])), runs['occ'])
    if not args.occ_only and settings[0]['val']['frames'] != settings[1]['val']['frames']:
        raise ValueError('Different validation splits')
    counts = [settings[1][s]['frames'] for s in ('train', 'val')]
    report = snapshot_data(root, args.data, settings, histories, args.rescore)
    root = args.output or root
    root.mkdir(parents=True, exist_ok=True)
    curves(root, histories, counts)
    write_json(root / 'epoch_metrics.json', {t: [dict(epoch=row['epoch'], **row['metrics'])
                                               for row in rows]
                                             for t, (_, rows) in runs.items()})
    summary = {t: dict(best=best(h), last=h[-1]) for t, (_, h) in runs.items()}
    write_json(root / 'summary.json', summary)
    payload = json.dumps(report, allow_nan=False, ensure_ascii=False, separators=(',', ':'))
    template = Path(__file__).with_name('review.html').read_text(encoding='utf8')
    html = template.replace('REPORT_DATA', payload.replace('<', r'\u003c'))
    (root / 'bev-occ-review.html').write_text(html, encoding='utf8')
    shell = Path(__file__).with_name('standalone.html').read_text(encoding='utf8')
    name = '三分类 OCC' if report['three'] else '二值 OCC'
    title = ('' if args.occ_only else 'BEV 检测与') + name
    desc = 'OCC 默认显示' + report['selection'][1] + '的一轮。'
    if report['three']:
        val = settings[1]['val']
        desc += f"验证标签来自 {val.get('geometry_frames', 0)} 帧几何伪标签和 {val.get('point_label_frames', 0)} 帧逐点标签。"
    shell = shell.replace('REPORT_TITLE', title).replace('REPORT_DESC', desc)
    previews = []
    for task in tasks:
        file = args.root / task / ('eval.jpg' if task == 'det' else 'eval.png')
        if file.is_file():
            mime = 'jpeg' if task == 'det' else 'png'
            src = base64.b64encode(file.read_bytes()).decode('ascii')
            previews.append(f'<img src="data:image/{mime};base64,{src}" alt="{task} 单独评估预览">')
    shell = shell.replace('EVAL_IMAGES', ''.join(previews))
    (root / 'index.html').write_text(shell.replace('REVIEW_FRAGMENT', html), encoding='utf8')
    print('Training curves, snapshots and validation summary:', root)


if __name__ == '__main__':
    main()
