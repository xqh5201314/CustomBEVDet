"""Semantic OCC visualizations with consistent class colors, IDs and visibility masks."""

import base64
import json
from pathlib import Path
import zlib

import cv2
import numpy as np

from .geometry import read_json, write_json
from .occ_metrics import confusion, occ_summary
from .strategy import selection_label
from .taxonomy import PALETTE, SEMANTIC_CLASSES, UNKNOWN, label_path

LABELS = (
    '其他',
    '隔离栏',
    '自行车',
    '公交车',
    '汽车',
    '工程车',
    '摩托车',
    '行人',
    '锥桶',
    '拖车',
    '卡车',
    '可行驶路面',
    '其他平面',
    '人行道',
    '地形',
    '人造物',
    '植被',
    '空闲',
)
# When projecting along Z, show objects in preference to road and empty space.
PRIORITY = [3] + [4] * 10 + [2] * 4 + [3, 3, 1]


def project_labels(grid):
    rank = np.zeros(256, np.uint8)
    rank[:18] = PRIORITY
    z = rank[grid].argmax(0)
    return np.take_along_axis(grid, z[None], axis=0)[0]


def draw_semantic(path, layers):
    from .preview import put

    colors = np.full((256, 3), (26, 19, 13), 'u1')
    colors[:18] = PALETTE[:, ::-1]
    h, w = layers[0][0].shape[-2:]
    side = max(552, 860 // len(layers))
    height = int(side * h / w)
    canvas = np.full((height + 206, side * len(layers) + 16, 3), (31, 24, 17), 'u1')
    for i, (grid, title) in enumerate(layers):
        x = i * side + 12
        put(canvas, title, (x, 30), scale=0.62)
        img = colors[project_labels(grid)[::-1]]
        canvas[48 : 48 + height, x : x + side - 8] = cv2.resize(
            img, (side - 8, height), interpolation=cv2.INTER_NEAREST
        )
    for i, name in enumerate(SEMANTIC_CLASSES):
        x = 16 + i % 3 * (canvas.shape[1] // 3)
        y = height + 68 + i // 3 * 24
        cv2.rectangle(canvas, (x, y - 10), (x + 12, y + 2), tuple(map(int, colors[i])), -1)
        put(canvas, f'{i:02d}  {name}', (x + 20, y), scale=0.44)
    if not cv2.imwrite(str(path), canvas):
        raise IOError(f'Failed to write {path}')


def curves(path, rows, font_setup):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter, MaxNLocator

    font_setup()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.7))
    fig.subplots_adjust(left=0.066, right=0.97, top=0.757, bottom=0.17, wspace=0.20)
    fig.text(0.055, 0.88, '18 类语义 OCC    /    逐轮验证', fontsize=19, weight='bold')
    xp = [r['epoch'] for r in rows]
    for ax in axes:
        ax.grid(axis='y', color='#e3eaf1')
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.set_xlabel('训练轮次')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
    for key, name, color in [('train', '训练 OCC', '#2565c5'), ('val', '验证 OCC', '#c65b24')]:
        axes[0].plot(xp, [r[key]['loss_occ'] for r in rows], '.-', label=name, color=color)
    for key, name, color in [
        ('miou', '语义 mIoU', '#008675'),
        ('occupied_iou', '合并占用 IoU', '#774ba5'),
    ]:
        axes[1].plot(xp, [r['metrics'][key] for r in rows], '.-', label=name, color=color)
    for ax in axes:
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1), ncol=2, frameon=False)
        ax.set_ylim(bottom=0)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    fig.savefig(str(path), dpi=135)
    plt.close(fig)


def semantic_report(args, settings, rows, best, font_setup):
    cfg = settings['config']
    dest = args.output or args.root
    dest.mkdir(exist_ok=True, parents=True)
    frames = [f for f in read_json(args.data / 'frames.json') if f.get('split') == 'val']
    if not frames:
        raise ValueError('No validation frames')
    archive = bytearray()
    metrics = []
    for r in rows:
        epoch = r['epoch']
        with np.load(str(args.root / 'occ' / 'epochs' / f'{epoch:03d}.npz')) as z:
            target, pred = z['target'], z['pred']
            if z['timestamp'].tolist() != [f['timestamp'] for f in frames]:
                raise ValueError('Validation frame order changed')
        if not np.array_equal(pred == UNKNOWN, target == UNKNOWN):
            raise ValueError('Mismatched masks')
        check = occ_summary(confusion(target, pred, len(SEMANTIC_CLASSES)))
        if check != r['metrics']:
            raise ValueError(f'Inconsistent semantic scores at epoch {epoch}')
        if epoch == 1:
            reference = target
            source = []
            for frame, truth in zip(frames, target):
                with np.load(str(label_path(args.data, frame))) as z:
                    m = cfg['occ_mask']
                    known = z['source'] > 0 if m == 'all' else z['mask_' + m]
                    if not np.array_equal(truth, np.where(known, z['semantics'], UNKNOWN)):
                        raise ValueError('Saved targets differ from dataset')
                    source.append(z['source'])
            archive.extend(np.stack(source).tobytes())
            archive.extend(target.tobytes())
        elif not np.array_equal(target, reference):
            raise ValueError('Validation labels changed across epochs')
        archive.extend(pred.tobytes())
        metrics.append(dict(epoch=epoch, **check))
    chosen = best(rows)
    curves(dest / 'training.png', rows, font_setup)
    write_json(dest / 'summary.json', dict(occ=dict(best=chosen, last=rows[-1])))
    write_json(dest / 'epoch_metrics.json', dict(occ=metrics))
    data = dict(
        names=LABELS,
        keys=SEMANTIC_CLASSES,
        palette=PALETTE.tolist(),
        rank=PRIORITY,
        frames=[str(f.get('scene', '')) + ' / ' + str(f['timestamp']) for f in frames],
        shape=target.shape,
        bounds=cfg['pc_range'],
        best=chosen['epoch'],
        selection=selection_label(rows),
        mask=cfg['occ_mask'],
        scores=metrics,
        volume=base64.b64encode(zlib.compress(archive, 4)).decode('ascii'),
    )
    page = Path(__file__).with_name('semantic_review.html').read_text(encoding='utf8')
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    page = page.replace('REPORT_DATA', payload.replace('<', r'\u003c'))
    page = page.replace(
        'CURVES_PNG', base64.b64encode((dest / 'training.png').read_bytes()).decode('ascii')
    )
    (dest / 'index.html').write_text(page, encoding='utf8')
    print('Semantic OCC report:', dest / 'index.html')
