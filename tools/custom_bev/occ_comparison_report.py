"""Offline curves and synchronized per-frame views for compare-occ."""
import base64
import json
from pathlib import Path

import cv2
import numpy as np

from custom_bev.geometry import read_json


NAMES = {'single': '全量单帧', 'dense': '全量多帧', 'old_single': '原单帧', 'old_dense': '原多帧'}
COLORS = {'single': '#2857ae', 'dense': '#008475'}
PALETTE = np.array([[12, 22, 37], [64, 83, 107], [63, 211, 148], [255, 148, 55]], np.uint8)


def png(view):
    ok, buf = cv2.imencode('.png', PALETTE[view][:, :, ::-1])
    if not ok:
        raise ValueError('Cannot encode BEV visualization')
    return base64.b64encode(buf).decode('ascii')


def curves(out, report):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import font_manager, pyplot as plt
    chinese = Path('/mnt/c/Windows/Fonts/msyh.ttc')
    if chinese.is_file():
        font_manager.fontManager.addfont(str(chinese))
        plt.rcParams.update({'font.family': font_manager.FontProperties(fname=str(chinese)).get_name()})
    zh = chinese.is_file()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.25), dpi=150, facecolor='#f6f8fb')
    fig.subplots_adjust(top=.76, bottom=.19, left=.055, right=.98, wspace=.24)
    n = len(report['frames'])
    title = '三分类 OCC  ·  验证集曲线' if zh else 'Three-class OCC  /  Validation'
    fig.text(.052, .90, title, fontsize=15, weight='bold', color='#152d42')
    fig.text(.054, .83, f'{n} 帧单帧几何标签    圆点标记按 mIoU 选择的轮次'
             if zh else f'{n} frames, single-scan targets. Dots mark selection by mIoU.', color='#52677b')
    metrics = [('miou', 'mIoU'), ('ground_iou', '地面 IoU' if zh else 'Ground IoU'),
               ('obstacle_iou', '障碍物 IoU' if zh else 'Obstacle IoU')]
    for ax, (key, label) in zip(axes, metrics):
        for name, color in COLORS.items():
            run = report['runs'][name]
            values = [100 * h['metrics'][key] for h in run['history']]
            ax.plot(range(1, len(values) + 1), values, lw=2, color=color, label=NAMES[name] if zh else name)
            e = run['epoch']
            ax.scatter(e, values[e - 1], s=60, edgecolor='white', zorder=3, color=color)
        ax.set_title(label + '  (%)', loc='left', fontsize=11, color='#152d42')
        ax.set_xlabel('训练轮次' if zh else 'Epoch', color='#52677b')
        ax.set_xticks(sorted({1, len(values), *range(2, len(values), max(1, len(values)//6))}))
        ax.grid(axis='y', color='#dae2eb', lw=.8)
        ax.tick_params(length=0, pad=5, labelsize=9, colors='#52677b')
        ax.margins(y=.15)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper right', ncol=2,
               bbox_to_anchor=(.982, .96), frameon=False)
    fig.savefig(str(out / 'curves.png'), facecolor=fig.get_facecolor())
    plt.close(fig)


def render(out):
    report = read_json(out / 'comparison.json')
    curves(out, report)
    report['curve'] = base64.b64encode((out / 'curves.png').read_bytes()).decode('ascii')
    with np.load(str(out / 'bev.npz')) as views:
        report['views'] = {key: [png(x) for x in views[key]] for key in views.files}
    template = Path(__file__).with_name('occ_comparison.html').read_text(encoding='utf-8')
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    html = template.replace('__OCC_DATA__', payload.replace('<', r'\u003c'))
    (out / 'index.html').write_text(html, encoding='utf-8')
    print(out / 'index.html')
