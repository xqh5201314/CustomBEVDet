"""Static BEV plot for a representative validation frame of the comparison report."""
from pathlib import Path

import numpy as np


def preview(payload, index, path):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import font_manager, pyplot as plt
    from matplotlib.lines import Line2D

    if not 0 <= index < payload['frames']:
        raise ValueError('Preview index outside validation split')
    font = Path('/mnt/c/Windows/Fonts/msyh.ttc')
    if font.is_file():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
    zh = font.is_file()
    names = {'v1_h1': 'v1  R101 · H1', 'v1': 'v1  R101 · H4', 'v2': 'v2  R50', 'v3': 'v3  R50'}
    ink, soft, gold, blue = '#112c44', '#506880', '#be750a', '#0368c5'
    count = len(payload['models'])
    rows, cols = (count + 1) // 2, min(count, 2)
    fig, axes = plt.subplots(rows, cols, figsize=(6.2*cols, 6.55*rows+1.25), dpi=130,
                             facecolor='#f4f7fa', squeeze=False)
    fig.subplots_adjust(left=.055, bottom=.04, right=.975,
                        top=.86 if rows == 2 else .78, wspace=.15, hspace=.25)
    scene, _ = payload['keys'][index]
    title = 'Sparse4D  /  微调后的鸟瞰检测' if zh else 'Sparse4D  /  Fine-tuned BEV detections'
    fig.text(.055, .96, title, fontsize=18, weight='bold', color=ink, va='center')
    subtitle = (f'{scene}  ·  验证帧 {index+1}/{payload["frames"]}  ·  上方 +X，左侧 +Y  ·  网格 5 m  ·  显示阈值 0.25'
                if zh else f'{scene}  /  Frame {index+1}  /  +X up, +Y left  /  5 m grid  /  Score ≥ 0.25')
    fig.text(.055, .92 if rows == 2 else .89, subtitle, fontsize=10, color=soft)
    legend = [Line2D([], [], color=gold, lw=1.7, ls='--'), Line2D([], [], color=blue, lw=1.8)]
    fig.legend(legend, ['真值', '预测'] if zh else ['GT', 'Predicted'],
               loc='upper right', bbox_to_anchor=(.97, .983 if rows == 2 else .86), ncol=2, frameon=False)
    for ax in axes.flat:
        ax.set_visible(False)
    for ax, (v, preds) in zip(axes.flat, payload['models'].items()):
        ax.set_visible(True)
        ax.set_aspect('equal')
        ax.set_xlim(-25, 25)
        ax.set_ylim(-25, 25)
        ax.set_xticks(np.arange(-25, 26, 5))
        ax.set_yticks(np.arange(-25, 26, 5))
        ax.set_xticklabels([str(x) for x in range(25, -26, -5)])
        ax.tick_params(length=0, colors=soft, labelsize=8)
        ax.grid(color='#e0e9f1', lw=.7)
        for spine in ax.spines.values():
            spine.set_color('#d4e2ed')
        ax.plot(0., 0., marker='^', color=ink, markersize=7)
        for truth, boxes in ((False, preds[1][index]), (True, payload['truth'][index])):
            for _, score, _, x, y, length, width, yaw, _, _ in boxes:
                if max(abs(x), abs(y)) >= 25 or score < .25:
                    continue
                color = gold if truth else blue
                if yaw is None:
                    ax.plot(-y, x, '+', color=color)
                    continue
                forward = np.array([-np.sin(yaw), np.cos(yaw)]) * length/2
                left = np.array([-np.cos(yaw), -np.sin(yaw)]) * width/2
                center = np.array([-y, x])
                corners = center + np.array([forward+left, forward-left, -forward-left, -forward+left])
                ax.fill(*corners.T, facecolor='none' if truth else '#d4eaff', edgecolor=color,
                        lw=1.25, linestyle=(0, (3., 1.6)) if truth else '-', zorder=4 if truth else 3)
                ax.plot(*np.array([center, center+forward]).T, color=color, lw=1, zorder=5)
        score = payload['scores'][v][1]
        ax.set_title(names[v], loc='left', fontsize=13, weight='bold', pad=11, color=ink)
        nds = '—' if score['NDS'] is None else f"{score['NDS']:.2%}"
        ax.set_title(f"mAP {score['mAP']:.2%}    NDS {nds}", loc='right', fontsize=10, pad=11, color=soft)
    fig.savefig(path, bbox_inches='tight', pad_inches=.24)
    plt.close(fig)
