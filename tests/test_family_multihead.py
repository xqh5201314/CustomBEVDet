"""SDK binding order and independent class-group regression and suppression."""
from types import SimpleNamespace

import pytest
import torch

from custom_bev.family.multihead import HEADS, MultiTaskHead
from custom_bev.family.profiles import get
from custom_bev.family.targets import Evaluator, decode, losses, target
from custom_bev.geometry import write_json


FRAME = dict(scene='s', timestamp=1, anns='boxes.json')
SIZES = (1, 2, 2, 1, 2, 2)


def profile(n=8):
    return SimpleNamespace(name='bevdet_multi', task='det', classes=get('bevdet_multi').classes,
                           grid=n, bounds=(-n/2, -n/2, -5, n/2, n/2, 3), step=1.)


def empty_outputs(n):
    outputs = {}
    for task, count in enumerate(SIZES):
        for key, channels in zip(('reg', 'height', 'dim', 'rot', 'vel', 'heatmap'),
                                 (2, 1, 3, 2, 2, count)):
            outputs[f'{key}_{task}'] = torch.full((1, channels, n, n),
                                                  -20. if key == 'heatmap' else 0.)
    return outputs


def test_multihead_forward_and_empty_regression(tmp_path):
    write_json(tmp_path / FRAME['anns'], [])
    head = MultiTaskHead(16)
    x = torch.randn(1, 16, 8, 8, requires_grad=True)
    out = head(x)
    expected = empty_outputs(8)
    assert tuple(out) == HEADS == tuple(expected) == get('bevdet_multi').outputs
    assert all(out[k].shape == v.shape for k, v in expected.items())
    p = profile()
    terms = losses(out, target(tmp_path, FRAME, p), p)
    assert len(terms) == 12
    assert all(terms[f'loss_bbox_{i}'].item() == 0. for i in range(6))
    sum(terms.values()).backward()
    assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
    assert all(h.heatmap[-1].weight.grad.abs().sum() > 0 for h in head.task_heads)


def test_same_cell_different_groups(tmp_path):
    p = profile()
    # Last class of each task. All share one XY cell with distinct heights.
    names = ('car', 'construction_vehicle', 'trailer', 'barrier', 'bicycle', 'traffic_cone')
    items = [dict(category=name, translation=[.25, .5, i * .25], size=[1., 1., 1.],
                  velocity=[0., 0.], yaw=0.) for i, name in enumerate(names)]
    write_json(tmp_path / FRAME['anns'], items)
    t = target(tmp_path, FRAME, p)
    out = empty_outputs(8)
    for task in range(6):
        out[f'heatmap_{task}'][0, -1, 4, 4] = 10.
        out[f'reg_{task}'][0, :, 4, 4] = torch.tensor([.25, .5])
        out[f'height_{task}'][0, 0, 4, 4] = task * .25
        out[f'rot_{task}'][0, 1, 4, 4] = 1.
    terms = losses(out, t, p)
    assert sum(terms.values()).item() < 1.e-6
    out['height_3'][0, 0, 4, 4] += 1.
    assert losses(out, t, p)['loss_bbox_3'].item() == pytest.approx(.25)
    ev = Evaluator(tmp_path, p)
    objects = ev.update(out, FRAME, t)['objects']
    assert [o['category'] for o in objects] == list(names)
    assert ev.summary()['det']['mAP'] == pytest.approx(1.)


def test_grouped_nms_limits_and_scales():
    p = profile(16)
    out = empty_outputs(16)
    out['heatmap_0'].fill_(5.)
    # Pedestrian boxes one cell apart overlap after the 4.5 scale. Two cells
    # apart gives IoU .385, below this task's threshold of .5.
    out['heatmap_5'][0, 0, 4, 1:4] = torch.tensor([7., 6., 5.])
    objects = decode(out, p)['objects']
    assert sum(o['category'] == 'car' for o in objects) == 83
    assert [o['translation'][0] for o in objects if o['category'] == 'pedestrian'] == [-7., -5.]
