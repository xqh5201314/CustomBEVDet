"""Synthetic LiDAR boxes and known XYZ cells, independent of checkpoints or CUDA."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from custom_bev.family.targets import Evaluator, decode, losses, target
from custom_bev.geometry import write_json
from custom_bev.taxonomy import SEMANTIC_CLASSES


CLASSES = ('car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
           'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone')
FRAME = dict(scene='s', split='val', timestamp=42, anns='boxes.json', occ18='labels.npz')


def profile(task):
    bounds = (-4., -4., -5., 4., 4., 3.) if task == 'det' else (-4., -4., -1., 4., 4., 5.4)
    return SimpleNamespace(task=task, classes=CLASSES, bounds=bounds, step=1., grid=8)


def save_occ(root, sem, **options):
    fields = dict(mask_camera=sem != 255, lower_xyz=[-4., -4., -1.], step_xyz=[1., 1., .4],
                  layout='ZYX', timestamp=42, scene='s', split='val', class_names=SEMANTIC_CLASSES)
    fields.update(options)
    np.savez(str(root / FRAME['occ18']), semantics=sem, **fields)


def box(x=.25, y=1.75, category='car'):
    return dict(category=category, translation=[x, y, -1.4], size=[4., 2., 1.6],
                yaw=.8, velocity=[1.1, -.1], attribute_name='vehicle.moving')


def heads():
    return {key + '_0': torch.full((1, n, 8, 8), -20. if key == 'heatmap' else 0.)
            for key, n in zip(('heatmap', 'reg', 'height', 'dim', 'rot', 'vel'),
                              (10, 2, 1, 3, 2, 2))}


def test_xyz_center_sampling_masks_and_ce(tmp_path):
    p = profile('occ')
    source = np.full((2, 3, 2), 255, 'u1')
    source[0, 2, 0] = 4
    source[1, 0, 1] = 17
    source[0, 0, 0] = 7
    save_occ(tmp_path, source, mask_camera=source != 7,
             lower_xyz=[-2., -3., -1.], step_xyz=[2., 2., .8])
    t = target(tmp_path, FRAME, p)
    expected = np.full((1, 8, 8, 16), 255, 'u1')
    expected[0, 2:4, 5:7, :2] = 4
    expected[0, 4:6, 1:3, 2:4] = 17
    np.testing.assert_array_equal(t['occ'], expected)

    logits = torch.zeros(*expected.shape, 18, requires_grad=True)
    term = losses(dict(occ_logits=logits), t, p)['loss_occ']
    assert term.item() == pytest.approx(np.log(18))
    term.backward()
    assert not logits.grad[t['occ'] == 255].any()
    assert logits.grad[0, 2, 5, 0, 4] < 0

    ev = Evaluator(tmp_path, p)
    ev.update(dict(cls_occ_label=np.where(expected == 255, 7, expected)), FRAME, t)
    report = ev.summary()['occ']
    assert report['observed'] == 16
    assert report['miou'] == report['occupied_iou'] == report['free_iou'] == 1.
    save_occ(tmp_path, source, timestamp=43)
    with pytest.raises(ValueError, match='metadata'):
        target(tmp_path, FRAME, p)


@pytest.mark.parametrize('task', ('det', 'joint'))
def test_centerpoint_metric_roundtrip_and_joint(tmp_path, task):
    p = profile(task)
    write_json(tmp_path / FRAME['anns'], [box(), box(-4.01), box(4.)])
    out = heads()
    if task == 'joint':
        save_occ(tmp_path, np.full((16, 8, 8), 4, 'u1'))
        out['occ_logits'] = torch.zeros(1, 8, 8, 16, 18)
        out['occ_logits'][..., 4] = 1.
    t = target(tmp_path, FRAME, p)
    assert t['indices'].tolist() == [5 * 8 + 4]
    assert t['heatmap'][0, 0, 5, 4] == 1 and 0 < t['heatmap'][0, 0, 4, 4] < 1
    out['heatmap_0'][0, 0, 5, 4] = 15.
    out['reg_0'][0, :, 5, 4] = torch.tensor([.25, .75])
    out['height_0'][0, 0, 5, 4] = -1.4
    out['dim_0'][0, :, 5, 4] = torch.tensor(box()['size']).log()
    out['rot_0'][0, :, 5, 4] = torch.tensor([np.sin(.8), np.cos(.8)])
    out['vel_0'][0, :, 5, 4] = torch.tensor(box()['velocity'])
    for value in out.values():
        value.requires_grad_()
    terms = losses(out, t, p)
    assert terms['loss_bbox'].item() < 1.e-6
    assert ('loss_occ' in terms) == (task == 'joint')
    sum(terms.values()).backward()
    assert all(v.grad.isfinite().all() for v in out.values())

    ev = Evaluator(tmp_path, p)
    obj, = ev.update(out, FRAME, t)['objects']
    assert obj['category'] == 'car'
    for key in ('translation', 'size', 'yaw', 'velocity'):
        assert obj[key] == pytest.approx(box()[key])
    summary = ev.summary()
    assert summary['det']['gt'] == 1
    assert summary['det']['mAP'] == pytest.approx(1.)
    assert summary['det']['NDS'] == pytest.approx(1.)
    if task == 'joint':
        assert summary['occ']['miou'] == 1.
    json.dumps(summary, allow_nan=False)


def test_missing_regression_fields_and_rotated_nms(tmp_path):
    p = profile('det')
    write_json(tmp_path / FRAME['anns'], [dict(box(), velocity=None, yaw=None)])
    t = target(tmp_path, FRAME, p)
    out = heads()
    out['rot_0'].requires_grad_()
    out['vel_0'].requires_grad_()
    losses(out, t, p)['loss_bbox'].backward()
    assert not out['rot_0'].grad.any() and not out['vel_0'].grad.any()
    # Two duplicate large cars and a fully contained, low-IoU small box.
    out['heatmap_0'][0, 0, 3, 2:5] = torch.tensor([5., 4., 3.])
    out['reg_0'][0, 0, 3, 2:5] = torch.tensor([1., 0., -1.])
    out['dim_0'][0, :2, 3, 2:4] = torch.tensor([[4., 4.], [2., 2.]]).log()
    objects = decode(out, p)['objects']
    assert [o['size'][0] for o in objects] == pytest.approx([4., 1.])


def test_panoptic_class_matching_offset_and_deployment(tmp_path):
    p = profile('panoptic')
    write_json(tmp_path / FRAME['anns'], [box(-.5), box(.5, category='truck'), box(2.5)])
    source = np.full((16, 8, 8), 17, 'u1')
    source[0, 5, 3] = 10  # truck underneath a car center
    source[1, 5, 4] = 4   # car underneath a truck center
    source[2, 5, 5] = 1   # unmatched barrier
    save_occ(tmp_path, source)
    t = target(tmp_path, FRAME, p)
    assert t['indices'].tolist() == [43, 44]
    assert t['codes'].tolist() == [[1., 0.], [-1., 0.]]
    out = heads()
    out['heatmap_0'][0, 0, 5, 3] = 8.
    out['heatmap_0'][0, 1, 5, 4] = 7.
    out['heatmap_0'][0, 0, 5, 6] = 6.
    out['occ_logits'] = torch.nn.functional.one_hot(t['occ'].long(), 18).float()
    for v in out.values():
        v.requires_grad_()
    terms = losses(out, t, p)
    assert set(terms) == {'loss_occ', 'loss_heatmap', 'loss_offset'}
    sum(terms.values()).backward()
    assert out['reg_0'].grad[0, 0, 5, 3] < 0 and out['reg_0'].grad[0, 0, 5, 4] > 0
    assert out['height_0'].grad is None
    train = decode(out, p)
    deployed = dict(cls_occ_label=t['occ'].int(), inst_center=out['heatmap_0'].sigmoid(),
                    inst_offset=out['reg_0'].detach().clone())
    ev = Evaluator(tmp_path, p)
    pred = ev.update(deployed, FRAME, t)
    np.testing.assert_array_equal(pred['instances'], train['instances'])
    assert pred['instances'][3, 5, 0] == 2
    assert pred['instances'][4, 5, 1] == 1
    assert np.count_nonzero(pred['instances']) == 2
    deployed['inst_offset'][0, 0, 5, 4] = 2.
    assert decode(deployed, p)['instances'][4, 5, 1] == 3
    metrics = ev.summary()['panoptic']
    assert metrics['center_f1'] == 1.
    assert metrics['assigned_thing_voxels'] == 2
    assert metrics['observed_predicted_thing_voxels'] == 3
    json.dumps(ev.summary(), allow_nan=False)


@pytest.mark.parametrize('task', ('panoptic', 'joint'))
def test_no_boxes_or_observations(tmp_path, task):
    write_json(tmp_path / FRAME['anns'], [])
    save_occ(tmp_path, np.full((16, 8, 8), 255, 'u1'))
    p = profile(task)
    t = target(tmp_path, FRAME, p)
    out = heads()
    out['occ_logits'] = torch.zeros(1, 8, 8, 16, 18)
    for value in out.values():
        value.requires_grad_()
    terms = losses(out, t, p)
    assert terms['loss_occ'].item() == 0.
    sum(terms.values()).backward()
    assert not out['reg_0'].grad.any() and not out['occ_logits'].grad.any()
    ev = Evaluator(tmp_path, p)
    ev.update(out, FRAME, t)
    summary = ev.summary()
    assert summary['occ']['observed'] == 0 and summary['occ']['miou'] is None
    json.dumps(summary, allow_nan=False)
