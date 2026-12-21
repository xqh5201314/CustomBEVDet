import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
from nuscenes.eval.common.config import config_factory
from nuscenes.eval.common.data_classes import EvalBoxes
from nuscenes.eval.detection.data_classes import DetectionBox
from nuscenes.eval.detection.evaluate import DetectionEval
from pyquaternion import Quaternion

from custom_bev.detection_metrics import score_records

LIMITS = [-60, -60, -5, 60, 60, 3]


def box(x=0., name='car', **params):
    data = dict(category=name, translation=[x, 0, 0], size=[4., 2., 1.5],
                velocity=[0., 0.], yaw=0., attribute_name='vehicle.parked')
    data.update(params)
    return data


def frame(objects, scene='one', timestamp=1):
    return dict(scene=scene, timestamp=timestamp, objects=objects)


def score(gt, pred, classes=('car',), **kwargs):
    return score_records([frame(gt)], [frame(pred)], classes, LIMITS, **kwargs)


def test_official_evaluator_equivalence():
    """Exercise official DetectionBox + DetectionEval without database I/O."""
    cfg = config_factory('detection_cvpr_2019')
    labels = list(cfg.class_names)
    gt, pred = [], []
    reference = SimpleNamespace(gt_boxes=EvalBoxes(), pred_boxes=EvalBoxes(), cfg=cfg,
                                verbose=False)
    for i, name in enumerate(labels):
        if name in ('traffic_cone', 'barrier'):
            attr = ''
        elif name == 'pedestrian':
            attr = 'pedestrian.moving'
        elif name in ('bicycle', 'motorcycle'):
            attr = 'cycle.with_rider'
        else:
            attr = 'vehicle.moving'
        target = box(1., name, attribute_name=attr, yaw=3.1, velocity=[1., 0.])
        guesses = [box(15., name, score=0.99, attribute_name=attr),
                   box(1. + i * 0.27, name, score=0.8, yaw=-3.1, velocity=[0.8, -0.1],
                       size=[4.1, 1.9, 1.4], attribute_name=attr if i % 2 else ''),
                   box(1., name, score=0.1, attribute_name=attr)]
        gt.append(frame([target], timestamp=i))
        pred.append(frame(guesses, timestamp=i))
        for items, boxes in (([target], reference.gt_boxes), (guesses, reference.pred_boxes)):
            for obj in items:
                length, width, height = obj['size']
                boxes.add_boxes(str(i), [DetectionBox(
                    sample_token=str(i), detection_name=name, translation=tuple(obj['translation']),
                    rotation=tuple(Quaternion(axis=[0, 0, 1], radians=obj['yaw']).elements),
                    size=(width, length, height), velocity=tuple(obj['velocity']),
                    attribute_name=obj['attribute_name'], detection_score=obj.get('score', -1.))])
    official, _ = DetectionEval.evaluate(reference)
    curves = {}
    report = score_records(gt, pred[::-1], labels, LIMITS, curves=curves)
    for name in labels:
        for distance in cfg.dist_ths:
            expected = official.get_label_ap(name, distance)
            assert report['per_class'][name]['AP'][str(distance)] == pytest.approx(expected)
            assert len(curves[name][str(distance)]['precision']) == 101
    for key, ref in [('mATE', 'trans_err'), ('mASE', 'scale_err'), ('mAOE', 'orient_err'),
                     ('mAVE', 'vel_err'), ('mAAE', 'attr_err')]:
        assert report[key] == pytest.approx(official.tp_errors[ref])
    assert report['mAP'] == pytest.approx(official.mean_ap)
    assert 0 < report['NDS'] < 1
    assert report['NDS'] == pytest.approx(official.nd_score)
    json.dumps(report, allow_nan=False)


def test_perfect_boxes_motion_attributes_and_custom_classes():
    perfect = score([box()], [box(score=.99, attribute_name=None)])
    assert perfect['mAP'] == pytest.approx(1.)
    assert perfect['NDS'] == pytest.approx(1.)
    bad_attribute = score([box()], [box(score=.9, attribute_name='vehicle.moving')])
    assert bad_attribute['mAAE'] == 1.
    assert bad_attribute['NDS'] == pytest.approx(.9)
    custom = box(name='forklift', attribute_name=None)
    report = score([custom], [dict(custom, score=.8)], classes=['forklift', 'pallet'])
    assert report['mAAE'] is report['NDS'] is None
    assert report['NDS_custom'] == pytest.approx(1.)
    assert report['protocol']['classes'] == ['forklift']
    fixed = score([custom], [dict(custom, score=.8)], classes=['forklift', 'pallet'],
                  include_empty_classes=True)
    assert fixed['mAP'] == pytest.approx(.5)
    assert fixed['mAAE'] is fixed['NDS'] is None
    assert fixed['NDS_custom'] == pytest.approx(.5)


def test_threshold_wrap_and_class_rules():
    entry = score([box()], [box(.5, score=.9)])['per_class']['car']
    assert entry['AP']['0.5'] == 0.
    assert entry['AP_mean'] == pytest.approx(.75)
    assert entry['tp_errors']['mATE'] == pytest.approx(.5)
    gt = [box(name='barrier'), box(name='traffic_cone')]
    pred = [dict(b, score=.7, yaw=math.pi) for b in gt]
    r = score(gt, pred, classes=['barrier', 'traffic_cone'])
    assert r['mAOE'] == pytest.approx(0., abs=1e-10)
    assert r['per_class']['traffic_cone']['tp_errors']['mAOE'] is None
    assert r['mAVE'] is r['mAAE'] is r['NDS'] is None


def test_ranges_missing_fields_and_no_matches():
    gt = [box(50), box(15, yaw=None, velocity=None, attribute_name=None), box(60)]
    pred = [dict(b, score=.7, yaw=0., velocity=[0., 0.]) for b in gt]
    report = score(gt, pred)
    assert report['gt'] == report['predictions'] == 1
    assert report['mAOE'] is report['mAVE'] is report['mAAE'] is None
    assert report['NDS_custom'] == pytest.approx(1.)
    assert score(gt, pred, range_mode='grid')['gt'] == 2
    assert score([box()], [])['NDS'] == 0.
    assert score([box()], [box(score=.8, velocity=None)])['mAVE'] == 1.
    assert score([], [])['mAP'] is None
    assert score([box()], [box(score=.8, name='truck')], classes=['truck', 'car'])['mAP'] == 0.


def test_key_validation_and_greedy_matching():
    a, b = frame([box()]), frame([], scene='two')
    p, q = frame([box(score=.5)]), frame([box(score=.9)], scene='two')
    report = score_records([a, b], [q, p], ['car'], LIMITS)
    # FP before TP: devkit interpolates (recall, precision) from (0,0) to (1,.5).
    assert report['mAP'] == pytest.approx(.2)
    for invalid in ([p], [p, p], [p, q, frame([], timestamp=2)]):
        with pytest.raises(ValueError):
            score_records([a, b], invalid, ['car'], LIMITS)
    with pytest.raises(ValueError):
        score([box()], [box(score=np.nan)])
    with pytest.raises(ValueError):
        score([box()], [box(score=.8)] * 501)
    with pytest.raises(ValueError):
        score([box()], [box(score=.8, yaw=None), box(score=.7)])
    duplicate = score([box(), box(15.)], [box(score=.9), box(score=.8)])
    assert duplicate['per_class']['car']['max_recall_grid_2m'] == pytest.approx(.5)
