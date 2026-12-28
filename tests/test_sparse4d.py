"""Small numerical tests. No checkpoint, nuScenes files, SDK or GPU required."""
import numpy as np
import pytest
import torch

from custom_bev.sparse4d.blocks import Pyramid, Refine, aggregate
from custom_bev.sparse4d.data import decode, image_input, lidar_projection
from custom_bev.sparse4d.deploy import bindings
from custom_bev.sparse4d.loss import detection_loss
from custom_bev.sparse4d.model import Stream, project_anchor


def meta(stamp=0, scene='one', split='train'):
    return dict(scene=scene, timestamp=stamp, pose=np.eye(4), split=split, to_grid=np.eye(4))


def test_image_and_calibration():
    image = np.full((900, 1600, 3), [30, 60, 90], dtype=np.uint8)
    rgb, transform = image_input(image, False)
    assert rgb.shape == (256, 704, 3)
    np.testing.assert_allclose(rgb[0, 0], (np.array([90, 60, 30]) - [123.675, 116.28, 103.53])
                               / [58.395, 57.12, 57.375], atol=1e-5)
    bgr, crop = image_input(image, True)
    assert bgr.shape == (640, 1600, 3) and crop[1, 2] == -260
    np.testing.assert_allclose(bgr[0, 0], [-73.53, -56.28, -33.675], atol=1e-5)
    extrinsic = np.eye(4)
    extrinsic[0, 3] = 1
    k = [[100, 0, 800], [0, 100, 450], [0, 0, 1]]
    calib = dict(lidar2ego=extrinsic, front=dict(camera_intrinsic=k, cam2ego=np.eye(4)))
    projected = lidar_projection(calib, 'front', transform) @ [1, 0, 10, 1]
    np.testing.assert_allclose(projected[:2] / projected[2], [.44*820, .44*450-140])


def test_temporal_conventions():
    anchor = torch.tensor([[1., 0, 0, 0, 0, 0, 0, 1, 2, 0, 0]])
    transform = torch.tensor([[0., -1, 0, 1], [1., 0, 0, 3], [0., 0, 1, 0], [0., 0, 0, 1]])
    v2 = project_anchor(anchor, transform, .5)
    v3 = project_anchor(anchor, transform, .5, legacy=True)
    assert v2.tolist()[0] == [1., 5, 0, 0, 0, 0, 1, 0, 0, 2, 0]
    assert v3[0, 6:8].tolist() == [0, 1]
    assert torch.allclose(project_anchor(v2, transform.inverse(), -.5), anchor)


@pytest.mark.parametrize('change', [dict(scene='two'), dict(split='val'), dict(pose=None),
                                    dict(timestamp=2000001), dict(timestamp=0)])
def test_stream_boundaries_and_bindings(change):
    stream = Stream()
    stream.begin(meta(), 'cpu')
    boxes = torch.zeros(900, 11)
    boxes[:, 7] = 1.
    stream.cache(torch.zeros(900, 256), boxes, torch.ones(900, 10))
    current = {**meta(500000), **change}
    inputs = bindings(stream, torch.zeros(1), torch.zeros(1), current, 'v3')
    assert inputs[-2].item() == 0
    assert stream.begin(current, 'cpu') == (.5, None)
    assert stream.memory is None and not stream.history


def test_confidence_decay_and_track_ids():
    stream = Stream()
    stream.begin(meta(), 'cpu')
    x = torch.randn(4, 2, requires_grad=True)
    ids = stream.cache(x, torch.zeros(4, 11), torch.tensor([[-2.], [6.], [4.], [0.]]), k=2)
    assert ids.tolist() == [0, 1, 2, 3]
    assert not stream.memory[0].requires_grad
    assert stream.memory[3].tolist() == [1, 2]
    stream.begin(meta(500000), 'cpu')
    ids = stream.cache(x, torch.zeros(4, 11), torch.tensor([[-6.], [-6.], [0.], [6.]]), k=2)
    assert ids.tolist() == [1, 2, 4, 5] and stream.memory[3].tolist() == [5, 1]


def test_decode_quality_after_topk_and_grid():
    current = meta()
    current['to_grid'] = np.array([[0., -1, 0, 1], [1., 0, 0, 3], [0., 0, 1, 1], [0., 0, 0, 1]])
    box = torch.tensor([[2., 0, 0, 0, 0, 0, 0, 1, 3, 1, 0]]).repeat(3, 1)
    out = dict(logits=torch.tensor([[2., 0], [0., 1], [0., .9]]), boxes=box,
               quality=torch.tensor([[-3., 0], [0., 0], [4., 0]]), ids=torch.tensor([8, 9, 10]))
    items = decode(out, current, 2)['objects']
    assert [o['track_id'] for o in items] == [9, 8]
    assert items[0]['category'] == 'truck'
    assert items[0]['translation'] == [1., 5., 1.]
    assert items[0]['velocity'] == [-1., 3.] and items[0]['yaw'] == pytest.approx(np.pi / 2)


def test_dfa_grid_and_backward():
    points = torch.tensor([[[352., 128., 1.], [0., 128., 1.]]], requires_grad=True)
    levels = [torch.ones(6, 256, 2, 2) * (i+1) for i in range(4)]
    weights = torch.full((1, 6, 4, 2, 8), 1/24, requires_grad=True)
    out = aggregate(levels, points, torch.eye(4).repeat(6, 1, 1), weights, False)
    assert torch.allclose(out[0, 0], torch.full((256,), 2.5))
    assert out[0, 1].abs().max() == 0
    out.sum().backward()
    assert torch.isfinite(points.grad).all() and weights.grad.abs().sum() > 0


def test_v1_extra_fpn_level_preserves_negative_input():
    from types import SimpleNamespace
    from torch import nn
    fpn = Pyramid(True)
    fpn.lateral_convs = nn.ModuleList([nn.Module() for _ in range(3)])
    for layer in [*fpn.lateral_convs, *fpn.fpn_convs]:
        layer.conv = nn.Identity()
    net = SimpleNamespace(**{k: nn.Identity() for k in ('conv1', 'bn1', 'relu', 'maxpool',
                                                       'layer1', 'layer2', 'layer3', 'layer4')})
    levels = fpn(net, -torch.ones(1, 1, 1, 1))
    assert (levels[-1] < 0).all()


@pytest.mark.parametrize('v', ['v1', 'v2', 'v3'])
def test_refine_yaw_and_detection_backward(v):
    op = Refine(v)
    x = torch.randn(8, 256)
    a = torch.randn(8, 11)
    with torch.no_grad():
        op.layers[-1].scale[6:8] = 0.
    boxes, logits, quality = op(x, a, x, .5)
    assert torch.allclose(boxes[:, 6:8], a[:, 6:8] * int(v != 'v1'))
    assert (quality is not None) == (v == 'v3')
    out = dict(boxes=boxes, logits=logits, quality=quality)
    labels = torch.tensor([[1., 0, 1, 4, 2, 2, float('nan'), float('nan'), float('nan')]])
    loss = detection_loss(out, labels, torch.tensor([0]))
    empty = detection_loss(out, labels[:0], torch.empty(0, dtype=torch.long))
    assert set(empty) == {'cls'}
    (sum(loss.values()) + empty['cls']).backward()
    assert all(torch.isfinite(p.grad).all() for p in op.parameters())


def test_v1_deploy_border_preserves_bilinear_support():
    from custom_bev.sparse4d.deploy_v1 import dfa_edges
    from torch.nn.functional import grid_sample
    # Probe both borders and both sides of each half-pixel support.
    uv = torch.tensor([[-.001, .5], [0., .5], [.001, .01], [.5, .6], [.9999, 1.],
                       [1.001, .8], [1.04, .53], [.4, -.009]]).view(1, 8, 1, 2)
    wh = torch.tensor([[200, 80], [100, 40], [50, 20], [25, 10]])
    moved, weights = dfa_edges(uv, torch.ones(1, 8, 1, 4, 1), wh)
    assert ((moved > 0) & (moved < 1)).all()
    for i, (w, h) in enumerate(wh.tolist()):
        x = torch.arange(w*h).view(1, 1, h, w).float() / (w*h)
        direct = grid_sample(x, uv * 2 - 1, align_corners=False)
        shifted = grid_sample(x, moved * 2 - 1, align_corners=False)
        factor = weights[..., i, 0].unsqueeze(1)
        assert torch.allclose(shifted * factor, direct, atol=1e-5)


def test_v1_h1_has_no_history_and_h4_expires_after_five_seconds():
    from custom_bev.sparse4d.model import relative_motion
    from custom_bev.sparse4d.deploy_v1 import inputs_v1
    s = Stream()
    s.begin(meta(), 'cpu')
    assert s.begin(meta(500000), 'cpu', 0.) == (.5, None)
    assert s.temporal_frames == 0
    assert len(inputs_v1(s, torch.zeros(1), torch.eye(4), meta(1000000), 1)) == 4
    dt, t = relative_motion(meta(), meta(3000000), 5)
    assert dt == 3 and np.allclose(t, np.eye(4))
    assert relative_motion(meta(), meta(5000001), 5) == (.5, None)


def test_sparse_report_filtering():
    from custom_bev.sparse4d.report import compact
    protocol = dict(class_radius_m=dict(car=50.), pc_range=[-52, -52, -5, 52, 52, 5])
    car = dict(category='car', size=[4, 2, 1], translation=[5, 2, 1], track_id=18)
    items = [car, dict(car, translation=[50, 0, 0]), dict(car, translation=[0, 0, 5]),
             dict(car, score=.04)]
    packed = compact(items, protocol)
    assert len(packed) == 1 and packed[0][2] == 18 and packed[0][7] is None
