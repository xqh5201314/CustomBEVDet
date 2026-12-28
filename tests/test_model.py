import mmcv
import numpy as np
import torch
from mmdet3d.models import build_head

from custom_bev.dataset import mm_boxes
from custom_bev.evaluate import match, metrics
from custom_bev.model import FiniteL1Loss, LiftSplat, detector_config


def test_mask_l1():
    pred = torch.tensor([[3., 10.]], requires_grad=True)
    loss = FiniteL1Loss()(pred, torch.tensor([[1., float('nan')]]), avg_factor=1.)
    loss.backward()
    assert loss.item() == 2.0
    assert pred.grad.tolist() == [[1., 0.]]


def test_real_centerhead_missing_angles_velocities_and_empty_frame():
    cfg = mmcv.Config.fromfile('configs/bevdet_r50.py')
    cfg.classes = ['obstacle']
    config = detector_config(cfg)
    head = build_head(dict(config.pts_bbox_head, train_cfg=config.train_cfg.pts,
                           test_cfg=config.test_cfg.pts))
    preds = head([torch.randn(2, cfg.bev_channels, 128, 128)])
    boxes = np.array([[10., 8., -1., 4., 1., 1.8, np.nan, np.nan, np.nan]], np.float32)
    loss = sum(head.loss([mm_boxes(boxes), mm_boxes(boxes[:0])],
                         [torch.tensor([0]), torch.empty(0, dtype=torch.long)], preds).values())
    assert torch.isfinite(loss)
    loss.backward()
    task = head.task_heads[0]
    assert task.vel[-1].weight.grad.abs().sum() == 0
    assert task.rot[-1].weight.grad.abs().sum() == 0
    assert task.dim[-1].weight.grad.abs().sum() > 0


def test_lift_splat_batch_and_camera_sum():
    view = LiftSplat(1, 1, (32, 32), [-8, -8, 0, 8, 8, 2], 1., [1., 2., 1.])
    with torch.no_grad():
        view.depth_net.weight.fill_(1.)
        view.depth_net.bias.zero_()
    k = torch.diag(torch.tensor([31., 31., 1.])).repeat(2, 2, 1, 1)
    mat = torch.eye(4).repeat(2, 2, 1, 1)
    mat[1, :, 0, 3] = -0.25
    features = torch.arange(1., 5.).view(4, 1, 1, 1).expand(4, 1, 2, 2).requires_grad_()
    bev = view(features, k, mat)
    assert bev.shape == (2, 1, 16, 16)
    assert torch.all(bev[0, 0, 8:10, 8:10] == 3.)
    assert torch.all(bev[1, 0, 8:10, 7:9] == 7.)
    bev.sum().backward()
    assert torch.all(features.grad == 1.)


def test_projection_uses_same_grid_boundary_as_cpp():
    view = LiftSplat(1, 1, (32, 32), [0, 0, 0, 102.4, 102.4, 2], .8, [1., 2., 1.])
    k = torch.eye(3)[None, None]
    pose = torch.eye(4)[None, None]
    # One representable FP32 value below 54.4. Division and reciprocal
    # multiplication put this point in adjacent cells (67 and 68).
    pose[0, 0, 0, 3] = 54.39999771118164
    valid, cells = view.indices(k, pose)
    assert valid[0, 0, 0] and cells[0].item() == 68


def test_one_to_one_matching():
    gt = np.array([[0, 0, 1, 4, 2, 1, 0, 2, 1]], np.float32)
    pred = np.repeat(gt, 3, axis=0)
    pred[:, 0] = [0.5, 1., 0.]
    totals = match(gt, np.array([0]), pred, np.array([0, 0, 1]), np.array([0.3, 0.5, 0.9]))
    result = metrics(totals)
    assert result['matches'] == 1 and result['precision'] == 1 / 3
    assert result['mean_center_error_m'] == 1. and result['recall'] == 1.
