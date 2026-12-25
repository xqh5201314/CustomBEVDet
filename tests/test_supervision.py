import cv2
import numpy as np
import pytest
import torch

from custom_bev.augmentation import augment_image, bev_matrix, transform_boxes, transform_points
from custom_bev.dataset import LidarFrameDataset, collate, public_boxes
from custom_bev.depth import depth_targets
from custom_bev.geometry import corners, write_json
from custom_bev.model import LiftSplat, occupancy_loss, sparse_depth_loss
from custom_bev.occupancy import (RayOccupancyDataset, history_for, inside_boxes,
                                  merge_occupancy, ray_labels, surface_gaps)
from custom_bev.preview import project


@pytest.mark.parametrize('fx,fy', [(True, False), (False, True), (False, False), (True, True)])
def test_bev_transforms_boxes_projection_and_velocity(fx, fy):
    matrix = bev_matrix(32., 1.2, fx, fy)
    boxes = np.array([[4., 2., 8., 3., 2., 1., .32, 2., -1.]])
    new = transform_boxes(boxes, matrix)
    np.testing.assert_allclose(new[:, 3:6], boxes[:, 3:6] * 1.2)
    np.testing.assert_allclose(new[:, 7:], boxes[:, 7:] @ matrix[:2, :2].T)
    expected = transform_points(corners(boxes[0]), matrix)
    dist = np.linalg.norm(expected[:, None] - corners(new[0])[None], axis=-1)
    assert dist.min(1).max() < 1e-6
    # Corner sets alone cannot catch a pi error in the heading.
    np.testing.assert_allclose(corners(new[0])[:2].mean(0), expected[:2].mean(0))
    uv, z = project(boxes[:, :3], np.eye(3), np.eye(4))
    aug_uv, aug_z = project(new[:, :3], np.eye(3), matrix)
    np.testing.assert_allclose(aug_uv, uv)
    np.testing.assert_allclose(aug_z, z)
    boxes[:, 6:] = np.nan
    assert np.isnan(transform_boxes(boxes, matrix)[:, 6:]).all()


def test_flip_and_nearest_camera_z():
    img = np.zeros((32, 64, 3), np.uint8)
    img[5, 2] = 255
    k = np.diag([10., 10., 1.])
    mirrored, new_k = augment_image(img, k, 1., 0., 1., 0., 0.)
    np.testing.assert_array_equal(mirrored, img[:, ::-1])
    # Two returns at the same pixel, an off-axis point with Z=3, and invalid returns.
    points = np.array([[1., 2.5, 5.], [.4, 1., 2.], [12., 6., 3.],
                       [0., 0., -2.], [-1., 2., 3.], [4., 0., 8.]])
    target = depth_targets(points, np.eye(4), new_k, img.shape[:2], [1., 8., 1.],
                           k, img.shape[:2])
    np.testing.assert_array_equal(target, [[-1, -1, -1, 1], [-1, 2, -1, -1]])
    # Original FOV still applies to pixels exposed through padding.
    shifted = k.copy()
    shifted[0, 2] += 20
    for sample in (None, np.array([[-1., 0., 3.]])):
        no_label = depth_targets(sample, np.eye(4), shifted, (32, 64), [1., 8., 1.], k, (32, 64))
        assert (no_label == -1).all()


def test_sparse_depth_backpropagates_only_valid_rays():
    view = LiftSplat(1, 1, (32, 32), [-8, -8, 0, 8, 8, 5], 1., [1., 4., 1.])
    k = torch.diag(torch.tensor([31., 31., 1.]))[None, None]
    bev, logits = view(torch.ones(1, 1, 2, 2), k, torch.eye(4)[None, None], return_depth=True)
    logits.retain_grad()
    target = torch.full((1, 1, 2, 2), -1, dtype=torch.long)
    assert sparse_depth_loss(logits, target).item() == 0.
    target[0, 0, 1, 0] = 1
    loss = sparse_depth_loss(logits, target)
    assert torch.allclose(loss, -logits.log_softmax(1)[0, 1, 2])
    loss.backward()
    assert logits.grad[:, :, [0, 1, 3]].abs().sum() == 0
    assert view.depth_net.weight.grad[:3].abs().sum() > 0
    assert view.depth_net.weight.grad[3:].abs().sum() == 0
    assert bev.shape == (1, 1, 16, 16)


def example_data(root):
    frame = dict(timestamp=10, cams={'front': 'img.png'}, anns='ann.json', lidar='scan.npy')
    write_json(root / 'frames.json', [frame])
    write_json(root / 'calib.json', {
        'front': dict(camera_intrinsic=np.eye(3).tolist(), cam2lidar=np.eye(4).tolist())})
    write_json(root / 'ann.json', [dict(category='car', translation=[9., 2., 0.],
                                       size=[4., 2., 1.], yaw=0., velocity=[4., 1.])])
    assert cv2.imwrite(str(root / 'img.png'), np.zeros((32, 32, 3), np.uint8))
    np.save(str(root / 'scan.npy'), np.array([[4., 2., 2.]], np.float32))
    kwargs = dict(root=root, classes=['car'], input_size=[32, 32], split='train',
                  pc_range=[-8, -8, -4, 8, 8, 4], depth=[1., 5., 1.], lidar_dim=3)
    return frame, kwargs


def test_augmented_loader_refilters_after_warp_and_skips_missing_cloud(tmp_path):
    frame, kwargs = example_data(tmp_path)
    second = dict(frame, timestamp=11, cams={'front': 'other.png'})
    second.pop('lidar')
    (tmp_path / 'other.png').write_bytes((tmp_path / 'img.png').read_bytes())
    write_json(tmp_path / 'frames.json', [frame, second])
    kwargs['bev_aug'] = dict(rotate_deg=0., scale=[.5, .5], flip_x_prob=0., flip_y_prob=1.)
    ds = LidarFrameDataset(training=True, **kwargs)
    assert ds.stats['outside'] == 2
    batch = collate([ds[0], ds[1]])
    assert batch['depth_target'][0, 0, 0, 0] == 1  # original Z=2, even though BEV scale=0.5
    assert (batch['depth_target'][1] == -1).all()
    np.testing.assert_allclose(public_boxes(batch['gt_bboxes_3d'][0]),
                               [[4.5, -1., 0., 2., 1., .5, 0., 2., -.5]], atol=1e-6)
    np.testing.assert_allclose(public_boxes(ds[0]['gt_bboxes_3d'])[:, 0], [4.5])
    base = LidarFrameDataset(**kwargs)[0]
    assert 'depth_target' not in base and len(base['gt_labels_3d']) == 0
    write_json(tmp_path / 'frames.json', [second])
    assert 'depth_target' not in LidarFrameDataset(training=True, **kwargs)[0]


def test_occupancy_loss_respects_confidence_and_ignore():
    logits = torch.zeros(5, requires_grad=True)
    labels = torch.tensor([1, 1, 1, 0, 255], dtype=torch.uint8)
    weights = torch.tensor([1., .5, .25, 1., 1.])
    loss = occupancy_loss(logits, labels, torch.tensor(3.), weights)
    loss.backward()
    np.testing.assert_allclose(logits.grad.numpy(), np.array([-3., -1.5, -.75, 1., 0.]) / 5.5)
    labels.fill_(255)
    assert occupancy_loss(logits, labels, torch.tensor(3.), weights).item() == 0.


def test_single_scan_gaps_never_override_free_or_propagate_to_unsupported_cells():
    ref = np.full((3, 5, 5), 255, np.uint8)
    ref[1, 2, [1, 3]] = 1
    assert not surface_gaps(ref).any()
    ref[1, [1, 3], 2] = 1
    labels, weight, stats = merge_occupancy(ref, [], .5, .25)
    assert stats['surface_filled'] == 1
    assert labels[1, 2, 2] == 1 and weight[1, 2, 2] == .25
    assert weight[1, 2, 1] == 1 and weight[0, 2, 2] == 0
    assert ref[1, 2, 2] == 255
    ref[1, 2, 2] = 0
    assert not surface_gaps(ref).any()


def test_history_observations_do_not_overwrite_or_hide_conflicts():
    ref = np.array([[[1, 0, 255, 255, 255, 255]]], np.uint8)
    prev = np.array([[[0, 1, 0, 1, 0, 1]]], np.uint8)
    older = np.array([[[0, 1, 1, 1, 255, 1]]], np.uint8)
    blocked = np.zeros_like(ref, bool)
    blocked[..., -1] = True
    target, weight, stats = merge_occupancy(ref, [prev, older], .5, .25, blocked)
    np.testing.assert_array_equal(target, [[[1, 0, 255, 1, 0, 255]]])
    np.testing.assert_array_equal(weight, [[[1., 1., 0., .5, .5, 0.]]])
    assert stats['sweeps_used'] == 2 and stats['history_occupied'] == 1


def test_translated_origin_and_rotated_foreground():
    lower = np.array([-4., -4., -1.])
    shape = (8, 8, 2)
    target = ray_labels(np.array([[3.5, 2.5, 0.]]), lower, np.ones(3), shape,
                        np.array([1., 2.5, 0.]))
    assert target[1, 4, 4] == 255  # current origin
    assert target[1, 6, 5] == 0 and target[1, 6, 7] == 1
    boxes = np.array([[1., 0., 0., 4., 1., 2., np.pi / 2]])
    points = np.array([[1., 1.9, 0.], [2.9, 0., 0.], [1., 0., 2.]])
    np.testing.assert_array_equal(inside_boxes(points, boxes, 0.), [True, False, False])


def test_history_validation_and_partition_guard(tmp_path):
    item = dict(timestamp=3, lidar='a.npy', sweep2lidar=np.eye(4).tolist())
    frame = dict(timestamp=10, scene='s', lidar='ref.npy')
    future = dict(item, timestamp=11)
    for bad in (future, dict(item, scene='another'), dict(item, split='val'),
                dict(item, sweep2lidar=None), dict(item, lidar='ref.npy'),
                dict(item, sweep2lidar=np.zeros((4, 4)).tolist())):
        with pytest.raises(ValueError):
            history_for(dict(frame, sweeps=[bad]), 1, tmp_path, {})
    with pytest.raises(ValueError):
        history_for(dict(frame, sweeps=[item]), 1, tmp_path, {tmp_path / 'a.npy': ('val', 'v', 3)})
    with pytest.raises(ValueError):
        history_for(dict(frame, sweeps=[item]), 1, tmp_path, {tmp_path / 'a.npy': ('train', 's', 21)})
    sweeps = [item, dict(item, timestamp=9, lidar='b.npy')]
    history = history_for(dict(frame, sweeps=sweeps), 1, tmp_path, {})
    assert len(history) == 1 and history[0][0]['timestamp'] == 9


def test_occ_train_only_history_masks_and_depth(tmp_path):
    frame, kwargs = example_data(tmp_path)
    kwargs.update(bev_step=1., z_bins=8, occ_sweeps=2, fill_weight=.25)
    np.save(str(tmp_path / 'old.npy'), np.array([[2., 0., 1.], [0., 3., 1.]], np.float32))
    pose = np.eye(4)
    pose[0, 3] = -4
    previous = dict(timestamp=4, lidar='old.npy', sweep2lidar=pose.tolist())
    frame.update(sweeps=[previous])
    write_json(tmp_path / 'frames.json', [frame])
    item = RayOccupancyDataset(training=True, **kwargs)[0]
    assert item['occ'][5, 8, 6] == 1 and item['occ_weight'][5, 8, 6] == .5
    assert item['occ'][5, 11, 4] == 1 and item['occ_weight'][5, 11, 4] == .5
    assert item['occ'][6, 10, 12] == 1 and item['occ_weight'][6, 10, 12] == 1.
    # One point removed in the old frame and one blocked in the reference frame.
    previous['anns'] = 'old.json'
    write_json(tmp_path / 'old.json', [dict(translation=[0., 3., 1.], size=[1., 1., 1.], yaw=0)])
    write_json(tmp_path / 'ann.json', [dict(translation=[-1.5, .5, 1.5], size=[1., 1., 1.], yaw=0)])
    write_json(tmp_path / 'frames.json', [frame])
    masked = RayOccupancyDataset(training=True, **kwargs)[0]
    assert masked['occ'][5, 8, 6] == masked['occ'][5, 11, 4] == 255
    assert torch.equal(item['depth_target'], masked['depth_target'])
    (tmp_path / 'old.npy').unlink()
    evaluation = RayOccupancyDataset(**kwargs)[0]
    assert 'occ_weight' not in evaluation and 'depth_target' not in evaluation
    assert evaluation['occ'][5, 8, 6] == 255 and evaluation['occ'][5, 11, 4] == 255
    (tmp_path / 'scan.npy').unlink()
    prediction = RayOccupancyDataset(inference=True, **kwargs)[0]
    assert set(prediction) == {'img', 'intrinsics', 'cam2lidar', 'img_metas'}


def test_augmented_occ_transforms_both_scans_but_not_camera_z(tmp_path):
    frame, kwargs = example_data(tmp_path)
    pose = np.eye(4)
    pose[0, 3] = -4.
    frame['sweeps'] = [dict(timestamp=7, lidar='old.npy', sweep2lidar=pose.tolist())]
    np.save(str(tmp_path / 'old.npy'), np.array([[0., 4., 2.]], np.float32))
    write_json(tmp_path / 'frames.json', [frame])
    bev = dict(rotate_deg=0., scale=[.5, .5], flip_x_prob=0., flip_y_prob=1.)
    ds = RayOccupancyDataset(training=True, occ_sweeps=1, bev_step=1., z_bins=8, bev_aug=bev,
                             **kwargs)
    item = ds[0]
    assert item['depth_target'][0, 0, 0] == 1
    assert item['occ_weight'][5, 7, 10] == 1.  # transformed reference [2, -1, 1]
    assert item['occ_weight'][5, 6, 6] == .5  # transformed historical hit [-2, -2, 1]
    assert item['occ'][5, 7, 10] == item['occ'][5, 6, 6] == 1
    assert item['occ'][4, 8, 6] == 0  # historical origin [-2, 0, 0]
