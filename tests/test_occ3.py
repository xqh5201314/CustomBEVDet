import base64
import sys
import zlib

import cv2
import numpy as np
import pytest
import torch

from custom_bev.cloud import read_scan
from custom_bev.geometry import write_json
from custom_bev.ground import ground_hits, lidarseg_hits
from custom_bev.main import arguments, configured
from custom_bev.model import multiclass_occupancy_loss, validation_precision
from custom_bev.occ_metrics import confusion, decode_occupancy, occ_summary
from custom_bev.occupancy import merge_occupancy, ray_labels, RayOccupancyDataset
from custom_bev.record import ValidationRecorder
from custom_bev.report import snapshot_data


def test_slope_and_sparse_height_prior():
    x, y = np.mgrid[-15:15:.5, -11:11:.5].reshape(2, -1)
    z = -1.95 + .07 * x - .055 * y
    road = np.stack([x, y, z], 1).astype('f4')
    raised = road[::9] + [0., 0., .55]
    labels = ground_hits(np.vstack([road, raised, [3., 0., -6.]]))
    assert (labels[:len(road)] == 1).all()
    assert (labels[len(road):] == 2).all()
    sparse = np.array([[5., 0., -2.4], [8., 0., -1.9]], dtype=np.float32)
    assert ground_hits(sparse, sensor_height=2.4).tolist() == [1, 2]


def test_point_mapping_and_alignment(tmp_path):
    names = {9: 'flat.sidewalk', 2: 'vehicle.car', 1: 'noise', 12: 'vehicle.ego', 5: 'flat.terrain'}
    hits = lidarseg_hits(np.array([9, 2, 1, 12, 5], 'u1'), names)
    assert hits.tolist() == [1, 2, 255, 255, 1]
    xyz = np.ones((5, 3), 'f4')
    xyz[0, 2] = np.nan
    path, label = tmp_path / 'pts.npy', tmp_path / 'label.npy'
    np.save(str(path), xyz)
    np.save(str(label), hits)
    points, kept = read_scan(path, 3, label)
    assert len(points) == 4 and kept.tolist() == [2, 255, 255, 1]
    for bad in [hits[1:], np.zeros(5, 'u1'), hits.astype('f4')]:
        np.save(str(label), bad)
        with pytest.raises(ValueError, match='raw point'):
            read_scan(path, 3, label)


def test_mixed_voxel_priority_and_no_ray_for_noise():
    xyz = np.array([[2.1, 0., 0.], [2.7, 0., 0.], [4.3, 0., 0.], [0., -3.1, 0.]])
    hits = np.array([2, 1, 1, 255], np.uint8)
    grid = (np.array([-5., -5., -1.]), np.ones(3), (10, 10, 2))
    binary = ray_labels(xyz[:3], *grid)
    for step in (1, -1):
        tri = ray_labels(xyz[::step].copy(), *grid, hit_classes=hits[::step].copy())
        assert tri[1, 5, 6:].tolist() == [0, 2, 0, 1]
        assert (tri[1, :5, 5] == 255).all()
        np.testing.assert_array_equal(np.where(tri == 2, 1, tri), binary)


def test_history_and_holes_preserve_class_conflicts():
    ref = np.full((1, 1, 5), 255, 'u1')
    ref[0, 0, 0] = 1
    a = np.array([[[2, 2, 2, 2, 1]]], 'u1')
    b = np.array([[[2, 2, 0, 1, 255]]], 'u1')
    merged, weight, stats = merge_occupancy(ref, [a, b], .5, .25)
    assert merged.ravel().tolist() == [1, 2, 255, 255, 1]
    assert weight.ravel().tolist() == [1., .5, 0., 0., .5]
    assert stats['history_occupied'] == 2
    cross = np.full((1, 3, 3), 255, 'u1')
    cross[0, [0, 2], 1] = 1
    cross[0, 1, [0, 2]] = 2
    assert merge_occupancy(cross, [], .5, .25)[0][0, 1, 1] == 255
    cross[0, [0, 2], 1] = 2
    assert merge_occupancy(cross, [], .5, .25)[0][0, 1, 1] == 2
    cross[0, [0, 2], :] = [[1, 2, 1], [1, 2, 1]]
    assert merge_occupancy(cross, [], .5, .25)[0][0, 1, 1] == 255


def test_weighted_ce_normalization_gradient_and_empty_batch():
    logits = torch.arange(12.).reshape(1, 3, 1, 1, 4).requires_grad_()
    target = torch.tensor([[[[0, 1, 2, 255]]]], dtype=torch.uint8)
    weights = torch.tensor([1., 4., 7.])
    confidence = torch.tensor([[[[1., .5, .25, 1.]]]])
    loss = multiclass_occupancy_loss(logits, target, weights, confidence)
    correct = -logits.log_softmax(1)[0, :, 0, 0].diagonal()
    assert torch.allclose(loss, (correct[0]+2*correct[1]+1.75*correct[2])/4.75)
    loss.backward()
    assert logits.grad[..., -1].abs().sum() == 0
    assert logits.grad[..., :3].abs().sum() > 0
    empty = multiclass_occupancy_loss(logits, torch.full_like(target, 255), weights)
    assert empty.item() == 0
    empty.backward()


def test_three_class_iou_and_argmax():
    target = np.array([0, 1, 2, 2, 255])
    pred = np.array([0, 2, 2, 0, 2])
    summary = occ_summary(confusion(target, pred, 3))
    assert summary['observed'] == 4
    assert summary['confusion_matrix'] == [[1, 0, 0], [0, 0, 1], [1, 0, 1]]
    assert summary['free_iou'] == .5 and summary['ground_iou'] == 0
    assert summary['obstacle_iou'] == 1/3 and summary['occupied_iou'] == 2/3
    assert summary['miou'] == pytest.approx((.5 + 1/3)/3)
    assert summary['miou_without_free'] == pytest.approx(1/6)
    absent = occ_summary(confusion(target[:1], pred[:1], 3))
    assert absent['miou'] == 1 and absent['miou_without_free'] is None
    assert decode_occupancy(np.array([.32, .29, .39])[:, None, None, None]).item() == 2
    with pytest.raises(ValueError):
        confusion(target, np.array([0, 255, 0, 0, 0]), 3)


def test_validation_restores_training_precision():
    def settings():
        return (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32,
                torch.are_deterministic_algorithms_enabled())
    original = settings()
    with validation_precision(False):
        assert settings() == original
    with pytest.raises(RuntimeError, match='interrupted'):
        with validation_precision(True):
            assert settings() == (False, False, True)
            raise RuntimeError('interrupted')
    assert settings() == original


def test_sweep_hits_are_classified_before_pose_and_augmentation(tmp_path):
    frame = dict(timestamp=2, split='train', lidar='scan.npy', cams={'front': 'img.png'})
    write_json(tmp_path / 'calib.json', {
        'front': dict(camera_intrinsic=np.eye(3).tolist(), cam2lidar=np.eye(4).tolist())})
    assert cv2.imwrite(str(tmp_path / 'img.png'), np.zeros((32, 32, 3), np.uint8))
    pose = np.eye(4)
    pose[2, 3] = 1.
    frame['sweeps'] = [dict(timestamp=1, lidar='past.npy', sweep2lidar=pose.tolist())]
    np.save(str(tmp_path / 'scan.npy'), np.array([[4., 0., .5]], 'f4'))
    np.save(str(tmp_path / 'past.npy'), np.array([[-3., -1., -1.8]], 'f4'))
    write_json(tmp_path / 'frames.json', [frame])
    ds = RayOccupancyDataset(root=tmp_path, classes=[], input_size=[32,32], split='train',
                             pc_range=[-8,-8,-4,8,8,4], bev_step=1., z_bins=8, lidar_dim=3,
                             occ_mode='three', sensor_height=1.8, occ_sweeps=1, training=True,
                             bev_aug=dict(rotate_deg=0., scale=[1.2,1.2], flip_y_prob=1., flip_x_prob=0.))
    item = ds[0]
    assert item['occ'][3, 9, 4] == 1 and item['occ_weight'][3, 9, 4] == .5
    assert item['occ'][4, 8, 12] == 2


def test_optional_point_labels_and_image_only_inference(tmp_path):
    frame = dict(timestamp=10, split='train', lidar='cloud.npy', point_labels='hits.npy',
                 cams={'front': 'img.png'})
    write_json(tmp_path / 'calib.json', {
        'front': dict(camera_intrinsic=np.eye(3).tolist(), cam2lidar=np.eye(4).tolist())})
    assert cv2.imwrite(str(tmp_path / 'img.png'), np.zeros((32, 32, 3), np.uint8))
    np.save(str(tmp_path/'cloud.npy'), np.array([[3., 1., 0.], [4., 2., -1.8]], 'f4'))
    np.save(str(tmp_path/'hits.npy'), np.array([1, 2], 'u1'))
    kw = dict(root=tmp_path, classes=[], input_size=[32, 32], split='train', pc_range=[-8,-8,-4,8,8,4],
              bev_step=1., z_bins=8, lidar_dim=3, occ_mode='three')
    write_json(tmp_path / 'frames.json', [frame])
    ds = RayOccupancyDataset(**kw)
    assert ds.stats['point_label_frames'] == 1
    target = ds[0]['occ']
    assert target[4, 9, 11] == 1 and target[2, 10, 12] == 2
    del frame['lidar'], frame['point_labels']
    write_json(tmp_path / 'frames.json', [frame])
    pred = RayOccupancyDataset(inference=True, **kw)[0]
    assert set(pred) == {'img', 'img_metas', 'intrinsics', 'cam2lidar'}


def test_cli_mode_and_old_checkpoint(monkeypatch, tmp_path):
    def parse(command, *args):
        monkeypatch.setattr(sys, 'argv', ['train.py', command, '--task', 'occ', *args])
        return configured(arguments())[0]
    cfg = parse('train', '--occ-mode', 'three', '--sensor-height', '2.1')
    path = str(tmp_path/'model.pth')
    torch.save(dict(config=dict(cfg)), path)
    assert parse('eval', '--checkpoint', path).occ_mode == 'three'
    with pytest.raises(ValueError, match='checkpoint'):
        parse('eval', '--checkpoint', path, '--occ-mode', 'binary')
    with pytest.raises(ValueError, match='argmax'):
        parse('eval', '--checkpoint', path, '--score-threshold', '.2')
    cfg = dict(parse('train'))
    for key in ('occ_mode', 'occ_class_weights', 'sensor_height', 'ground_tolerance'):
        cfg.pop(key)
    torch.save(dict(config=cfg), path)
    assert parse('predict', '--checkpoint', path).occ_mode == 'binary'


def test_three_class_snapshot_and_bitplanes(tmp_path):
    frame = dict(timestamp=10, split='val', cams={'front': 'img.png'})
    write_json(tmp_path / 'frames.json', [frame])
    class Dataset:
        records = [(frame, None, None, None)]
        def __len__(self):
            return 1
    batch = dict(img=None, intrinsics=None, cam2lidar=None, img_metas=[dict(index=0, timestamp=10)],
                 occ=torch.tensor([[[[255, 0, 1, 2]]]], dtype=torch.uint8))
    scores = torch.tensor([[[[[.1, .8, .1, .1]]], [[[.1, .1, .4, .7]]], [[[.8, .1, .5, .2]]]]])
    recorder = ValidationRecorder(tmp_path/'occ', 1, Dataset(), {})
    recorder.update(lambda **kw: scores, batch)
    m = recorder.save()
    assert m['occupied_iou'] == 1 and m['miou'] == pytest.approx(1/3)
    cfg = dict(occ_mode='three', pc_range=[-2,-.5,-.5,2,.5,.5])
    hist = [dict(epoch=1, metrics=m, val=dict(loss=.1))]
    data = snapshot_data(tmp_path, tmp_path, [None, dict(config=cfg)], [[], hist])
    bits = np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(data['volume'])), 'u1'))
    assert bits.reshape(5, 8)[:, :4].tolist() == [
        [0,1,1,1], [0,0,1,1], [0,0,0,1], [0,0,1,1], [0,0,1,0]]
