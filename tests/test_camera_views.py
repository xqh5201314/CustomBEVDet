"""Regression tests for using one manifest for mono and surround models."""
import sys

import cv2
import numpy as np
import pytest
import torch

from custom_bev import main
from custom_bev.dataset import LidarFrameDataset
from custom_bev.detection_metrics import ground_truth, score_records
from custom_bev.geometry import read_json, write_json
from custom_bev.occupancy import RayOccupancyDataset
from custom_bev.views import camera_names, in_view, mask_voxels, view_options


@pytest.fixture
def rig(tmp_path):
    # Front points along grid +X, rear along -X. Images differ for order tests.
    cameras = dict(front='front.png', rear='rear.png')
    k = [[32., 0., 32.], [0., 32., 16.], [0., 0., 1.]]
    pose = np.array([[0., 0., 1., 0.], [-1., 0., 0., 0.],
                     [0., -1., 0., 0.], [0., 0., 0., 1.]])
    calib = {}
    for i, (name, filename) in enumerate(cameras.items()):
        matrix = np.diag([-1., -1., 1., 1.]) @ pose if i else pose
        calib[name] = dict(camera_intrinsic=k, cam2lidar=matrix.tolist())
        assert cv2.imwrite(str(tmp_path / filename), np.full((32, 64, 3), i * 255, 'u1'))
    points = [[5., 0., 0.], [-5., 0., 0.], [2., 6., 0.]]
    boxes = [dict(translation=p, category='car', size=[2., 1., 1.], yaw=0.,
                  velocity=[0., 0.]) for p in points]
    frame = dict(timestamp=13, scene='a', cams=cameras, anns='boxes.json', split='train',
                 lidar='points.npy', point_labels='labels.npy')
    np.save(str(tmp_path / 'points.npy'), np.asarray(points, dtype='f4'))
    np.save(str(tmp_path / 'labels.npy'), np.asarray([1, 2, 2], dtype='u1'))
    write_json(tmp_path / 'boxes.json', boxes)
    write_json(tmp_path / 'frames.json', [frame])
    write_json(tmp_path / 'calib.json', calib)
    return dict(root=tmp_path, classes=['car'], split='train', input_size=[32, 64],
                pc_range=[-8., -8., -2., 8., 8., 2.], training=True,
                depth=[1., 11., 1.], lidar_dim=3)


def dataset(kw, cameras, supervision=None, cls=LidarFrameDataset, **extra):
    cfg = dict(cameras=cameras)
    if supervision is not None:
        cfg['supervision_cameras'] = supervision
    return cls(cameras=cameras, **kw, **view_options(cfg), **extra)


def test_select_inputs_depth_and_labels(rig):
    mono = dataset(rig, ['front'])
    both = dataset(rig, ['rear', 'front'], ['front'])
    assert list(mono.records[0][0]['cams']) == ['front']
    assert len(read_json(rig['root'] / 'frames.json')[0]['cams']) == 2
    a, b = mono[0], both[0]
    assert a['img'].shape == (1, 3, 32, 64) and b['img'].shape == (2, 3, 32, 64)
    for key in ('img', 'intrinsics', 'cam2lidar', 'depth_target'):
        assert torch.equal(a[key][0], b[key][1])
    assert (b['depth_target'][0] == -1).all() and (a['depth_target'] >= 0).any()
    assert a['gt_labels_3d'].tolist() == b['gt_labels_3d'].tolist() == [0]
    assert dataset(rig, ['front', 'rear']).stats['boxes'] == 2
    legacy = LidarFrameDataset(**rig)
    assert legacy.stats['boxes'] == 3
    assert (legacy[0]['depth_target'][1] >= 0).any()
    boxes = legacy.records[0][2]
    keep, labels, scores = mono.filter_predictions(0, boxes, np.arange(3), np.arange(3))
    assert len(keep) == 1 and labels.tolist() == scores.tolist() == [0]


def test_extra_images_are_not_required_but_selection_is_strict(rig):
    (rig['root'] / 'rear.png').unlink()
    assert dataset(rig, ['front'])[0]['img'].shape[0] == 1
    with pytest.raises(ValueError, match='Expected cameras'):
        LidarFrameDataset(**rig, cameras=['front'])
    with pytest.raises(ValueError, match='left'):
        dataset(rig, ['left'])
    with pytest.raises(ValueError, match='subset'):
        dataset(rig, ['front'], ['rear'])
    for names in ([], [''], 'abc', ['front', 'front']):
        with pytest.raises(ValueError):
            camera_names(names)


@pytest.mark.parametrize('mode', ['three', 'binary'])
def test_occ_mask_ignores_unknown_and_compares_same_voxels(rig, mode):
    kwargs = dict(cls=RayOccupancyDataset, occ_mode=mode, z_bins=4, bev_step=1.)
    mono = dataset(rig, ['front'], **kwargs)
    both = dataset(rig, ['rear', 'front'], ['front'], **kwargs)
    sample = mono.training_preview(0)
    target, weight = sample['occ'], sample['occ_weight']
    assert torch.equal(target, both[0]['occ'])
    assert target[2, 8, 13] == 1 and target[2, 8, 3] == target[2, 14, 10] == 255
    assert (weight[target == 255] == 0).all()
    assert sample['img_metas']['occ_stats']['reference_occupied'] == 1
    assert (sample['occ_reference'] != 255).sum() == (target != 255).sum().item()
    # The mask must follow BEV augmentation, including reflections.
    mono.bev_aug = True
    views = mono.target_views(0, np.diag([-1., 1., 1., 1.]))
    assert in_view(np.array([[5., 0., 0.], [-5., 0., 0.]]), views).tolist() == [False, True]
    blank = np.full((2, 2, 2), 255, 'u1')
    mask_voxels(blank, mono.lower, mono.step, views)
    assert (blank == 255).all()


def test_scoring_masks_predictions_and_gt(rig):
    objects = read_json(rig['root'] / 'boxes.json')
    predictions = [dict(scene='a', timestamp=13, objects=[dict(obj, score=.9) for obj in objects])]
    truth = ground_truth(rig['root'], 'train', ['front'])
    result = score_records(truth, predictions, ['car'], rig['pc_range'])
    assert result['gt'] == result['predictions'] == 1
    assert result['mAP'] == pytest.approx(1.)


def test_cli_defaults_and_checkpoint_guard(monkeypatch, tmp_path):
    def parse(*args):
        monkeypatch.setattr(sys, 'argv', ['bev', *args])
        return main.configured(main.arguments())[0]
    assert 'cameras' not in parse('train')
    cfg = parse('train', '--cameras', 'front')
    assert cfg.cameras == cfg.supervision_cameras == ['front']
    six = parse('train', '--config', 'configs/front_occ.py', '--task', 'occ',
                '--cameras', 'left', 'CAM_FRONT', 'right')
    assert six.supervision_cameras == ['CAM_FRONT']
    assert six.bev_aug['flip_x_prob'] == 0
    path = tmp_path / 'front.pth'
    torch.save(dict(config=dict(cfg), cameras=['front']), str(path))
    assert parse('eval', '--checkpoint', str(path)).cameras == ['front']
    for flag in ('--cameras', '--supervision-cameras'):
        with pytest.raises(ValueError, match='checkpoint'):
            parse('eval', '--checkpoint', str(path), flag, 'rear')


def test_report_orientation_mask_and_config_guards(tmp_path):
    from custom_bev.view_report import check_pair, occupancy, topdown

    grid = np.full((2, 4, 4), 255, 'u1')
    grid[:, 3, 3] = [1, 2]  # +X front and +Y left
    grid[0, 0, 0] = 0
    view = topdown(grid)
    assert view[0, 0] == 2 and view[-1, -1] == 0 and view[0, -1] == 255
    cfg = dict(coordinate_frame='ego', supervision_cameras=['CAM_FRONT'],
               pc_range=[-2., -2., -1., 2., 2., 1.], bev_step=1., z_bins=2, occ_mode='three',
               seed=42, cameras=['CAM_FRONT'])
    full = dict(cfg, cameras=['CAM_FRONT', 'B', 'C', 'D', 'E', 'F'])
    check_pair(cfg, full)
    with pytest.raises(ValueError, match='seed'):
        check_pair(cfg, dict(full, seed=43))
    with pytest.raises(ValueError, match='supervision_cameras'):
        check_pair(cfg, dict(full, supervision_cameras=['B']))
    scores = dict(miou=1., free_iou=1., ground_iou=1., obstacle_iou=1.)
    runs = {}
    for name, config in [('mono', cfg), ('six', full)]:
        folder = tmp_path / name
        folder.mkdir()
        np.savez(str(folder / '001.npz'), timestamp=[1], target=grid[None], pred=grid[None])
        runs[name] = dict(config=config, keys=[('scene', 1)], path=folder, history=[dict(metrics=scores)])
    assert occupancy(runs, 1)[1]['mono']['observed'] == 3
    grid[0, 0, 0] = 255
    np.savez(str(tmp_path / 'six/001.npz'), timestamp=[1], target=grid[None], pred=grid[None])
    with pytest.raises(ValueError, match='ground truth'):
        occupancy(runs, 1)


def test_semantic_mask_rebuilt_for_selected_camera(rig, monkeypatch):
    from custom_bev import semantic_dataset as sem
    from custom_bev.taxonomy import label_path

    root = rig['root']
    frame = read_json(root / 'frames.json')[0]
    label = label_path(root, frame)
    label.parent.mkdir(parents=True, exist_ok=True)
    label.touch()

    def read(*args):
        assert args[5] == 'all'
        target = np.full((4, 16, 16), 255, dtype='u1')
        target[2, 8, [2, 13]] = 4
        return target, (target != 255).astype('u1')

    monkeypatch.setattr(sem, 'read_grid', read)
    ds = dataset(rig, ['rear', 'front'], ['front'], cls=sem.SemanticOccupancyDataset,
                 bev_step=1., z_bins=4, occ_mask='camera')
    sample = ds[0]
    assert sample['occ'][2, 8, 2] == 255 and sample['occ'][2, 8, 13] == 4
    assert sample['occ_weight'][2, 8, 2] == 0


def test_truncated_point_cloud_rejected(rig):
    from custom_bev.cloud import read_scan
    path = rig['root'] / 'points.npy'
    path.write_bytes(path.read_bytes()[:-5])
    with pytest.raises((ValueError, EOFError)):
        read_scan(path, 3)
