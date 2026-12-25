"""Geometry, image/depth consistency and backwards compatibility of training profiles."""
import sys

import cv2
import mmcv
import numpy as np
import pytest
import torch

from custom_bev.augmentation import (grid_visibility, image_view_transform,
                                     photometric_distortion, select_profile)
from custom_bev.dataset import LidarFrameDataset, prepare_image
from custom_bev.depth import depth_targets
from custom_bev.geometry import write_json
from custom_bev.main import arguments, configured


def config(task):
    cfg = mmcv.Config.fromfile('configs/bevdet_r50.py')
    cfg.task = task
    return cfg


def test_task_defaults_and_forward_only_grid():
    cfg = config('det')
    select_profile(cfg)
    assert cfg.aug_profile == 'bevdet' and cfg.bev_aug.rotate_deg == 22.5
    assert cfg.bev_aug.flip_x_prob == cfg.bev_aug.flip_y_prob == .5
    np.testing.assert_allclose(np.array(cfg.image_aug.resize_range) * .44, [.38, .55])
    select_profile(cfg, 'bevdepth')
    np.testing.assert_allclose(np.array(cfg.image_aug.resize_range) * .44, [.386, .55])
    cfg = config('occ')
    cfg.pc_range[0] = 0
    select_profile(cfg)
    assert cfg.aug_profile == 'flashocc' and cfg.bev_aug.rotate_deg == 0
    assert cfg.bev_aug.scale == [1., 1.]
    assert cfg.bev_aug.flip_x_prob == 0 and cfg.bev_aug.flip_y_prob == .5
    assert cfg.aug_profiles.flashocc.bev.flip_x_prob == .5
    with pytest.raises(ValueError, match='Unknown'):
        select_profile(cfg, 'typo')


def test_ida_crops_from_raw_then_flips_then_rotates(monkeypatch):
    image = np.zeros((48, 64, 3), np.uint8)
    image[20, 11] = 255
    # 1:1 scaling, crop left=7, top=16, reflect, rotate 90 degrees.
    values = iter([2., 0., 7., 90.])
    monkeypatch.setattr(np.random, 'uniform', lambda *args: next(values))
    out, final, cropped = image_view_transform(image, np.eye(3), (32, 32),
                                                [2., 2.], [0., 0.], 90., 1.)
    np.testing.assert_allclose(cropped @ [11, 20, 1], [27, 4, 1])
    np.testing.assert_allclose(final @ [11, 20, 1], [4, 4, 1], atol=1e-7)
    np.testing.assert_array_equal(np.argwhere(out[..., 0] > 0), [[4, 4]])


def test_resize_rounding_half_pixel_and_padding():
    image = np.full((80, 160, 3), 165, np.uint8)
    out, k, _ = image_view_transform(image, np.eye(3), (32, 64),
                                     [.875, .875], [0., 0.], 0., 0.)
    assert (out[:4] == 0).all() and (out[:, 56:] == 0).all()
    assert (out[4:, :56] == 165).all()
    np.testing.assert_allclose(k @ [20., 10., 1.],
                               [20.5 * .35 - .5, 10.5 * .35 - .5 + 4, 1.])


def test_crop_excludes_rotated_in_rays_and_masked_depth():
    k = np.eye(3)
    crop_k = np.eye(3)
    crop_k[0, 2] = -10.
    points = np.array([[10., 10., 2.]])

    def label(crop=None, visible=None):
        return depth_targets(points, np.eye(4), k, (32, 32), [1., 4., 1.], k,
                             (32, 32), crop, visible)

    assert label()[0, 0] == 1
    assert (label(crop=crop_k) == -1).all()
    for i in (5, 0):  # return pixel and nearest LiftSplat center
        visible = np.ones((32, 32), bool)
        visible[i, i] = False
        assert (label(visible=visible) == -1).all()


def test_photometric_and_gridmask_reproducible():
    cfg = config('occ')
    select_profile(cfg, 'surroundocc')
    assert cfg.bev_aug is None and cfg.grid_mask.prob == .7
    raw = np.arange(32 * 64 * 3, dtype=np.uint8).reshape(32, 64, 3)
    k = np.diag([35., 40., 1.])
    np.random.seed(4)
    changed, k_out, crop = prepare_image(raw, k, (32, 64), cfg.image_aug)
    np.random.seed(4)
    np.testing.assert_array_equal(changed, prepare_image(raw, k, (32, 64), cfg.image_aug)[0])
    np.testing.assert_array_equal(k_out, k)
    assert crop is None and np.isfinite(changed).all()
    for seed in range(8):
        np.random.seed(seed)
        pixels = photometric_distortion(raw, 32., [.5, 1.5], [.5, 1.5], 18., True)
        assert pixels.flags.c_contiguous
    assert not np.allclose(changed, prepare_image(raw, k, (32, 64), None)[0])
    assert grid_visibility((32, 64), prob=0., ratio=.5) is None
    mask = grid_visibility((32, 64), prob=1., ratio=.5)
    assert mask.shape == (32, 64) and mask.any() and not mask.all()
    with pytest.raises(ValueError):
        photometric_distortion(raw, 32., [.5, 1.5], [.5, 1.5], 200., False)


def test_mask_shared_between_cameras_and_absent_at_eval(tmp_path):
    data = dict(camera_intrinsic=np.eye(3).tolist(), cam2lidar=np.eye(4).tolist())
    write_json(tmp_path / 'calib.json', dict(a=data, b=data))
    for name in ['a.png', 'b.png']:
        assert cv2.imwrite(str(tmp_path / name), np.full((32, 64, 3), 78, np.uint8))
    write_json(tmp_path / 'frames.json', [
        dict(timestamp=1, cams=dict(a='a.png', b='b.png'), anns='ann.json')])
    write_json(tmp_path / 'ann.json', [])
    kwargs = dict(root=tmp_path, split='train', classes=['car'], input_size=[32, 64],
                  pc_range=[-8, -8, -1, 8, 8, 1], grid_mask=dict(prob=1., ratio=.5))
    sample = LidarFrameDataset(training=True, **kwargs)[0]
    assert torch.equal(sample['img'][0], sample['img'][1]) and (sample['img'] == 0).any()
    test = LidarFrameDataset(inference=True, **kwargs)[0]
    assert (test['img'] != 0).all() and 'depth_target' not in test
    kwargs.pop('grid_mask')
    assert torch.equal(test['img'], LidarFrameDataset(**kwargs)[0]['img'])


def test_saved_profile_and_old_checkpoint(monkeypatch, tmp_path):
    def parse(*options):
        monkeypatch.setattr(sys, 'argv', ['train.py', 'train', '--task', 'occ'] + list(options))
        return configured(arguments())[0]

    cfg = parse('--aug-profile', 'surroundocc', '--no-image-aug')
    assert cfg.image_aug is None and cfg.grid_mask is None and cfg.bev_aug is None
    path = str(tmp_path / 'resume.pth')
    torch.save(dict(config=dict(cfg)), path)
    resumed = parse('--resume', path)
    assert resumed.aug_profile == 'surroundocc' and resumed.grid_mask is None
    old = dict(parse('--aug-profile', 'legacy'))
    for key in ('aug_profile', 'aug_profiles', 'aug_defaults', 'grid_mask'):
        old.pop(key)
    torch.save(dict(config=old), path)
    resumed = parse('--resume', path)
    assert resumed.image_aug.zoom == 1.1 and resumed.bev_aug.rotate_deg == 15.
    assert parse('--resume', path, '--aug-profile', 'flashocc').bev_aug.rotate_deg == 0.
    plain = parse('--no-augment')
    assert plain.bev_aug is None and plain.image_aug is None and plain.grid_mask is None


def test_preview_after_channel_permutation(tmp_path):
    from custom_bev.preview import draw_training
    cfg = config('occ')
    cfg.input_size = [32, 64]
    sample = dict(img=torch.zeros(1, 3, 32, 64), depth_target=torch.zeros(1, 2, 4).long(),
                  intrinsics=torch.eye(3)[None], cam2lidar=torch.eye(4)[None])
    draw_training(mmcv.ConfigDict(cameras=['front'], input_size=cfg.input_size),
                  cfg, sample, tmp_path)
    assert cv2.imread(str(tmp_path / 'train_preview.jpg')) is not None
