from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from custom_bev.family.geometry import pairs, prepare
from custom_bev.family.pipeline import cache, frames, inputs, training_inputs, train_mode
from custom_bev.geometry import read_json, write_json


@pytest.fixture
def sample(tmp_path):
    profile = SimpleNamespace(
        cameras=tuple(f'cam{i}' for i in range(6)), size=(32, 32), crop=(8, 0),
        sampling='bilinear', depth=(1, 3, 1), sid=False,
        bounds=(0, 0, 0, 3, 3, 3), step=1, z_step=1,
        cam_params=True, temporal=False, adj_num=1, stereo=False)
    frame = dict(scene='road', timestamp=1000, cams={})
    calibration = {}
    y, x = np.indices((80, 64))
    # Reverse dict order to ensure the model's camera order is used.
    for i in reversed(range(6)):
        name = profile.cameras[i]
        image = np.stack([x * 2, y * 3, x * 0 + i * 10], -1).astype(np.uint8)
        filename = name + '.png'
        assert cv2.imwrite(str(tmp_path / filename), image)
        frame['cams'][name] = filename
        pose = np.eye(4)
        # Camera 5 sees no valid cells. Negative fractions truncate to cell 0.
        pose[:3, 3] = [4.25 if i == 5 else -.75, .25, .1]
        calibration[name] = dict(camera_intrinsic=[[62, 0, 0], [0, 62, 16], [0, 0, 1]],
                                 cam2lidar=pose.tolist())
    write_json(tmp_path / 'calib.json', calibration)
    return frame, profile


@pytest.mark.parametrize('sampling,first', [('bilinear', [1, 49.5, 30]), ('nearest', [0, 48, 30])])
def test_bgr_and_camera_params(tmp_path, sample, sampling, first):
    frame, profile = sample
    profile.sampling = sampling
    inputs = prepare(tmp_path, frame, profile)
    img = inputs['img']
    assert img.shape == (6, 3, 32, 32) and img.dtype == torch.float32 and img.is_contiguous()
    expected = (np.array(first) - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]
    np.testing.assert_allclose(img[3, :, 0, 0], expected, atol=1e-6)
    assert inputs['cam_params'].shape == (1, 6, 27)
    np.testing.assert_allclose(inputs['cam_params'][0, 0],
                               [62, 62, 0, 16, .5, 0, 0, 0, .5, -8, 1, 0, 0, 1, 1,
                                1, 0, 0, -.75, 0, 1, 0, .25, 0, 0, 1, .1])


def test_ranks_and_intervals(tmp_path, sample):
    frame, profile = sample
    profile.cam_params = False
    inputs = prepare(tmp_path, frame, profile)
    inputs.pop('img')
    # Two depths viewed at the four corners of a 2x2 feature map.
    cells = [9, 9, 12, 12, 18, 19, 24, 25] * 5
    expected = dict(ranks_depth=sorted(range(40), key=cells.__getitem__),
                    ranks_bev=sorted(cells), interval_starts=[0, 10, 20, 25, 30, 35],
                    interval_lengths=[10, 10, 5, 5, 5, 5])
    expected['ranks_feat'] = [d // 8 * 4 + d % 4 for d in expected['ranks_depth']]
    assert inputs.keys() == expected.keys()
    for key, tensor in inputs.items():
        assert tensor.dtype == torch.int32 and tensor.is_contiguous()
        assert tensor.tolist() == expected[key]


@pytest.mark.parametrize('sid,z', [(False, [1, 3, 5, 7]), (True, [1, 2, 4, 8])])
def test_depth_bins(tmp_path, sample, sid, z):
    frame, profile = sample
    profile.depth, profile.sid = (1, 9, 2), sid
    profile.bounds, profile.step = (0, 0, 0, 20, 20, 9), 20
    inputs = prepare(tmp_path, frame, profile)
    assert inputs['ranks_bev'][inputs['interval_starts'].long()].tolist() == z
    assert inputs['interval_lengths'].tolist() == [24] * 4


@pytest.mark.parametrize('relative', [True, False])
def test_temporal_inputs_and_stereo(tmp_path, sample, relative):
    frame, profile = sample
    profile.bounds, profile.step = (-2, -4, 0, 2, 4, 3), .5
    profile.temporal = profile.stereo = True
    first = prepare(tmp_path, frame, profile)
    assert first['flag'].dtype == torch.int32 and first['flag'].tolist() == [[0]]
    assert first['transforms'].tolist() == [[[1, 0, 0, 0, 1, 0]]]
    np.testing.assert_array_equal(first['curr2adjsensor'], np.tile(np.eye(4), (1, 6, 1, 1)))
    assert 'adj_feats' not in first and 'prev_stereo_feat' not in first

    old = read_json(tmp_path / 'calib.json')
    old['cam0']['cam2lidar'][0][3] = -1.25
    write_json(tmp_path / 'old.json', old)
    previous = dict(frame, timestamp=900, calib='old.json')
    motion = np.array([[0, -1, 0, .5], [1, 0, 0, -1.5], [0, 0, 1, 0], [0, 0, 0, 1]])
    if relative:
        frame['curr2prev'] = motion.tolist()
    else:
        pose = np.eye(4)
        pose[:3, 3] = [1000, 2000, 3]
        previous['lidar2world'] = pose.tolist()
        frame['lidar2world'] = (pose @ motion).tolist()
    current = prepare(tmp_path, frame, profile, previous)
    assert current['flag'].tolist() == [[1]]
    np.testing.assert_allclose(current['transforms'], [[[0, -1, 13, 1, 0, 1]]], atol=1e-6)
    motion[:2, 3] = [1.5, -2.5]
    np.testing.assert_allclose(current['curr2adjsensor'][0, 0], motion, atol=1e-6)


def test_scene_history(tmp_path):
    def record(scene, stamp, split='train'):
        return dict(scene=scene, timestamp=stamp, split=split, cams={'test': f'{scene}-{stamp}'})

    rows = [record('a', 5), record('b', 2), record('a', 2), record('c', 4, 'val'),
            record('a', 1), record('', 1), record('', 2)]
    write_json(tmp_path / 'frames.json', rows)
    history = pairs(tmp_path, 'train', max_gap_us=1)
    assert len(history) == 6
    assert [(f, p) for f, p in history if p] == [(rows[2], rows[4])]
    assert pairs(tmp_path, 'val') == [(rows[3], None)]
    write_json(tmp_path / 'frames.json', rows + [record('a', 10, 'val')])
    with pytest.raises(ValueError, match='multiple splits'):
        pairs(tmp_path, 'train')


def test_bad_cameras_and_missing_motion(tmp_path, sample):
    frame, profile = sample
    with pytest.raises(ValueError, match='six cameras'):
        prepare(tmp_path, dict(frame, cams={}), profile)
    profile.temporal = True
    with pytest.raises(ValueError, match='lidar2world'):
        prepare(tmp_path, frame, profile, dict(frame, timestamp=0))
    with pytest.raises(ValueError, match='same scene'):
        prepare(tmp_path, frame, profile, dict(frame, timestamp=0, scene='elsewhere'))
    frame['curr2prev'] = np.zeros((4, 4)).tolist()
    with pytest.raises(ValueError, match='rigid'):
        prepare(tmp_path, frame, profile, dict(frame, timestamp=0))


def test_longterm_queue_and_boundaries(tmp_path):
    write_json(tmp_path / 'calib.json', {})
    profile = SimpleNamespace(adj_num=8)
    rows = [dict(scene='a' if i < 20 else 'b', timestamp=i, cams={'front': f'{i}.png'})
            for i in list(range(11)) + [19, 20]]
    write_json(tmp_path / 'frames.json', rows[::-1])
    args = SimpleNamespace(root=tmp_path, max_gap_us=2, limit=None)
    batch = frames(args, 'train', profile)
    assert batch[0][1] is batch[11][1] is batch[12][1] is None
    assert batch[2][1] == [rows[1], rows[0]]
    assert batch[10][1] == rows[9:1:-1]
    history = None
    for f, previous in batch:
        current = torch.full((1, 2, 3, 3), float(f['timestamp']), requires_grad=True)
        history = cache({'curr_bevfeat': current}, profile, history if previous else None)
        queue = history['adj_feats']
        assert queue.shape == (1, 8, 2, 3, 3) and not queue.requires_grad
        stamps = [f['timestamp']] + [x['timestamp'] for x in previous or []]
        assert queue[0, :, 0, 0, 0].tolist() == (stamps + [stamps[-1]] * 8)[:8]


@pytest.mark.parametrize('relative', [False, True])
def test_longterm_motion_and_training_replay(tmp_path, sample, relative):
    frame, p = sample
    p.temporal, p.adj_num, p.temporal_channels, p.grid = True, 8, 2, 3
    p.inputs = ('transforms', 'flag', 'adj_feats')
    older, last = dict(frame, timestamp=10), dict(frame, timestamp=20)
    first = np.eye(4)
    first[0, 3] = 3
    second = np.array([[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 0], [0, 0, 0, 1]])
    if relative:
        frame['curr2prev'], last['curr2prev'] = second.tolist(), first.tolist()
    else:
        older['lidar2world'] = np.eye(4).tolist()
        last['lidar2world'], frame['lidar2world'] = first.tolist(), (first @ second).tolist()
    cold = inputs(tmp_path, p, (older, None), 'cpu')
    assert cold['transforms'].tolist() == [[[1, 0, 0, 0, 1, 0]] * 8]
    assert cold['adj_feats'].shape == (1, 8, 2, 3, 3) and not cold['adj_feats'].any()

    class Recorder(torch.nn.Module):
        profile = p

        def forward(self, feed):
            assert not self.training and not torch.is_grad_enabled()
            n = feed['flag'].item()
            assert feed['adj_feats'].eq(n).all()
            return {'curr_bevfeat': torch.full((1, 2, 3, 3), 1. + n)}

    args = SimpleNamespace(root=tmp_path, device='cpu')
    feed = training_inputs(args, Recorder(), (frame, [last, older]))
    assert feed['adj_feats'][0, :, 0, 0, 0].tolist() == [2] + [1] * 7
    assert feed['transforms'].tolist() == [[[0, -1, 1, 1, 0, 2]] + [[0, -1, 4, 1, 0, 2]] * 7]


def test_voxel_train_modes():
    model = torch.nn.Module()
    model.img_stereo_projection = torch.nn.Linear(1, 1)
    model.voxel_encoder = torch.nn.Module()
    model.voxel_encoder.stem = torch.nn.Linear(1, 1)
    model.voxel_encoder.occ_head = torch.nn.Linear(1, 1)
    for mode in ('heads', 'bev', 'all'):
        train_mode(model, mode)
        assert model.voxel_encoder.occ_head.training
        assert model.voxel_encoder.occ_head.weight.requires_grad
        assert model.voxel_encoder.stem.weight.requires_grad == (mode != 'heads')
        assert model.img_stereo_projection.weight.requires_grad == (mode == 'all')
