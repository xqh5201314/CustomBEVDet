import numpy as np
import pytest
import torch
import cv2

from custom_bev.dataset import (LidarFrameDataset, manifest, mm_boxes, public_boxes,
                                resize_input)
from custom_bev.geometry import camera, corners, read_box, write_json
from custom_bev.preview import project


def test_old_mmdet3d_box_convention():
    # Non-square boxes expose accidentally interchanged length/width or yaw sign.
    rows = np.array([[10., 8., -0.5, 4.7, 1.8, 1.4, angle, 2.5, -1.25]
                     for angle in [0, np.pi / 2, 0.34, -1.22]], dtype=np.float32)
    boxes = mm_boxes(rows)
    np.testing.assert_allclose(boxes.tensor[:, 2], rows[:, 2] - rows[:, 5] / 2)
    np.testing.assert_allclose(public_boxes(boxes), rows, atol=1e-6)
    for expected, actual in zip(rows, boxes.corners.numpy()):
        dist = np.linalg.norm(corners(expected)[:, None] - actual[None], axis=-1)
        assert np.max(np.min(dist, axis=1)) < 1e-5
    assert public_boxes(mm_boxes(rows[:0])).shape == (0, 9)


def test_calibration_and_resize():
    k = np.array([[800., 0, 500], [0, 820., 300], [0, 0, 1]])
    mat = np.array([[0., 0, 1, 0.5], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
    calibration = {'front': dict(camera_intrinsic=k, lidar2cam=np.linalg.inv(mat))}
    k0, mat0 = camera(calibration, 'front')
    np.testing.assert_allclose(mat0, mat, atol=1e-7)
    p = np.array([[10.5, 0., 0.], [10.5, -1., -1.]])
    uv, z = project(p, k0, mat0)
    np.testing.assert_allclose(uv, [[500., 300.], [580., 382.]])
    np.testing.assert_allclose(z, [10, 10])
    _, k1 = resize_input(np.zeros((600, 1000, 3), np.uint8), k0, (120, 400))
    uv1, _ = project(p, k1, mat0)
    np.testing.assert_allclose(uv1, (uv + 0.5) * [0.4, 0.2] - 0.5)
    bad = mat.copy()
    bad[0] *= -1
    with pytest.raises(ValueError):
        camera({'front': dict(camera_intrinsic=k, cam2lidar=bad)}, 'front')


def test_sensor_to_ego_extrinsics():
    k = np.eye(3)
    data = {'LIDAR_TOP': dict(translation=[1, 0, 2], rotation=[1, 0, 0, 0]),
            'front': dict(translation=[1, 0, 1], rotation=[1, 0, 0, 0], camera_intrinsic=k)}
    _, mat = camera(data, 'front')
    np.testing.assert_array_equal(mat[:3, 3], [0., 0., -1.])


def test_minimal_custom_data(tmp_path):
    img = np.full((48, 64, 3), 127, np.uint8)
    assert cv2.imwrite(str(tmp_path / 'sample.jpg'), img)
    frame = dict(timestamp=123, cams={'front': 'sample.jpg'}, anns='frame.json')
    write_json(tmp_path / 'frames.json', [frame])
    write_json(tmp_path / 'calib.json', {
        'front': dict(camera_intrinsic=np.eye(3).tolist(), cam2lidar=np.eye(4).tolist())})
    ann = dict(translation=[1, 2, 0], size=[3, 2, 1], velocity=[1., 0.1])
    write_json(tmp_path / 'frame.json', [ann, dict(ann, translation=[10, 0, 1])])
    kwargs = dict(root=tmp_path, classes=['obstacle'], input_size=[32, 64],
                  pc_range=[-10, -10, -5, 10, 10, 3], single_class=True)
    ds = LidarFrameDataset(split='train', **kwargs)
    assert len(ds) == 1 and not len(LidarFrameDataset(split='val', **kwargs))
    assert ds.stats['outside'] == 1
    assert ds[0]['img'].shape == (1, 3, 32, 64)
    assert torch.isnan(ds[0]['gt_bboxes_3d'].tensor[0, 6])
    assert ds[0]['gt_labels_3d'].tolist() == [0]
    frame.pop('anns')
    write_json(tmp_path / 'frames.json', [frame])
    assert 'gt_labels_3d' not in LidarFrameDataset(split='all', inference=True, **kwargs)[0]


def test_reject_leakage_and_invalid_labels(tmp_path):
    frames = [dict(timestamp=i, scene='road1', split=s, cams={'front': f'{i}.jpg'})
              for i, s in enumerate(['train', 'val'])]
    write_json(tmp_path / 'frames.json', frames)
    with pytest.raises(ValueError, match='multiple splits'):
        manifest(tmp_path)
    with pytest.raises(ValueError, match='positive'):
        read_box(dict(translation=[0, 0, 1], size=[1, 0, 3]))
    with pytest.raises(ValueError, match='radians'):
        read_box(dict(translation=[0, 0, 1], size=[1, 1, 3], yaw=90))
