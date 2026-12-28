"""A synchronized one-camera rig, no sample tokens, world poses or external data."""
import cv2
import numpy as np
import pytest

from custom_bev.family.geometry import _motions
from custom_bev.geometry import (calibration_for, camera, check_grid_frame, grid_annotations,
                                 lidar_to_grid, write_json)
from custom_bev.occupancy import RayOccupancyDataset
from custom_bev.voxel_geometry import current_grid


@pytest.fixture
def rig(tmp_path):
    # LiDAR -Y is forward. Sensor origin is above and ahead of the vehicle origin.
    pose = np.array([[0, -1, 0, 2.25], [1, 0, 0, .25],
                     [0, 0, 1, 1.85], [0, 0, 0, 1.]])
    front = dict(camera_intrinsic=[[14, 0, 16], [0, 14, 16], [0, 0, 1]],
                 cam2lidar=[[-1, 0, 0, 0], [0, 0, -1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
    calib = dict(lidar2ego=pose.tolist(), front=front)
    write_json(tmp_path / 'calib.json', calib)
    return calib


def test_minimal_frame_and_ray_origin(tmp_path, rig):
    frame = dict(timestamp=101, cams=dict(front='f.png'), lidar='scan.npy')
    write_json(tmp_path / 'frames.json', [frame])
    assert cv2.imwrite(str(tmp_path / 'f.png'), np.zeros((32, 32, 3), np.uint8))
    np.save(str(tmp_path / 'scan.npy'), np.array([[0., -3.2, -1.8, .5]]))
    ds = RayOccupancyDataset(root=tmp_path, split='train', classes=[], input_size=[32, 32],
                             pc_range=[-8, -8, -1, 8, 8, 3], bev_step=1., z_bins=4,
                             occ_mode='three', lidar_dim=4, training=True, depth=[1, 6, 1])
    item = ds[0]
    assert ds.coordinate_frame == 'ego'
    occ = item['occ'].numpy()
    assert occ[1, 8, 13] == 1  # (5.45, .25, .05), previously below the grid.
    assert occ[2, 8, 10] == 0  # LiDAR origin.
    assert occ[1, 8, 8] == 255  # No evidence at vehicle origin.
    assert item['depth_target'][0, 1, 1].item() == 2  # Depth is still 3.2 m.
    np.testing.assert_allclose(item['cam2lidar'][0], camera(rig, 'front')[1], atol=1e-6)

    grid = current_grid(np.array([[5.45, .25, .05]]), np.array([11]), occ.shape,
                        ds.lower, ds.step, lidar_to_grid(rig)[:3, 3])
    assert (grid[1, 8, 13], grid[2, 8, 10], grid[1, 8, 8]) == (11, 17, 255)


def test_camera_directions_and_boxes(tmp_path, rig):
    pose = lidar_to_grid(rig)
    direct = pose @ np.array(rig['front']['cam2lidar'])
    intrinsic = rig['front']['camera_intrinsic']
    for key, matrix in (('lidar2cam', np.linalg.inv(rig['front']['cam2lidar'])), ('cam2ego', direct)):
        cam = dict(camera_intrinsic=intrinsic, **{key: matrix})
        np.testing.assert_allclose(camera(dict(rig, front=cam), 'front')[1], direct)
    with pytest.raises(ValueError, match='only one'):
        camera(dict(rig, front=dict(rig['front'], cam2ego=direct)), 'front')
    box = dict(category='car', translation=[1, -2, -1], yaw=0, velocity=[2, 0], size=[4, 2, 1])
    write_json(tmp_path / 'box.json', [box])
    result, = grid_annotations(tmp_path, dict(anns='box.json'))
    np.testing.assert_allclose(result['translation'], [4.25, 1.25, .85])
    np.testing.assert_allclose(result['velocity'], [0, 2])
    assert result['size'] == box['size']
    assert result['yaw'] == pytest.approx(np.pi / 2)


def test_temporal_conjugation_and_target_guard(tmp_path, rig):
    prev = dict(scene='A', timestamp=1)
    motion = np.eye(4)
    motion[0, 3] = 1
    curr = dict(scene='A', timestamp=2, curr2prev=motion.tolist())
    before = lidar_to_grid(rig)
    before[0, 3] -= .5
    write_json(tmp_path / 'calib.json', dict(by_timestamp={'1': dict(rig, lidar2ego=before.tolist()), '2': rig}))
    result = _motions(tmp_path, curr, prev, 2)
    np.testing.assert_allclose(result[0, :3, 3], [-.5, 1., 0.])
    np.testing.assert_allclose(result[1], result[0])
    with pytest.raises(ValueError, match='missing calibration'):
        calibration_for(tmp_path, dict(timestamp=3))
    with pytest.raises(ValueError, match='coordinate frame'):
        check_grid_frame({}, 'ego', 'old.npz')
    with pytest.raises(ValueError, match='changed lidar2ego'):
        check_grid_frame(dict(coordinate_frame=np.array('ego'), lidar_to_grid=before),
                         'ego', 'old.npz', lidar_to_grid(rig))


def test_extrinsic_validation(rig):
    rig['lidar2ego'][0][1] *= -1
    with pytest.raises(ValueError, match='rigid'):
        lidar_to_grid(rig)
