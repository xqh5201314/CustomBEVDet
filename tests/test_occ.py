import numpy as np

from custom_bev.occupancy import ray_labels


def test_rays_do_not_assign_unknown_to_free():
    xyz = np.array([[2.5, 0., 0.], [0., -1.5, 0.]], np.float32)
    labels = ray_labels(xyz, np.array([-4., -4., -1.]), np.ones(3), (8, 8, 2))
    assert labels.shape == (2, 8, 8)
    assert labels[1, 4, 5] == 0  # traversed
    assert labels[1, 4, 6] == 1  # surface
    assert labels[1, 4, 7] == 255  # behind surface
    assert labels[1, 2, 4] == 1
    assert (labels[0] == 255).all()


def test_hit_overrides_a_different_ray():
    points = np.array([[1.5, 0., 0.], [4.5, 0., 0.]], np.float32)
    lower = np.array([-4., -4., -1.])
    for p in [points, points[::-1].copy()]:
        labels = ray_labels(p, lower, np.ones(3), (8, 8, 2))
        assert labels[1, 4, 5] == 1
        assert labels[1, 4, 7] == 0


def test_occ_loader_needs_no_box_json(tmp_path):
    import cv2
    from custom_bev.geometry import write_json
    from custom_bev.occupancy import RayOccupancyDataset
    from custom_bev.dataset import collate
    img = np.full((32, 32, 3), 127, np.uint8)
    assert cv2.imwrite(str(tmp_path / 'sample.jpg'), img)
    write_json(tmp_path / 'frames.json', [
        dict(timestamp=123, cams={'front': 'sample.jpg'}, lidar='cloud.npy')])
    write_json(tmp_path / 'calib.json', {
        'front': dict(camera_intrinsic=np.eye(3).tolist(), cam2lidar=np.eye(4).tolist())})
    np.save(str(tmp_path / 'cloud.npy'), np.array([[2., 1., 0.]], np.float32))
    kwargs = dict(root=tmp_path, classes=[], input_size=[32, 32], split='train',
                  pc_range=[-8, -8, -1, 8, 8, 1], bev_step=1., z_bins=2, lidar_dim=3)
    ds = RayOccupancyDataset(**kwargs)
    sample = collate([ds[0]])
    assert sample['occ'].shape == (1, 2, 16, 16)
    assert set(sample) == {'img', 'intrinsics', 'cam2lidar', 'img_metas', 'occ'}
    pred = RayOccupancyDataset(inference=True, **kwargs)[0]
    assert 'occ' not in pred and 'gt_bboxes_3d' not in pred


def test_ascii_and_binary_pcd(tmp_path):
    from custom_bev.cloud import read_points
    header = ('FIELDS z x y intensity\nSIZE 4 4 4 4\nTYPE F F F F\n'
              'COUNT 1 1 1 1\nWIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA ')
    path = tmp_path / 'sample.pcd'
    points = np.array([[3., 1., 2., 77.], [6., 4., 5., 66.]], dtype='<f4')
    for encoding in ('ascii', 'binary'):
        with path.open('wb') as handle:
            handle.write((header + encoding + '\n').encode('ascii'))
            if encoding == 'ascii':
                np.savetxt(handle, points)
            else:
                points.tofile(handle)
        np.testing.assert_array_equal(read_points(path, 5), [[1., 2., 3.], [4., 5., 6.]])
