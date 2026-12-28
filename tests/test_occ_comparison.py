from types import SimpleNamespace

import numpy as np
import pytest

from tools.custom_bev.compare_occ import (aggregate, assert_common_grid, band_counts,
                                           check_pair, distance_bands, point_truth, projection)


def test_compare_strict_settings():
    a = dict(seed=42, task='occ', coordinate_frame='ego', occ_mode='three',
             lidar_dim=4, data_fingerprint='a', fill_weight=0., occ_sweeps=0)
    b = dict(a, dense_occ=True, fill_weight=.25, occ_sweeps=3, data_fingerprint='b')
    check_pair(a, b)
    assert_common_grid(a, b)
    with pytest.raises(ValueError, match='settings differ'):
        check_pair(a, dict(b, seed=32))
    with pytest.raises(ValueError, match='single-scan'):
        check_pair(dict(a, fill_weight=.25), b)
    with pytest.raises(ValueError, match='lidar_dim'):
        assert_common_grid(a, dict(b, lidar_dim=3))
    with pytest.raises(ValueError, match='Ego'):
        assert_common_grid(a, dict(b, coordinate_frame='lidar'))


def test_scene_totals_and_projection():
    a = np.diag([15, 20, 10])
    b = np.array([[1, 3, 2], [1, 0, 0], [1, 0, 0]])
    rows = [dict(scene=k, counts=dict(run=m.tolist())) for k, m in (('a', a), ('b', b))]
    assert aggregate(rows, 'run')['all']['confusion_matrix'] == (a + b).tolist()
    assert aggregate(rows, 'run', 'scene')['a']['miou'] == 1.
    # Row 0 of the displayed image is the front, col 0 is the vehicle's left.
    grid = np.array([[[0, 1], [255, 0]], [[2, 255], [255, 255]]], 'u1')
    assert projection(grid).tolist() == [[1, 0], [2, 3]]


def test_held_out_point_truth_and_ego_origin(tmp_path):
    mat = np.eye(4)
    mat[0, 3] = 2.
    ds = SimpleNamespace(root=tmp_path, lidar_transforms=[mat], lidar_dim=4,
                         lower=np.array([0., -2., -1.]), step=np.ones(3), shape=(10, 6, 2))
    xyz = [[3.1, 0., 0.], [3.1, 1.2, 0.], [3.1, 2.2, 0.], [4.1, -1., 0.], [4.1, 3., 0.]]
    np.save(str(tmp_path / 'points.npy'), np.asarray(xyz))
    np.save(str(tmp_path / 'sem.npy'), np.array([11, 12, 13, 4, 255], 'u1'))
    y = point_truth(ds, 0, dict(lidar='points.npy', point_semantics='sem.npy'))
    assert y[1, 2:5, 5].tolist() == [1, 1, 1]
    assert y[1, 1, 6] == 2 and y[1, 5, 6] == 255
    assert y[1, 2, 0] == 255 and y[1, 2, 2] == 0


def test_distance_bands_exclude_unknown_and_count_both_sides():
    ds = SimpleNamespace(shape=(5, 1, 1), lower=[-25., -5., 0.], step=[10., 10., 1.])
    bands = distance_bands(ds)
    assert bands.tolist() == [[2, 1, 0, 1, 2]]
    y = np.array([[[255, 2, 2, 0, 1]]], 'u1')
    p = np.array([[[1, 2, 1, 2, 0]]], 'u1')
    g = band_counts(y, p, bands)
    assert g[0, 2, 1] == g[1, 2, 2] == g[1, 0, 2] == g[2, 1, 0] == 1
    assert g.sum() == 4
