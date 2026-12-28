"""Ground continuity, past-only causality, object motion and training/GT isolation."""
import cv2
import numpy as np
import pytest

from custom_bev.dense_history import training_history
from custom_bev.dense_occ import boxes, compensate
from custom_bev.geometry import write_json
from custom_bev.ground_surface import fill_ground
from custom_bev.occupancy import RayOccupancyDataset
from custom_bev.semantic_fusion import accumulate


def translation(x):
    matrix = np.eye(4)
    matrix[0, 3] = x
    return matrix


def row(stamp, scene='road', split='train', **kw):
    return dict(timestamp=stamp, scene=scene, split=split, lidar=f'{stamp}.npy', **kw)


def test_relative_motion_chain_order_window_and_partitions(tmp_path):
    turn = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    a = row(1)
    b = row(2, curr2prev=translation(2))
    c = row(4, curr2prev=turn)
    data = [c, row(3, scene='other'), b, a, row(5, 'held', 'val')]
    timeline = training_history(tmp_path, data, 3, 3)
    seq = timeline['road', 4]
    assert [f['timestamp'] for f, _ in seq] == [2, 1]
    np.testing.assert_allclose(seq[1][1], np.linalg.inv(translation(2) @ turn))
    assert not timeline.get(('held', 5))
    assert len(training_history(tmp_path, data, 3, 2)['road', 4]) == 1
    assert not training_history(tmp_path, [a, row(2)], 3, 3)
    absolute = [dict(a, lidar2world=translation(5)), dict(b, lidar2world=translation(7))]
    del absolute[1]['curr2prev']
    np.testing.assert_allclose(training_history(tmp_path, absolute, 1, 2)['road', 2][0][1], translation(-2))


@pytest.mark.parametrize('change', [
    dict(timestamp=5), dict(split='val'), dict(scene='other'), dict(lidar='4.npy'),
    dict(sweep2lidar=np.zeros((4, 4)))])
def test_invalid_embedded_history(tmp_path, change):
    past = dict(row(1, sweep2lidar=np.eye(4)), **change)
    with pytest.raises(ValueError):
        training_history(tmp_path, [row(4, sweeps=[past])], 1, 10)


def test_rigid_turn_unmatched_and_unannotated(tmp_path):
    obj = dict(category='car', translation=[5, 0, 0], size=[4, 2, 2], yaw=0, track_id=0)
    write_json(tmp_path / 'a.json', [obj])
    write_json(tmp_path / 'b.json', [dict(obj, translation=[3, 4, 0], yaw=np.pi / 2)])
    a, b = [boxes(tmp_path, dict(anns=f'{x}.json')) for x in ('a', 'b')]
    xyz = np.array([[6., 0, 0], [9, 0, 1], [5, 0, -.9], [2, 0, 0]])
    labels = np.array([2, 2, 1, 1])
    static, hits, fg, count = compensate(xyz, labels, a, b, translation(-2))
    assert count == 1 and hits.tolist() == [2, 1]
    np.testing.assert_allclose(fg, [[3, 5, 0]], atol=1.e-6)
    np.testing.assert_allclose(static, [[7, 0, 1], [0, 0, 0]])
    assert not len(compensate(xyz, labels, a, [], np.eye(4))[2])
    assert compensate(xyz, labels, None, None, np.eye(4))[1].tolist() == [1, 1]
    write_json(tmp_path / 'a.json', [obj, obj])
    with pytest.raises(ValueError, match='Duplicate'):
        boxes(tmp_path, dict(anns='a.json'))


@pytest.mark.parametrize('road,free', [(1, 0), (11, 17)])
def test_ground_interpolation_slope_barriers_and_unknown(road, free):
    lower, step = np.zeros(3), np.ones(3)
    points = np.array([[1.5, 3.5, .91], [5.5, 3.5, 1.31],
                       [3.5, 2.5, 1.11], [3.5, 4.5, 1.11]])
    grid = np.full((4, 7, 7), 255, np.uint8)
    grid[tuple(points.astype(int)[:, ::-1].T)] = road

    def interpolate(g, p=points, block=None):
        return fill_ground(g, p, np.full(len(p), road), lower, step, 2.1, free, block)

    filled = grid.copy()
    added = interpolate(filled)
    assert added.sum() == 1 and filled[1, 3, 3] == road
    assert np.array_equal(filled[grid != 255], grid[grid != 255])
    for z, label in [(1, free), (2, 2)]:
        g = grid.copy()
        g[z, 3, 3] = label
        assert not interpolate(g).any()
    mask = np.zeros((7, 7), bool)
    mask[3, 2] = True
    assert not interpolate(grid.copy(), block=mask).any()
    steep = points.copy()
    steep[1, 2] = 1.95
    assert not interpolate(grid.copy(), steep).any()
    assert not interpolate(grid.copy(), points[:-1]).any()


def test_ego_training_masks_and_semantic_alignment(tmp_path):
    # A 2 m vehicle translation plus a tracked obstacle moving independently.
    obj = dict(category='car', translation=[4., 3., .5], size=[2, 1, 1], yaw=0, track_id=3)
    for i, pts, labels, box in [
        (1, [[4., 3., .5], [6., 4., .1], [3., 0., .1]], [2, 1, 2], obj),
        (2, [[5., 0., .1]], [1], dict(obj, translation=[3., -3., .5]))]:
        np.save(str(tmp_path / f'{i}.npy'), np.array(pts, 'f4'))
        np.save(str(tmp_path / f'{i}.labels.npy'), np.array(labels, 'u1'))
        np.save(str(tmp_path / f'{i}.sem.npy'), np.where(np.array(labels) == 1, 11, 4).astype('u1'))
        write_json(tmp_path / f'{i}.json', [box])
    old, cur = [row(i, point_labels=f'{i}.labels.npy', point_semantics=f'{i}.sem.npy', anns=f'{i}.json')
                for i in (1, 2)]
    old['sweep2lidar'] = translation(-2).tolist()
    cur.update(cams=dict(front='f.png'), sweeps=[old])
    assert cv2.imwrite(str(tmp_path / 'f.png'), np.zeros((32, 32, 3), np.uint8))
    write_json(tmp_path / 'frames.json', [cur])
    write_json(tmp_path / 'calib.json', dict(lidar2ego=translation(1).tolist(), front=dict(
        camera_intrinsic=np.eye(3).tolist(), cam2lidar=np.eye(4).tolist())))
    args = dict(root=tmp_path, split='train', classes=[], input_size=[32, 32], bev_step=1.,
                pc_range=[-8, -8, -1, 8, 8, 3], z_bins=4, occ_mode='three', lidar_dim=3,
                occ_sweeps=2, dense_occ=True, fill_weight=.25)
    ds = RayOccupancyDataset(**args, training=True)
    preview = ds.training_preview(0)
    grid = preview['occ'].numpy()
    ref = preview['occ_reference']
    src = preview['occ_source']
    assert np.array_equal(grid[ref != 255], ref[ref != 255])
    assert (grid[1, 5, 12], src[1, 5, 12]) == (2, 3)
    assert grid[1, 11, 11] == 255  # no ghost at statically warped position
    assert (grid[1, 12, 13], src[1, 12, 13]) == (1, 2)
    assert preview['occ_weight'][1, 5, 12].item() == .5
    assert np.array_equal(grid == 0, ref == 0)
    assert np.array_equal(RayOccupancyDataset(**args)[0]['occ'].numpy(), ref)
    aligned, labels, _, _, stats = accumulate(tmp_path, cur, [old], 3)
    assert labels.tolist() == [11, 11, 4]
    np.testing.assert_allclose(aligned[-1], [3., -3., .5])
    assert stats['discarded_dynamic_points'] == 1


def test_18_class_training_surface_never_enters_validation(tmp_path):
    from types import SimpleNamespace
    from custom_bev.prepare_occ import make_target

    cfg = SimpleNamespace(pc_range=[-4., -4., -1., 4., 4., 4.], bev_step=1., z_bins=5,
                          dense_occ=True, ground_radius=1.5)
    f = row(20, cams={'front': 'img.png'}, point_semantics='20.sem.npy')
    points = [[-.5, .5, 3.2], [1.5, .5, 3.2], [.5, -.5, 3.2], [.5, 1.5, 3.2]]
    np.save(str(tmp_path / '20.npy'), np.array(points))
    np.save(str(tmp_path / f['point_semantics']), np.full(4, 11, 'u1'))
    assert cv2.imwrite(str(tmp_path / 'img.png'), np.zeros((32, 32, 3), 'u1'))
    cam = dict(camera_intrinsic=[[10, 0, 16], [0, 10, 16], [0, 0, 1]], cam2ego=np.eye(4).tolist())
    write_json(tmp_path / 'calib.json', dict(lidar2ego=np.eye(4).tolist(), front=cam))
    data, stats = make_target(tmp_path, f, [], cfg, 3, 0., 1.)
    assert stats['ground_filled'] == 1
    idx = (4, 4, 4)
    assert data['mask_ground_fill'][idx] and data['source'][idx] == 3
    assert not data['mask_lidar'][idx] and data['semantics'][idx] == 11
    val, stats = make_target(tmp_path, dict(f, split='val'), [dict()], cfg, 3, .4, 1.)
    assert stats['ground_filled'] == stats['past_scans'] == stats['mesh_voxels'] == 0
    assert val['semantics'][idx] == 255
    np.testing.assert_array_equal(val['semantics'][val['mask_current']], data['semantics'][data['mask_current']])


def test_dense_conflict_and_masked_untracked_cells(tmp_path):
    from types import SimpleNamespace
    from custom_bev.dense_occ import fuse

    frame = row(3, anns='cur.json')
    obj = dict(translation=[1.2, 3.2, .4], size=[.8, .8, .8], yaw=0.)
    write_json(tmp_path / 'cur.json', [obj])
    write_json(tmp_path / 'past.json', [])
    history = []
    for stamp in (1, 2):
        np.save(str(tmp_path / f'{stamp}.npy'), np.array([[3.2, 2.2, .4], [1.2, 3.2, .4]]))
        history.append((row(stamp, anns='past.json'), np.eye(4)))
    ds = SimpleNamespace(root=tmp_path, records=[(frame,)], lidar_dim=3, _label_path=lambda f: None,
                         lower=np.zeros(3), step=np.ones(3), shape=(5, 5, 3), history={0: history},
                         history_weight=.5, fill_weight=.25, ground_radius=2.)
    values = iter([1, 2])
    ds._classify = lambda *args: np.array([next(values), 1], 'u1')
    base = np.full((3, 5, 5), 255, 'u1')
    grid, weights, stats, _ = fuse(ds, 0, np.eye(4), 1., base, np.empty((0, 3)), np.empty(0, 'u1'))
    assert stats['conflicts'] == 1 and stats['history_occupied'] == 0
    assert (grid == 255).all() and not weights.any()
