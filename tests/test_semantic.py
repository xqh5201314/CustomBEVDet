"""Synthetic scenes for the offline label chain and semantic evaluation."""

from types import SimpleNamespace
import sys

import cv2
import numpy as np
import pytest
import torch

from custom_bev.geometry import write_json
from custom_bev.main import arguments, configured
from custom_bev.model import detector_config, multiclass_occupancy_loss
from custom_bev.occ_metrics import confusion, decode_occupancy, occ_summary
from custom_bev.poisson_surface import poisson_field, poisson_mesh, propagate, reconstruct
from custom_bev.prepare_occ import make_target
from custom_bev.semantic_dataset import SemanticOccupancyDataset, read_grid, warp_grid
from custom_bev.semantic_fusion import accumulate, labelled_history, read_labelled
from custom_bev.semantic_report import project_labels
from custom_bev.taxonomy import SEMANTIC_CLASSES, lidarseg_lut, label_path
from custom_bev.voxel_geometry import add_returns, camera_visibility, current_grid, traverse


def test_full_lidarseg_mapping_with_reordered_ids():
    from nuscenes.eval.lidarseg.utils import LidarsegClassMapper

    raw = LidarsegClassMapper.get_fine2coarse(SimpleNamespace(ignore_class=dict(name='ignore')))
    names = dict(enumerate(sorted(raw, reverse=True)))
    lut = lidarseg_lut(names)
    assert len(lut) == 32 and set(lut) == set(range(17)) | {255}
    values = dict(zip(names.values(), lut))
    assert values['noise'] == values['vehicle.ego'] == 255
    assert values['vehicle.car'] == 4 and values['flat.terrain'] == 14
    assert values['static.other'] == values['animal'] == 0
    assert values['vehicle.bus.rigid'] == values['vehicle.bus.bendy'] == 3
    del names[1]
    with pytest.raises(ValueError):
        lidarseg_lut(names)


def scan(root, stamp, xyz, labels, tracks=(), offset=0):
    pose = np.eye(4)
    pose[0, 3] = offset
    f = dict(
        scene='unit',
        timestamp=stamp,
        split='train',
        lidar=f'{stamp}.npy',
        point_semantics=f'{stamp}.sem.npy',
        occ_boxes=f'{stamp}.json',
        cams={'front': f'{stamp}.jpg'},
        lidar2world=pose.tolist(),
    )
    np.save(str(root / f['lidar']), np.asarray(xyz, 'f4'))
    np.save(str(root / f['point_semantics']), np.asarray(labels, 'u1'))
    write_json(root / f['occ_boxes'], tracks)
    return f


def test_static_ego_motion_and_tracked_turn(tmp_path):
    track = dict(translation=[5, 0, 0], size=[4, 2, 2], yaw=0.0, category='car', track_id=10)
    old = scan(tmp_path, 1, [[6, 0, 0], [9, 0, 0], [2, 0, 0], [7, 0, 2]], [4, 15, 4, 255], [track], 1)
    cur = scan(tmp_path, 3, [[3, 4, 0]], [4], [dict(track, translation=[3, 4, 0], yaw=np.pi / 2)], 3)
    points, labels, origins, groups, counts = accumulate(tmp_path, cur, [old], 3)
    assert labels.tolist() == [4, 15, 4] and groups.tolist() == [1, 0, 1]
    np.testing.assert_allclose(points[1:], [[7, 0, 0], [3, 5, 0]], atol=1.0e-5)
    np.testing.assert_allclose(origins[1:], [[-2, 0, 0], [3, -1, 0]], atol=1.0e-5)
    assert counts['aligned_dynamic_points'] == counts['discarded_dynamic_points'] == 1
    with pytest.raises(ValueError, match='earlier'):
        accumulate(tmp_path, old, [cur], 3)


def test_context_window_excludes_future_other_scene_and_other_split(tmp_path):
    rows = [scan(tmp_path, i, [[3, 0, 0]], [4]) for i in range(1, 6)]
    rows[1]['scene'] = 'elsewhere'
    write_json(tmp_path / 'occ_scans.json', rows)
    assert list(labelled_history(tmp_path, [rows[3]], 3, 2)) == [[rows[2]]]
    assert list(labelled_history(tmp_path, [rows[3]], 0, 1)) == [[]]
    rows[0]['split'] = 'val'
    write_json(tmp_path / 'occ_scans.json', rows)
    with pytest.raises(ValueError, match='cross-split'):
        list(labelled_history(tmp_path, [rows[3]], 3, 10))


def test_semantic_point_validation(tmp_path):
    frame = scan(tmp_path, 11, [[0, 2, 3], [np.nan, 2, 3], [0, 4, 0]], [0, 4, 16])
    assert read_labelled(tmp_path, frame, 3)[1].tolist() == [0, 16]
    np.save(str(tmp_path / frame['point_semantics']), np.array([17, 0, 0], 'u1'))
    with pytest.raises(ValueError, match='raw point'):
        read_labelled(tmp_path, frame, 3)
    del frame['point_semantics']
    with pytest.raises(ValueError, match='point_semantics'):
        read_labelled(tmp_path, frame, 3)


def test_poisson_neumann_solve_and_plane():
    field = np.zeros((12, 8, 9, 3), np.float32)
    field[..., 2] = 1.0
    u = poisson_field(field)
    np.testing.assert_allclose(np.diff(u, axis=2), 1.0, atol=3.0e-5)
    assert abs(u.mean()) < 1.0e-5
    x, y = np.mgrid[-4:4:0.15, -4:4:0.15].reshape(2, -1)
    p = np.column_stack([x, y, x * 0.2 - 1.7])
    v, f = poisson_mesh(p, np.zeros_like(p), 0.3)
    assert len(f) > 200
    core = v[(np.abs(v[:, :2]) < 2.5).all(1)]
    assert len(core) > 100 and np.median(abs(core[:, 2] - core[:, 0] * 0.2 + 1.7)) < 0.05
    points, classes, count = reconstruct(
        p,
        np.zeros_like(p),
        np.full(len(p), 11, 'u1'),
        np.zeros(len(p)),
        np.full(3, -3),
        np.full(3, 3),
        0.3,
        0.6,
    )
    assert count > 0 and len(points) > 50 and set(classes) == {11}


def test_semantic_propagation_distance_and_ambiguity():
    pts = np.array([[0.0, 0.1, 0], [0.0, -0.1, 0], [0.1, 0, 0], [-0.1, 0, 0]])
    samples = np.array([[0.0, 0, 0], [4.0, 0, 0]])
    _, ids = propagate(samples, pts, np.array([0, 0, 0, 4]), 0.5)
    assert ids.tolist() == [0]
    assert len(propagate(samples, pts, np.array([0, 0, 4, 4]), 0.5)[1]) == 0


def test_ray_priority_free_other_and_unknown():
    p = np.array([[2.5, 0.0, 0.0], [3.5, 0.0, 0.0], [-2.0, 0.0, 0.0]])
    low, step = np.array([-4.0, -1.0, -1.0]), np.ones(3)
    g = current_grid(p, np.array([0, 4, 255]), (2, 2, 8), low, step)
    assert g[1, 1].tolist() == [255, 255, 255, 255, 17, 17, 0, 4]
    p = np.array([[1.5, 0.0, 0.0], [-2.5, 0.0, 0.0], [-2.6, 0.0, 0.0], [-2.7, 0.0, 0.0]])
    add_returns(g, p, np.array([2, 3, 1, 3]), low, step)
    assert g[1, 1, 5] == 17 and g[1, 1, 1] == 3
    add_returns(g, p, np.array([3, 4, 4, 4]), low, step)
    assert g[1, 1, 1] == 3


def test_visibility_occlusion_outside_frustum_and_union():
    grid = np.full((8, 7, 7), 255, 'u1')
    grid[2, 3, 3] = 0
    grid[5, 3, 3] = 4
    grid[1, 0, 0] = 15
    grid[3, 3, 4] = 17
    low, step = np.array([-3.5, -3.5, 0.0]), np.ones(3)
    k = np.array([[50.0, 0.0, 50.0], [0.0, 50.0, 50.0], [0.0, 0.0, 1.0]])
    a = np.eye(4)
    visible = camera_visibility(grid, low, step, [(k, a, 100, 100)])
    assert visible[2, 3, 3] and not visible[5, 3, 3] and not visible[1, 0, 0]
    assert not visible[grid == 255].any()
    b = np.eye(4)
    b[2, 3] = 4.0
    second = camera_visibility(grid, low, step, [(k, b, 100, 100)])
    assert not second[2, 3, 3] and second[5, 3, 3]
    both = camera_visibility(grid, low, step, [(k, a, 100, 100), (k, b, 100, 100)])
    np.testing.assert_array_equal(both, visible | second)
    assert not traverse(grid, np.array([3.5, 3.5, -2.0]), np.array([[3.5, 3.5, 5.5]]), False)[0]


def test_categorical_warp_preserves_zyx_and_unknown():
    arr = np.full((3, 6, 8), 255, 'u1')
    arr[1, 4, 6] = 0
    arr[2, 2, 1] = 17
    flip = np.diag([-1.0, 1.0, 1.0, 1.0])
    got = warp_grid(arr, flip, np.array([-4.0, -3.0, -1.0]), np.ones(3), 255)
    np.testing.assert_array_equal(got, arr[:, :, ::-1])


def test_roundtrip_grid_weights_and_camera_only_prediction(tmp_path):
    f = scan(tmp_path, 9, [[1.0, 1.0, 3.0], [0.0, 0.0, 2.0]], [11, 0])
    write_json(tmp_path / 'frames.json', [f])
    write_json(
        tmp_path / 'calib.json',
        {
            'front': dict(
                camera_intrinsic=[[10.0, 0.0, 16.0], [0.0, 10.0, 16.0], [0.0, 0.0, 1.0]],
                cam2lidar=np.eye(4).tolist(),
            )
        },
    )
    assert cv2.imwrite(str(tmp_path / '9.jpg'), np.zeros((32, 32, 3), 'u1'))
    cfg = SimpleNamespace(pc_range=[-8.0, -8.0, -4.0, 8.0, 8.0, 4.0], bev_step=1.0, z_bins=8)
    data, stats = make_target(tmp_path, f, [], cfg, 3, 0.0, 1.2)
    assert stats['mesh_voxels'] == 0 and stats['visible_voxels'] > 0
    path = label_path(tmp_path, f)
    path.parent.mkdir()
    for z, kind in [(0, 2), (1, 3)]:
        data['semantics'][z, 2, 3] = 4
        data['source'][z, 2, 3] = kind
        data['mask_lidar'][z, 2, 3] = kind == 2
    np.savez(str(path), **data)
    kw = dict(root=tmp_path, split='train', classes=[], input_size=[32, 32], lidar_dim=3, **vars(cfg))
    ds = SemanticOccupancyDataset(**kw, training=True, occ_mask='all')
    sample = ds[0]
    assert sample['occ_weight'][0, 2, 3] == 0.5 and sample['occ_weight'][1, 2, 3] == 0.25
    assert (sample['occ_weight'][sample['occ'] == 255] == 0).all()
    assert SemanticOccupancyDataset(**kw)[0]['occ'][0, 2, 3] == 255
    with pytest.raises(ValueError, match='wrong frame'):
        read_grid(path, dict(f, timestamp=55), ds.shape, ds.lower, ds.step, 'all')
    del f['lidar'], f['point_semantics']
    write_json(tmp_path / 'frames.json', [f])
    assert set(SemanticOccupancyDataset(**kw, inference=True)[0]) == {
        'img',
        'img_metas',
        'intrinsics',
        'cam2lidar',
    }


def test_18class_miou_free_last_and_merge():
    y = np.array([0, 4, 11, 17, 255])
    p = np.array([0, 11, 17, 4, 17])
    m = occ_summary(confusion(y, p, 18))
    assert m['observed'] == 4 and m['evaluated_classes'] == 3
    assert m['miou'] == pytest.approx(1 / 3) and m['miou_all'] == 0.25
    assert m['occupied_iou'] == 0.5 and m['class_iou']['others'] == 1.0
    assert m['class_iou']['pedestrian'] is None
    v = np.array([[[17]], [[4]], [[11]], [[255]]], 'u1')
    assert project_labels(v).item() == 4
    scores = np.zeros((18, 1, 1, 2))
    scores[17, 0, 0, 1] = 1
    assert decode_occupancy(scores).tolist() == [[[0, 17]]]


def test_semantic_model_config_and_backprop(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['main', 'train', '--task', 'occ', '--occ-mode', 'semantic'])
    args = arguments()
    cfg, _ = configured(args)
    assert cfg.occ_mask == 'camera' and cfg.occ_classes == list(SEMANTIC_CLASSES)
    weights = torch.tensor(detector_config(cfg).class_weights)
    assert len(weights) == 18
    logits = torch.zeros(1, 18, 1, 1, 4, requires_grad=True)
    y = torch.tensor([[[[0, 4, 17, 255]]]], dtype=torch.uint8)
    loss = multiclass_occupancy_loss(logits, y, weights)
    loss.backward()
    assert logits.grad[0, 0, 0, 0, 0] < 0 and logits.grad[0, 17, 0, 0, 2] < 0
    assert (logits.grad[..., 3] == 0).all()


def test_report_from_json_config_and_mask(tmp_path, monkeypatch):
    import base64
    import json
    import zlib
    from custom_bev import semantic_report

    f = dict(split='val', scene='unit', timestamp=4)
    write_json(tmp_path / 'frames.json', [f])
    path = label_path(tmp_path, f)
    path.parent.mkdir()
    shape = (1, 1, 3)
    source = np.array([[[1, 1, 3]]], 'u1')
    y = np.array([[[0, 4, 17]]], 'u1')
    np.savez(str(path), semantics=y, source=source, mask_camera=source == 1)
    y[0, 0, 2] = 255
    base = tmp_path / 'occ' / 'epochs'
    base.mkdir(parents=True)
    np.savez(str(base / '001.npz'), timestamp=[4], target=y[None], pred=y[None])
    args = SimpleNamespace(root=tmp_path, data=tmp_path, output=None)
    cfg = dict(occ_mask='camera', pc_range=[-1, -1, -1, 2, 0, 0])
    rows = [dict(epoch=1, metrics=occ_summary(confusion(y, y, 18)))]
    monkeypatch.setattr(semantic_report, 'curves', lambda path, *args: path.write_bytes(b'image'))
    semantic_report.semantic_report(args, dict(config=cfg), rows, lambda h: h[0], None)
    html = (tmp_path / 'index.html').read_text(encoding='utf8')
    result = json.loads(html.split('id="data">')[1].split('</script>')[0])
    fields = np.frombuffer(zlib.decompress(base64.b64decode(result['volume'])), 'u1')
    assert fields.reshape((3,) + shape).tolist() == [source.tolist(), y.tolist(), y.tolist()]
