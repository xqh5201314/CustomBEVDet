"""Regression test for the original 40-frame nuScenes mini study. CPU only."""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import mmcv
import numpy as np
import torch
from custom_bev.cloud import read_scan
from custom_bev.dataset import LidarFrameDataset, collate, mm_boxes, public_boxes
from custom_bev.geometry import read_box, read_json, wrap, write_json
from custom_bev.model import detector_config
from custom_bev.occupancy import RayOccupancyDataset
from mmcv.runner import build_optimizer
from mmdet3d.models import build_detector
from nuscenes import NuScenes
from nuscenes.eval.detection.utils import category_to_detection_name
from nuscenes.utils.geometry_utils import transform_matrix
from nuscenes.utils.splits import mini_train, mini_val
from pyquaternion import Quaternion


def check_source(data, nuscenes):
    n = NuScenes(version="v1.0-mini", dataroot=str(nuscenes), verbose=False)
    samples = {s["timestamp"]: s for s in n.sample}
    stats = Counter()
    frames = read_json(data / "frames.json")

    def pose(rec, inverse=False):
        return transform_matrix(rec["translation"], Quaternion(rec["rotation"]), inverse=inverse)

    def extr(sd, inv=False):
        return pose(n.get("calibrated_sensor", sd["calibrated_sensor_token"]), inv)

    def ego(sd, inv=False):
        return pose(n.get("ego_pose", sd["ego_pose_token"]), inv)

    for f in frames:
        s = samples[f["timestamp"]]
        assert f["scene"] == n.get("scene", s["scene_token"])["name"]
        assert (f["split"] == "train" and f["scene"] in mini_train) or (
            f["split"] == "val" and f["scene"] in mini_val
        )
        lidar = n.get("sample_data", s["data"]["LIDAR_TOP"])
        path, boxes, _ = n.get_sample_data(lidar["token"])
        assert (data / f["lidar"]).read_bytes() == Path(path).read_bytes()
        calib = read_json(data / f["calib"])
        for name, img in f["cams"].items():
            cam = n.get("sample_data", s["data"][name])
            assert (data / img).read_bytes() == Path(
                n.get_sample_data_path(cam["token"])
            ).read_bytes()
            cc = n.get("calibrated_sensor", cam["calibrated_sensor_token"])
            np.testing.assert_allclose(calib[name]["camera_intrinsic"], cc["camera_intrinsic"])
            # Independently construct the inverse direction, LiDAR to camera.
            inv = extr(cam, True) @ ego(cam, True) @ ego(lidar) @ extr(lidar)
            np.testing.assert_allclose(inv @ calib[name]["cam2lidar"], np.eye(4), atol=1.0e-9)
            stats["images_and_calibrations"] += 1
        stats["clouds"] += 1
        previous = lidar["prev"]
        for sweep in f.get("sweeps", []):
            assert f["split"] == sweep["split"] == "train"
            assert f["scene"] == sweep["scene"]
            old = n.get("sample_data", previous)
            assert old["timestamp"] == sweep["timestamp"] < lidar["timestamp"]
            assert (data / sweep["lidar"]).read_bytes() == Path(n.get_sample_data_path(previous)).read_bytes()
            # Rebuild current -> past independently of the exporter's past -> current.
            inverse = extr(old, True) @ ego(old, True) @ ego(lidar) @ extr(lidar)
            np.testing.assert_allclose(inverse @ sweep["sweep2lidar"], np.eye(4), atol=1.e-9)
            masks = read_json(data / sweep["anns"])
            _, originals, _ = n.get_sample_data(previous)
            assert len(masks) == len(originals)
            for obj, b in zip(masks, originals):
                x = read_box(obj, dtype=np.float64)
                np.testing.assert_allclose(x[:6], np.r_[b.center, b.wlh[[1, 0, 2]]], atol=1.e-8)
                heading = b.orientation.rotate([1, 0, 0])
                assert abs(wrap(x[6] - np.arctan2(heading[1], heading[0]))) < 1.e-8
            stats["history_clouds_and_poses"] += 1
            stats["history_foreground_boxes"] += len(masks)
            previous = old["prev"]
        converted = read_json(data / f["anns"])
        valid = []
        for b in boxes:
            a = n.get("sample_annotation", b.token)
            name = category_to_detection_name(b.name)
            if name is None or not (a["num_radar_pts"] or a["num_lidar_pts"]):
                continue
            direction = b.orientation.rotate([1, 0, 0])
            theta = np.arctan2(direction[1], direction[0])
            v = n.box_velocity(b.token)
            if np.isfinite(v[:2]).all():
                v = ((extr(lidar, True) @ ego(lidar, True))[:3, :3] @ np.r_[v[:2], 0.0])[:2]
            else:
                v = [np.nan, np.nan]
            attrs = [n.get("attribute", t)["name"] for t in a["attribute_tokens"]]
            valid.append((name, np.r_[b.center, b.wlh[[1, 0, 2]], theta, v], attrs))
        assert len(valid) == len(converted)
        for o, (name, gt, attrs) in zip(converted, valid):
            x = read_box(o).astype(np.float64)
            assert o["category"] == name
            if "attribute_name" in o:
                assert attrs == ([o["attribute_name"]] if o["attribute_name"] else [])
                stats["attributes_checked"] += 1
            x[6] = gt[6] + wrap(x[6] - gt[6])
            np.testing.assert_allclose(x, gt, rtol=1e-6, atol=1e-5, equal_nan=True)
            stats["raw_boxes"] += 1

    return dict(stats)


def check_detection(ds, model, cfg, folder, totals):
    head = model.pts_bbox_head
    assert len(cfg.classes) == 10 and model.view.nx == 128 and model.view.ny == 128
    # All encoded labels, including objects sharing cells, before NMS.
    for f, _, gt, cls in ds.records:
        heat, reg, inds, masks = head.get_targets_single(mm_boxes(gt), torch.from_numpy(cls))
        mask = masks[0].bool()
        code = reg[0][mask].numpy()
        cell = inds[0][mask].numpy()
        order = np.argsort(cls, kind="stable")
        target = gt[order]
        totals["missing_velocities"] += int(np.isnan(target[:, 7]).sum())
        xy = (np.c_[cell % 128, cell // 128] + code[:, :2]) * cfg.bev_step + np.array(
            cfg.pc_range[:2]
        )
        yaw = wrap(-np.arctan2(code[:, 6], code[:, 7]) - np.pi / 2)
        residual = wrap(yaw - target[:, 6])
        dec = np.c_[
            xy, code[:, 2], np.exp(code[:, [4, 3, 5]]), target[:, 6] + residual, code[:, 8:]
        ]
        np.testing.assert_allclose(dec, target, rtol=1e-5, atol=2e-5, equal_nan=True)
        assert (heat[0].numpy()[cls[order], cell // 128, cell % 128] == 1).all()
        totals[f["split"] + "_boxes"] += len(target)
        totals["shared_grid_excess"] += len(cell) - len(set(cell))
    # Run actual get_bboxes() on ideal, well-separated targets.
    gt = np.array(
        [
            [2.0, 1.0, -1.0, 4.0, 2.0, 1.0, 0.47, 2.0, -3.0],
            [-8.0, 9.0, -0.5, 1.0, 0.6, 1.8, -1.9, -4.0, 1.0],
        ],
        np.float32,
    )
    heat, reg, inds, masks = head.get_targets_single(mm_boxes(gt), torch.tensor([0, 8]))
    pred = {
        k: torch.zeros(1, c, 128, 128)
        for k, c in zip(["reg", "height", "dim", "rot", "vel", "heatmap"], [2, 1, 3, 2, 2, 10])
    }
    pred["heatmap"].fill_(-19)
    for i, cl in enumerate([0, 8]):
        y, x = divmod(inds[0][i].item(), 128)
        pred["heatmap"][0, cl, y, x] = 7 - i
        for name, value in zip(
            ["reg", "height", "dim", "rot", "vel"], reg[0][i].split([2, 1, 3, 2, 2])
        ):
            pred[name][0, :, y, x] = value
    boxes, scores, labels = head.get_bboxes([[pred]], [dict(box_type_3d=type(mm_boxes(gt)))])[0]
    np.testing.assert_allclose(public_boxes(boxes), gt, atol=1e-5)
    assert labels.tolist() == [0, 8]
    totals["ideal_decode_boxes"] = 2
    # Recompute the stored detection counts independently, including matching.
    preds = read_json(folder / "eval_predictions.json")
    for f, _, gt, cl in ds.records:
        if f["split"] != "val":
            continue
        objects = next(item for item in preds if item["timestamp"] == f["timestamp"])["objects"]
        remaining = set(range(len(gt)))
        for p in sorted(objects, key=lambda x: -x["score"]):
            d, j = min(
                (
                    (np.linalg.norm(gt[j, :2] - p["translation"][:2]), j)
                    for j in remaining
                    if cfg.classes[cl[j]] == p["category"]
                ),
                default=(float("inf"), None),
            )
            if d <= 2:
                remaining.remove(j)
                totals["matches"] += 1
        totals["predicted"] += len(objects)
    m = read_json(folder / "metrics.json")
    assert (
        totals["predicted"] == m["predicted"]
        and totals["matches"] == m["matches"]
        and totals["val_boxes"] == m["gt"]
    )
    assert (
        m["precision"] == totals["matches"] / totals["predicted"]
        and m["recall"] == totals["matches"] / totals["val_boxes"]
    )


def check_occupancy(ds, data, folder, totals):
    # Recompute occupied endpoint indices from raw xyz and evaluation directly from saved probabilities.
    j = 0
    for i, (f, *_) in enumerate(ds.records):
        xyz, point_labels = read_scan(data / f["lidar"], 5, ds._label_path(f))
        ix = np.floor((xyz - ds.lower) / ds.step).astype(int)
        keep = ((ix >= 0) & (ix < ds.shape)).all(1) & (np.linalg.norm(xyz, axis=1) >= 1)
        if point_labels is not None:
            keep &= point_labels != 255
        hits = np.zeros(ds.shape[::-1], bool)
        hits[tuple(ix[keep].T[::-1])] = True
        target = ds[i]["occ"].numpy()
        assert np.array_equal(hits, (target == 1) | (target == 2))
        totals["distinct_occupied_endpoints"] += int(hits.sum())
        if f["split"] != "val":
            continue
        snap = np.load(str(folder / "eval_voxels" / "{:06d}.npz".format(j)))
        assert int(snap["timestamp"]) == f["timestamp"]
        if ds.three:
            prob = snap["probability"]
            assert np.allclose(prob.sum(0), 1., atol=1e-6)
            labels = prob.argmax(0)
            assert np.array_equal(labels, snap["prediction"])
            pred = labels > 0
            for k in range(3):
                totals[f"intersection_{k}"] += int(((target == k) & (labels == k)).sum())
                totals[f"union_{k}"] += int((((target == k) | (labels == k)) & (target != 255)).sum())
        else:
            pred = snap["probability"] >= 0.5
        obs = target != 255
        totals["observed"] += int(obs.sum())
        totals["true_positive"] += int((pred & hits).sum())
        totals["union"] += int(((pred | hits) & obs).sum())
        j += 1
    m = read_json(folder / "metrics.json")
    if ds.three:
        for k, name in enumerate(("free", "ground", "obstacle")):
            union = totals[f"union_{k}"]
            assert m[name+"_iou"] == (totals[f"intersection_{k}"] / union if union else None)
    assert (
        j == 8
        and j == m["frames"]
        and totals["observed"] == m["observed"]
        and totals["true_positive"] / totals["union"] == m["occupied_iou"]
    )


def check_update(model, cfg, ds, task):
    """Verify the complete training path, discarding the in-memory update."""
    model.train()
    optimizer = build_optimizer(model, dict(type="AdamW", lr=cfg.lr, weight_decay=1e-4))
    sample = collate([ds[0], ds[1]])
    optimizer.zero_grad(set_to_none=True)
    loss = model.train_step(sample, optimizer)["loss"]
    assert torch.isfinite(loss)
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(
        model.parameters(), cfg.grad_clip, error_if_nonfinite=True
    )
    modules = [
        model.img_backbone,
        model.view,
        model.bev_encoder,
        model.pts_bbox_head if task == "det" else model.voxel_head,
    ]
    params = [
        next(p for p in m.parameters() if p.grad is not None and p.grad.abs().max() > 0)
        for m in modules
    ]
    before = [p.detach().clone() for p in params]
    optimizer.step()
    assert all(
        torch.isfinite(p).all() and not torch.equal(before[i], p) for i, p in enumerate(params)
    )
    return dict(
        loss=float(loss),
        grad_norm=float(grad),
        updated_modules=["backbone", "lift", "bev_encoder", "head"],
    )


def check_task(data, study, task):
    saved = torch.load(str(study / task / "best.pth"), map_location="cpu")
    cfg = mmcv.Config(saved["config"])
    if task == "occ" and cfg.get("occ_mode") == "semantic":
        raise ValueError("Use bash run.sh audit-occ for semantic occupancy")
    model = build_detector(detector_config(cfg))
    model.load_state_dict(saved["state_dict"])
    del saved
    kw = dict(
        root=data,
        split="all",
        classes=cfg.classes,
        input_size=cfg.input_size,
        pc_range=cfg.pc_range,
    )
    ds = (
        LidarFrameDataset(**kw)
        if task == "det"
        else RayOccupancyDataset(bev_step=cfg.bev_step, z_bins=cfg.z_bins, lidar_dim=5,
                                 occ_mode=cfg.get('occ_mode', 'binary'),
                                 sensor_height=cfg.get('sensor_height'),
                                 ground_tolerance=cfg.get('ground_tolerance', .18), **kw)
    )
    totals = Counter()

    if task == "det":
        check_detection(ds, model, cfg, study / task, totals)
    else:
        check_occupancy(ds, data, study / task, totals)
    return dict(totals, **check_update(model, cfg, ds, task))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions to run these tests")
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "study", "nuscenes", "dest"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    report = dict(nuscenes=check_source(args.data, args.nuscenes))
    for task in ("det", "occ"):
        report[task] = check_task(args.data, args.study, task)
    write_json(args.dest, report)
    print("PASS", args.dest)
