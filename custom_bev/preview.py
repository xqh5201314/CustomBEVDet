"""Project the exact 3D labels used by the loader. LiDAR points are optional."""
import math
from collections import Counter

import cv2
import numpy as np

from .augmentation import transform_points
from .cloud import read_points
from .dataset import load_image, public_boxes
from .geometry import corners, write_json

GT, PRED = (94, 235, 94), (35, 144, 255)
LIGHT, MUTED = (245, 245, 240), (190, 172, 151)
EDGES = [(j + i, j + (i + 1) % 4) for j in (0, 4) for i in range(4)]
EDGES += [(i, i + 4) for i in range(4)]


def put(image, text, pos, color=LIGHT, scale=0.5):
    cv2.putText(image, str(text), pos, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, 1, cv2.LINE_AA)


def project(xyz, k, cam2lidar):
    # Augmented cam2lidar may include a scale and a reflection.
    camera = (xyz - cam2lidar[:3, 3]) @ np.linalg.inv(cam2lidar[:3, :3]).T
    uvz = camera @ k.T
    return uvz[:, :2] / np.maximum(uvz[:, 2:], 1e-4), uvz[:, 2]


def draw_camera(image, boxes, color, k, mat):
    h, w = image.shape[:2]
    count = 0
    for box in boxes:
        if not np.isfinite(box[6]):
            uv, z = project(box[None, :3], k, mat)
            if z[0] > 0.1 and (uv[0] >= 0).all() and (uv[0] < [w, h]).all():
                cv2.drawMarker(image, tuple(uv[0].astype(int)), color, cv2.MARKER_CROSS, 10, 2)
                count += 1
            continue
        uv, depth = project(corners(box), k, mat)
        visible = False
        for i, j in EDGES:
            if min(depth[i], depth[j]) < 0.1:
                continue
            a, b = np.rint(uv[[i, j]]).astype(int)
            hit, a, b = cv2.clipLine((0, 0, w, h), tuple(a), tuple(b))
            if hit:
                visible = True
                cv2.line(image, a, b, color, 1, cv2.LINE_AA)
        count += int(visible)
    return count


def draw_map(tile, pc_range, clouds, layers):
    h, w = tile.shape[:2]
    x0, y0, _, x1, y1, _ = pc_range
    scale = min((w - 24) / (x1 - x0), (h - 24) / (y1 - y0))

    def pixels(xy):
        middle = [(x0 + x1) / 2, (y0 + y1) / 2]
        return np.rint((xy - middle) * [scale, -scale] + [w / 2, h / 2]).astype(int)

    origin = pixels(np.zeros(2))
    for r in range(10, int(max(abs(x0), abs(x1), abs(y0), abs(y1))) + 1, 10):
        cv2.circle(tile, tuple(origin), round(r * scale), (63, 45, 34), 1, cv2.LINE_AA)
    if clouds is not None:
        p = pixels(clouds[:, :2])
        p = p[((p >= 0) & (p < [w, h])).all(1)]
        tile[p[:, 1], p[:, 0]] = (149, 122, 99)
    cv2.drawMarker(tile, tuple(origin), LIGHT, cv2.MARKER_CROSS, 10, 2)
    for boxes, color in layers:
        for box in boxes:
            center = pixels(box[:2])
            if np.isfinite(box[6]):
                outline = pixels(corners(box)[:4, :2])
                cv2.polylines(tile, [outline], True, color, 1, cv2.LINE_AA)
                front = np.rint(outline[:2].mean(0)).astype(int)
                cv2.line(tile, tuple(center), tuple(front), color, 1, cv2.LINE_AA)
            else:
                cv2.circle(tile, tuple(center), 3, color, -1)
            if np.isfinite(box[7:]).all() and np.linalg.norm(box[7:]) > 0.5:
                end = pixels(box[:2] + box[7:])
                cv2.arrowedLine(tile, tuple(center), tuple(end), color, 1, cv2.LINE_AA, tipLength=0.22)
    put(tile, 'LiDAR     +Y up    +X right', (12, 22))
    put(tile, '10 m rings   /   arrows: 1 s', (12, h - 12), MUTED, 0.43)


def render(ds, cfg, args, path, predictions=None):
    frame, calib, gt, _ = ds.records[args.index]
    layers = [(gt, GT)]
    if predictions is not None:
        # The JSON and metrics keep every box. Limit overlays for legibility.
        layers.append((predictions[:10], PRED))
    gap = 8
    cols = min(len(ds.cameras), 3)
    rows = math.ceil(len(ds.cameras) / cols)
    width = 480 if cols > 1 else 720
    height = round(width * 9 / 16)
    side = (height + gap) * rows - gap
    grid_width = cols * (width + gap)
    canvas = np.full((side + 88, grid_width + side + 2 * gap, 3), (27, 18, 12), np.uint8)
    put(canvas, f'{frame.get("scene", "Frame")}   /   {frame["timestamp"]}', (gap, 30), LIGHT, 0.62)
    put(canvas, f'GT   {len(gt)}', (grid_width + gap, 30), GT, 0.62)
    if predictions is not None:
        put(canvas, f'Pred   top {min(10, len(predictions))} / {len(predictions)}',
            (grid_width + gap + 105, 30), PRED, 0.55)
    projected = {}
    for i, (name, (k, mat)) in enumerate(zip(ds.cameras, calib)):
        raw = load_image(ds.root / frame['cams'][name])
        sy, sx = height / raw.shape[0], width / raw.shape[1]
        resized = cv2.resize(raw, (width, height), interpolation=cv2.INTER_AREA)
        k = np.diag([sx, sy, 1]) @ k
        for boxes, color in layers:
            count = draw_camera(resized, boxes, color, k, mat)
            if color == GT:
                projected[name] = count
        cv2.rectangle(resized, (0, 0), (185, 27), (27, 18, 12), -1)
        put(resized, name, (8, 19))
        y, x = 48 + (i // cols) * (height + gap), gap + (i % cols) * (width + gap)
        canvas[y:y + height, x:x + width] = resized

    points = None
    if frame.get('lidar'):
        lidar = ds.root / frame['lidar']
        if lidar.exists() and lidar.suffix.lower() in ('.bin', '.npy', '.pcd'):
            points = transform_points(read_points(lidar, args.lidar_dim), ds.lidar_transforms[args.index])
        else:
            print(f'Optional cloud skipped: {lidar}')
    draw_map(canvas[48:48 + side, grid_width + gap:-gap], cfg.pc_range, points, layers)
    put(canvas, 'Green: labels    /    Orange: predictions    /    Missing yaw: center only',
        (gap, side + 74), MUTED)
    if not cv2.imwrite(str(path), canvas):
        raise IOError(f'Failed to write {path}')
    print(f'Preview: {path}')
    return projected


def check(ds, cfg, args):
    for i in range(len(ds)):
        ds[i]  # Decode every image, not just the preview frame.
    projected = render(ds, cfg, args, args.work_dir / 'projection.jpg')
    report = dict(stats=dict(ds.stats), categories=dict(ds.categories), cameras=ds.cameras,
                  preview_index=args.index, visible_edges_or_centers=projected)
    write_json(args.work_dir / 'check.json', report)
    print(f'Preview GT counts per view: {projected}')
    if len(ds.records[args.index][2]) and not sum(projected.values()):
        print('WARNING: no boxes visible in any camera. Check calibration and coordinate axes.')


def draw_training(ds, cfg, item, work):
    """Use actual input tensors, including per-view image and shared BEV transforms."""
    h, w = ds.input_size
    cols = min(3, len(ds.cameras))
    rows = math.ceil(len(ds.cameras) / cols)
    width = max(560, cols * (w + 8) + 8)
    canvas = np.full((rows * (h + 34) + 44, width, 3), (27, 18, 12), np.uint8)
    depth = item.get('depth_target')
    boxes = public_boxes(item['gt_bboxes_3d']) if 'gt_bboxes_3d' in item else []
    for i, name in enumerate(ds.cameras):
        rgb = item['img'][i].numpy().transpose(1, 2, 0)
        rgb = rgb * [58.395, 57.12, 57.375] + [123.675, 116.28, 103.53]
        view = np.ascontiguousarray(np.clip(rgb[:, :, ::-1], 0, 255), dtype=np.uint8)
        if depth is not None:
            labels = depth[i].numpy()
            ys = np.linspace(0, h - 1, len(labels)).round().astype(int)
            xs = np.linspace(0, w - 1, labels.shape[1]).round().astype(int)
            for y, x in np.argwhere(labels >= 0):
                ratio = labels[y, x] * cfg.depth[2] / (cfg.depth[1] - cfg.depth[0])
                color = (int(255 * ratio), 155, int(255 * (1 - ratio)))
                cv2.circle(view, (xs[x], ys[y]), 2, color, -1, cv2.LINE_AA)
        draw_camera(view, boxes, GT, item['intrinsics'][i].numpy(), item['cam2lidar'][i].numpy())
        top, left = (i // cols) * (h + 34) + 28, (i % cols) * (w + 8) + 8
        canvas[top:top + h, left:left + w] = view
        put(canvas, name, (left, top - 8))
    legend = 'Depth bins (camera Z)    orange = near    blue = far' if depth is not None else 'Depth off'
    if len(boxes):
        legend += '    /    green = GT boxes'
    put(canvas, legend, (8, len(canvas) - 16), LIGHT, .44)
    if not cv2.imwrite(str(work / 'train_preview.jpg'), canvas):
        raise IOError('Failed to write training preview')
    if 'occ' in item and ds.semantic:
        from .semantic_report import draw_semantic
        draw_semantic(work / 'occ_supervision.png', [(item['occ_reference'], 'Current scan'),
                                                     (item['occ'].numpy(), 'Training target')])
    elif 'occ' in item:
        from .occupancy import draw_occupancy
        draw_occupancy(work / 'occ_supervision.png', item['occ_reference'], item['occ'].numpy(),
                       training_preview=True, three=ds.three)


def check_training(ds, cfg, args):
    counts = Counter()
    for i in range(len(ds)):
        if i == args.index and args.task == 'occ':
            item = ds.training_preview(i)
        else:
            item = ds[i]
        if 'depth_target' in item:
            depth = item['depth_target']
            counts['valid_depth'] += int((depth >= 0).sum())
            counts['depth_cells'] += depth.numel()
        if 'occ' in item:
            counts.update(item['img_metas']['occ_stats'])
            counts['voxels'] += item['occ'].numel()
            if ds.semantic:
                from .taxonomy import SEMANTIC_CLASSES, FREE
                histogram = np.bincount(item['occ'].numpy().ravel(), minlength=256)
                counts.update(dict(zip(SEMANTIC_CLASSES, histogram[:18].tolist())))
                counts['occupied'] += int(histogram[:FREE].sum())
            else:
                ground = int((item['occ'] == 1).sum())
                obstacle = int((item['occ'] == 2).sum())
                counts['occupied'] += ground + obstacle
                if ds.three:
                    counts['ground'] += ground
                    counts['obstacle'] += obstacle
            counts['observed'] += int((item['occ'] != 255).sum())
        if i == args.index:
            draw_training(ds, cfg, item, args.work_dir)
    if counts['voxels']:
        known = counts['reference_free'] + counts['reference_occupied']
        counts['reference_coverage'] = known / counts['voxels']
        counts['training_coverage'] = counts['observed'] / counts['voxels']
    if counts['depth_cells'] and not counts['valid_depth']:
        print('WARNING: no valid depth targets. Check camera calibration, units and depth bounds.')
    report = dict(stats=dict(ds.stats), seed=args.seed, index=args.index, counts=dict(counts),
                  cameras=ds.cameras, supervision_cameras=ds.supervision_cameras,
                  aug_profile=cfg.get('aug_profile', 'custom'), grid_mask=ds.grid_mask,
                  image_aug=ds.image_aug, bev_aug=ds.bev_aug, depth=ds.depth,
                  depth_weight=cfg.get('depth_weight', 0.) if ds.depth else 0.)
    if args.task == 'occ' and ds.semantic:
        report.update(occ_mask=ds.occ_mask, source_confidence=ds.confidence.tolist())
    elif args.task == 'occ':
        report.update(occ_sweeps=cfg.get('occ_sweeps', 0), history_weight=ds.history_weight,
                      fill_weight=ds.fill_weight)
    write_json(args.work_dir / 'check.json', report)
    print(dict(counts))
