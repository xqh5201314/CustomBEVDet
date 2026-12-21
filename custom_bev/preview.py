"""Project the exact 3D labels used by the loader. LiDAR points are optional."""
import math

import cv2
import numpy as np

from .cloud import read_points
from .dataset import load_image
from .geometry import corners, write_json

GT, PRED = (94, 235, 94), (35, 144, 255)
LIGHT, MUTED = (245, 245, 240), (190, 172, 151)
EDGES = [(j + i, j + (i + 1) % 4) for j in (0, 4) for i in range(4)]
EDGES += [(i, i + 4) for i in range(4)]


def put(image, text, pos, color=LIGHT, scale=0.5):
    cv2.putText(image, str(text), pos, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, 1, cv2.LINE_AA)


def project(xyz, k, cam2lidar):
    camera = (xyz - cam2lidar[:3, 3]) @ cam2lidar[:3, :3]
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
            points = read_points(lidar, args.lidar_dim)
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
