"""Ray-based binary or three-class LiDAR targets and image-only inference."""
import cv2
import numpy as np
import torch
from mmdet.datasets import DATASETS
from mmdet3d.models import build_detector
from numba import njit

from .augmentation import transform_boxes, transform_points
from .dataset import LidarFrameDataset, manifest, to_device
from .geometry import read_box, read_json, rigid_matrix, write_json
from .model import detector_config, grid_shape
from .occ_metrics import THREE_CLASSES, confusion, decode_occupancy, occ_summary
from .taxonomy import SEMANTIC_CLASSES
from .cloud import read_scan
from .ground import ground_hits
from .preview import put
from .train import loader
from .views import mask_voxels


@njit
def ray_labels(xyz, lower, step, shape, origin=(0., 0., 0.), min_range=1., hit_classes=None):
    """Sample unit rays at half the minimum cell size, terminating at the hit.

    Only traversed cells are free. A hit overrides other rays crossing its cell.
    0 free, 1 surface (ground in three-class mode), 2 obstacle, 255 unknown.
    A mixed endpoint voxel is an obstacle, independent of return order.
    """
    nx, ny, nz = shape
    labels = np.full((nz, ny, nx), 255, dtype=np.uint8)
    stride = 0.5 * min(step[0], step[1], step[2])
    for row in range(xyz.shape[0]):
        label = 1 if hit_classes is None else int(hit_classes[row])
        if label == 255:
            continue  # an invalid return cannot certify free space either
        x = xyz[row, 0] - origin[0]
        y = xyz[row, 1] - origin[1]
        z = xyz[row, 2] - origin[2]
        length = np.sqrt(x*x + y*y + z*z)
        if length < min_range:
            continue
        samples = int(np.ceil(length / stride))
        entered = False  # A previous sensor origin may be outside the current grid.
        for i in range(samples + 1):
            t = i / samples
            ix = int(np.floor((origin[0] + t*x - lower[0]) / step[0]))
            iy = int(np.floor((origin[1] + t*y - lower[1]) / step[1]))
            iz = int(np.floor((origin[2] + t*z - lower[2]) / step[2]))
            if ix < 0 or ix >= nx or iy < 0 or iy >= ny or iz < 0 or iz >= nz:
                if entered:
                    break
                continue
            entered = True
            if i == samples:
                if labels[iz, iy, ix] == 255 or labels[iz, iy, ix] < label:
                    labels[iz, iy, ix] = label
            elif labels[iz, iy, ix] == 255:
                labels[iz, iy, ix] = 0
    return labels


def surface_gaps(reference, label=1):
    """One non-recursive pass. Require two opposing pairs of measured hits."""
    hit = np.pad(reference == label, 1)
    pairs = np.zeros_like(reference)

    def shifted(offset):
        slices = tuple(slice(1 + d, 1 + d + n) for d, n in zip(offset, reference.shape))
        return hit[slices]

    for offset in np.ndindex(3, 3, 3):
        direction = tuple(k - 1 for k in offset)
        if direction > (0, 0, 0):  # 13 distinct lines through a voxel
            pairs += shifted(direction) & shifted(tuple(-d for d in direction))
    return (reference == 255) & (pairs >= 2)


@njit
def inside_boxes(points, boxes, padding):
    """Conservative foreground mask, in the coordinate system of the boxes."""
    mask = np.zeros(len(points), np.bool_)
    for j in range(len(boxes)):
        box = boxes[j]
        hx, hy, hz = box[3] / 2 + padding, box[4] / 2 + padding, box[5] / 2 + padding
        c, s = np.cos(box[6]), np.sin(box[6])
        for i in range(len(points)):
            if abs(points[i, 2] - box[2]) > hz:
                continue
            x, y = points[i, 0] - box[0], points[i, 1] - box[1]
            if np.isnan(box[6]):
                mask[i] |= x*x + y*y <= hx*hx + hy*hy
            else:
                mask[i] |= abs(c*x + s*y) <= hx and abs(c*y - s*x) <= hy
    return mask


def merge_occupancy(reference, history, history_weight, fill_weight, blocked=None, source=None):
    """Current measurement > unambiguous history > local surface hypothesis."""
    target = reference.copy()
    weight = (reference != 255).astype(np.float32)
    seen = np.full_like(reference, 255)
    conflict = np.zeros_like(reference, bool)
    count = 0
    for labels in history:
        conflict |= (seen != 255) & (labels != 255) & (labels != seen)
        np.minimum(seen, labels, out=seen)
        count += 1
    extra = (reference == 255) & (seen != 255) & ~conflict
    if blocked is not None:
        extra &= ~blocked
    target[extra] = seen[extra]
    weight[extra] = history_weight
    if source is not None:
        source[extra] = 2
    filled = 0
    if fill_weight:
        ground = surface_gaps(reference)
        obstacle = surface_gaps(reference, 2) if (reference == 2).any() else np.zeros_like(ground)
        gaps = (ground ^ obstacle) & (seen == 255)
        target[gaps] = 1 + obstacle[gaps]
        weight[gaps] = fill_weight
        if source is not None:
            source[gaps] = 4
        filled = int(gaps.sum())
    stats = dict(reference_free=int((reference == 0).sum()),
                 reference_occupied=int(((reference == 1) | (reference == 2)).sum()), sweeps_used=count,
                 history_free=int((extra & (seen == 0)).sum()),
                 history_occupied=int((extra & (seen > 0)).sum()), surface_filled=filled)
    return target, weight, stats


def scan_time(scan):
    stamp = scan['timestamp']
    if isinstance(stamp, int):
        return stamp
    stamp = float(stamp)
    if not np.isfinite(stamp):
        raise ValueError('Expected a finite timestamp for OCC sweeps')
    return stamp


def history_for(frame, limit, root, sources):
    """Validate metadata before opening any extra clouds, including split isolation."""
    stamps, paths, history = set(), set(), []
    for sweep in frame.get('sweeps', []):
        stamp = scan_time(sweep)
        path = (root / sweep['lidar']).resolve()
        if (stamp >= scan_time(frame) or stamp in stamps or path in paths
                or path == (root / frame['lidar']).resolve()):
            raise ValueError('OCC sweeps must be distinct scans strictly before the reference')
        scene = frame.get('scene')
        if (sweep.get('scene', scene) != scene or sweep.get('split', 'train') != 'train'
                or sources.get(path, ('train', scene, stamp)) != ('train', scene, stamp)):
            raise ValueError('OCC sweeps must be from the same training scene')
        pose = rigid_matrix(sweep.get('sweep2lidar'), 'sweep2lidar')
        history.append((sweep, pose))
        stamps.add(stamp)
        paths.add(path)
    return sorted(history, key=lambda pair: scan_time(pair[0]), reverse=True)[:limit]


@DATASETS.register_module()
class RayOccupancyDataset(LidarFrameDataset):
    semantic = False

    def __init__(self, bev_step, z_bins, lidar_dim, inference=False, occ_sweeps=0,
                 history_weight=0.5, fill_weight=0., occ_mode='binary', sensor_height=None,
                 ground_tolerance=.18, dense_occ=False, max_age_us=2000000,
                 ground_radius=1.6, **kwargs):
        super().__init__(inference=inference, with_boxes=False, lidar_dim=lidar_dim, **kwargs)
        self.with_target = not inference
        if occ_mode not in ('binary', 'three'):
            raise ValueError('Expected occ_mode binary or three')
        if (sensor_height is not None and not 0 < sensor_height < np.inf
                or not 0 < ground_tolerance < np.inf):
            raise ValueError('Expected positive finite sensor_height and ground_tolerance')
        self.three = occ_mode == 'three'
        self.sensor_height = sensor_height
        self.ground_tolerance = ground_tolerance
        if occ_sweeps < 0 or not 0 < history_weight <= 1 or not 0 <= fill_weight <= 1:
            raise ValueError('Invalid occ_sweeps, history_weight or fill_weight')
        self.history_weight = history_weight
        self.fill_weight = fill_weight if self.training else 0.
        self.history = {}
        pc = kwargs['pc_range']
        if z_bins <= 0 or any(not pc[i] <= 0 < pc[i + 3] for i in range(3)):
            raise ValueError('Use a positive z_bins and a range containing the reference origin')
        self.lower = np.array(pc[:3], np.float64)
        self.step = np.array([bev_step, bev_step, (pc[5] - pc[2]) / z_bins])
        self.shape = tuple(grid_shape(pc, bev_step) + [z_bins])
        self.stats['shape_xyz'] = self.shape
        if not inference:
            for frame, *_ in self.records:
                if not frame.get('lidar') or not (self.root / frame['lidar']).is_file():
                    raise ValueError(f'{frame["timestamp"]}: OCC supervision needs a LiDAR cloud')
                if self.three:
                    self.stats['point_label_frames' if self._label_path(frame) else 'geometry_frames'] += 1
        self.dense_occ = self.training and dense_occ
        self.ground_radius = ground_radius
        if self.dense_occ:
            from .dense_history import training_history
            if not self.three or self.coordinate_frame != 'ego':
                raise ValueError('Dense ray targets require --occ-mode three and an Ego grid')
            timelines = training_history(self.root, manifest(self.root), occ_sweeps, max_age_us)
            for i, (frame, *_) in enumerate(self.records):
                scans = timelines.get((frame.get('scene'), int(frame['timestamp'])))
                if scans:
                    self.history[i] = scans
                    self.stats['sweeps'] += len(scans)
            if occ_sweeps and not self.history:
                print('WARNING: no usable history. Check scene, motion and time gaps. Using current ground only.')
        elif self.training and occ_sweeps and any(r[0].get('sweeps') for r in self.records):
            sources = {}
            for f in manifest(self.root):
                if not f.get('lidar'):
                    continue
                path = (self.root / f['lidar']).resolve()
                entry = (f.get('split', 'train'), f.get('scene'), scan_time(f))
                if sources.setdefault(path, entry) != entry:
                    raise ValueError(f'Duplicate reference cloud in frames.json: {path}')
            for i, (frame, *_) in enumerate(self.records):
                scans = history_for(frame, occ_sweeps, self.root, sources)
                if scans:
                    self.history[i] = scans
                    self.stats['sweeps'] += len(scans)

    def _label_path(self, frame):
        if self.three and self.with_target and frame.get('point_labels'):
            return self.root / frame['point_labels']

    def _classify(self, points, hits, index, pose=None):
        if self.three and hits is None:
            # Fit in level, sensor-centred axes. The height prior is relative
            # to the sensor, so do not translate or augment these points.
            if self.coordinate_frame == 'ego':
                rotation = self.lidar_transforms[index][:3, :3]
                if pose is not None:
                    rotation = rotation @ pose[:3, :3]
                points = points @ rotation.T
            return ground_hits(points, self.sensor_height, self.ground_tolerance)
        return hits

    def _boxes(self, frame):
        objects = read_json(self.root / frame['anns']) if frame.get('anns') else []
        return np.array([read_box(obj) for obj in objects], np.float32).reshape(-1, 9)

    def _history_labels(self, index, bev, scale):
        for sweep, pose in self.history.get(index, []):
            points, hits = read_scan(self.root / sweep['lidar'], self.lidar_dim, self._label_path(sweep))
            hits = self._classify(points, hits, index)
            boxes = self._boxes(sweep)
            if len(boxes):
                keep = ~inside_boxes(points, boxes, .2)
                points = points[keep]
                if hits is not None:
                    hits = hits[keep]
            matrix = bev @ self.lidar_transforms[index] @ pose
            yield ray_labels(transform_points(points, matrix), self.lower, self.step,
                             self.shape, matrix[:3, 3], scale, hits)

    def _foreground(self, frame, reference, bev, scale):
        boxes = self._boxes(frame)
        if not len(boxes):
            return None
        unknown = np.argwhere(reference == 255)
        centers = self.lower + (unknown[:, ::-1] + .5) * self.step
        mask = inside_boxes(centers, transform_boxes(boxes, bev), .2 * scale)
        blocked = np.zeros_like(reference, bool)
        blocked[tuple(unknown[mask].T)] = True
        return blocked

    def __getitem__(self, index):
        return self._item(index, preview=False)

    def training_preview(self, index):
        return self._item(index, preview=True)

    def _item(self, index, preview):
        frame = self.records[index][0]
        sample, points, bev, hits = self._sample(index, need_points=self.with_target,
                                                 point_labels=self._label_path(frame))
        if self.with_target:
            hits = self._classify(points, hits, index)
            scale = np.linalg.norm(bev[:3, 0])
            matrix = bev @ self.lidar_transforms[index]
            if self.bev_aug or self.coordinate_frame == 'ego':
                points = transform_points(points, matrix)
            target = ray_labels(points, self.lower, self.step, self.shape, matrix[:3, 3],
                                min_range=scale, hit_classes=hits)
            if not np.any((target == 1) | (target == 2)):
                raise ValueError(f'{frame["timestamp"]}: no in-range LiDAR returns')
            views = self.target_views(index, bev)
            if self.training:
                if preview:
                    sample['occ_reference'] = target
                if self.dense_occ:
                    from .dense_occ import fuse
                    target, weight, stats, source = fuse(self, index, matrix, scale, target, points, hits)
                    if preview:
                        sample['occ_source'] = source
                else:
                    blocked = self._foreground(frame, target, matrix, scale) if index in self.history else None
                    history = self._history_labels(index, bev, scale)
                    source = (target != 255).astype('u1') if views else None
                    target, weight, stats = merge_occupancy(
                        target, history, self.history_weight, self.fill_weight, blocked, source)
                sample['occ_weight'] = torch.from_numpy(weight)
                sample['img_metas']['occ_stats'] = stats
            if views:
                mask_voxels(target, self.lower, self.step, views)
                if self.training:
                    ignored = target == 255
                    weight[ignored] = 0
                    source[ignored] = 0
                    if preview:
                        sample['occ_reference'][ignored] = 255
                    # Coverage must use the same frustum for the current and fused scans.
                    history = (source == 2) | (source == 3)
                    stats.update(reference_free=int(((source == 1) & (target == 0)).sum()),
                                 reference_occupied=int(((source == 1) & (target > 0)).sum()),
                                 history_free=int((history & (target == 0)).sum()),
                                 history_occupied=int((history & (target > 0)).sum()),
                                 surface_filled=int((source == 4).sum()))
                    if self.dense_occ:
                        stats.update(static_voxels=int((source == 2).sum()),
                                     dynamic_voxels=int((source == 3).sum()))
            sample['occ'] = torch.from_numpy(target)
        return sample


def draw_occupancy(path, target, pred=None, training_preview=False, three=False):
    # Top-down map with max over Z, evaluated only on observed cells.
    panels = []
    green, orange = (94, 235, 94), (35, 144, 255)
    layers = [(target, 'LiDAR supervision', green), (pred, 'Camera prediction', orange)]
    if training_preview:
        added = np.where(target == 255, pred, 255)
        counts = f'Added    {((added == 1) | (added == 2)).sum()} hits    {(added == 0).sum()} free'
        layers = [(target, 'Current scan', green), (pred, 'Training target', green),
                  (added, counts, orange)]
    for data, title, color in layers:
        if data is None:
            continue
        tile = np.full((*data.shape[1:], 3), (27, 18, 12), np.uint8)
        tile[(data == 0).any(axis=0)] = (107, 82, 62)
        tile[(data == 1).any(axis=0)] = green if three else color
        if three:
            tile[(data == 2).any(axis=0)] = orange
        h, w = tile.shape[:2]
        tile = cv2.resize(tile[::-1], (w * 4, h * 4), interpolation=cv2.INTER_NEAREST)
        tile = cv2.copyMakeBorder(tile, 40, 0, 4, 4, cv2.BORDER_CONSTANT, value=(27, 18, 12))
        put(tile, title, (12, 25), color, 0.61)
        if three:
            tile = cv2.copyMakeBorder(tile, 0, 36, 0, 0, cv2.BORDER_CONSTANT, value=(27, 18, 12))
            for j, (name, shade) in enumerate(zip(THREE_CLASSES, [(153, 126, 108), green, orange])):
                put(tile, f'{name} {(data == j).sum()}', (12 + 152*j, len(tile)-12), shade, .48)
        panels.append(tile)
    if not cv2.imwrite(str(path), np.concatenate(panels, axis=1)):
        raise IOError(f'Failed to write {path}')


def check_occupancy(ds, args):
    if ds.semantic:
        from .semantic_report import draw_semantic
        counts = np.zeros(256, np.int64)
        for index in range(len(ds)):
            target = ds[index]['occ'].numpy()
            counts += np.bincount(target.ravel(), minlength=256)
            if index == args.index:
                draw_semantic(args.work_dir / 'occ_target.png', [(target, 'Semantic labels')])
        report = dict(ds.stats, coordinate_frame=ds.coordinate_frame, mask=ds.occ_mask,
                      counts=dict(zip(SEMANTIC_CLASSES, counts[:18].tolist())),
                      observed=int(counts[:18].sum()), ignored=int(counts[255]))
        write_json(args.work_dir / 'check.json', report)
        print(report)
        return
    counts = np.zeros(4, dtype=np.int64)
    for index in range(len(ds)):
        target = ds[index]['occ'].numpy()
        counts += [int(np.sum(target == k)) for k in (0, 1, 2, 255)]
        if index == args.index:
            draw_occupancy(args.work_dir / 'occ_target.png', target, three=ds.three)
    report = dict(ds.stats, coordinate_frame=ds.coordinate_frame, free=int(counts[0]), occupied=int(counts[1]+counts[2]), unknown=int(counts[3]))
    if ds.three:
        report.update(ground=int(counts[1]), obstacle=int(counts[2]))
    write_json(args.work_dir / 'check.json', report)
    print(report)


@torch.no_grad()
def evaluate_occupancy(ds, cfg, args, device, state):
    model = build_detector(detector_config(cfg))
    model.load_state_dict(state['state_dict'])
    model.to(device).eval()
    out = args.work_dir / f'{args.command}_voxels'
    out.mkdir(parents=True, exist_ok=True)
    names = SEMANTIC_CLASSES if ds.semantic else THREE_CLASSES if ds.three else ()
    n = len(names) or 2
    matrix = np.zeros((n, n), np.int64)
    threshold = 0.5 if args.score_threshold is None else args.score_threshold
    for batch in loader(ds, cfg):
        labels = batch.pop('occ', None)
        scores = model(return_loss=False, **to_device(batch, device)).cpu().numpy()
        for i, meta in enumerate(batch['img_metas']):
            idx = meta['index']
            pred = decode_occupancy(scores[i], threshold)
            extra = dict(prediction=pred, class_names=names) if names else {}
            if ds.views[idx]:
                # Preserve raw predictions for export comparisons. Consumers can mask
                # unsupported cells even when no LiDAR was collected at inference.
                fov = np.zeros_like(pred)
                mask_voxels(fov, ds.lower, ds.step, ds.views[idx])
                extra.update(mask_fov=fov != 255, supervision_cameras=ds.supervision_cameras)
            np.savez_compressed(str(out / f'{idx:06d}.npz'), probability=scores[i],
                                step_xyz=ds.step, lower_xyz=ds.lower, timestamp=meta['timestamp'],
                                coordinate_frame=ds.coordinate_frame, lidar_to_grid=ds.lidar_transforms[idx],
                                layout='ZYX', **extra)
            target = None if labels is None else labels[i].numpy()
            if target is not None:
                matrix += confusion(target, pred, n)
                pred[target == 255] = 255
            elif 'mask_fov' in extra:
                pred[~extra['mask_fov']] = 255
            if idx == args.index:
                path = args.work_dir / f'{args.command}.png'
                if ds.semantic:
                    from .semantic_report import draw_semantic
                    layers = [] if target is None else [(target, 'Semantic labels / '+ds.occ_mask)]
                    draw_semantic(path, layers+[(pred, 'Image prediction')])
                else:
                    draw_occupancy(path, target, pred, three=ds.three)
    print(f'{len(ds)} voxel predictions -> {out}')
    if ds.with_target:
        report = dict(epoch=state['epoch'], frames=len(ds), coordinate_frame=ds.coordinate_frame,
                      **occ_summary(matrix))
        if ds.semantic:
            report.update(mask=ds.occ_mask, mode='semantic')
        elif ds.three:
            report.update(geometry_frames=ds.stats['geometry_frames'],
                          point_label_frames=ds.stats['point_label_frames'])
        else:
            report.update(threshold=threshold)
        for short, long_name in [('tp', 'true_positive'), ('fp', 'false_positive'), ('fn', 'false_negative')]:
            report[long_name] = report.pop(short)
        write_json(args.work_dir / 'metrics.json', report)
        print(report)
