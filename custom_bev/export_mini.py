"""Create a portable subset. Use the nuScenes tables only during offline conversion."""
import argparse
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from nuscenes import NuScenes
from nuscenes.eval.detection.utils import category_to_detection_name
from nuscenes.utils.splits import create_splits_scenes

from .geometry import read_json, transform, write_json
from .ground import lidarseg_hits
from .taxonomy import SEMANTIC_CLASSES, lidarseg_lut

CAMERAS = ('CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
           'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT')


def sensor_pose(nusc, data):
    pose = nusc.get('ego_pose', data['ego_pose_token'])
    calib = nusc.get('calibrated_sensor', data['calibrated_sensor_token'])
    return transform(pose) @ transform(calib), calib


def export_history(nusc, lidar, world_to_lidar, out, scene, count):
    """Keep the original scan and its origin. Only past LIDAR_TOP records."""
    sweeps = []
    previous = lidar['prev']
    while previous and len(sweeps) < count:
        data = nusc.get('sample_data', previous)
        sample = nusc.get('sample', data['sample_token'])
        if nusc.get('scene', sample['scene_token'])['name'] != scene:
            break
        stamp = data['timestamp']
        path = f'sweeps/{stamp}.bin'
        ann = f'sweeps/{stamp}.json'
        path_src, boxes, _ = nusc.get_sample_data(previous)
        (out / 'sweeps').mkdir(exist_ok=True)
        shutil.copyfile(path_src, out / path)
        # get_sample_data interpolates boxes at the sweep time in that LiDAR frame.
        masks = []
        for box in boxes:
            heading = box.orientation.rotation_matrix[:, 0]
            masks.append(dict(translation=box.center.tolist(), size=box.wlh[[1, 0, 2]].tolist(),
                              yaw=float(np.arctan2(heading[1], heading[0]))))
        write_json(out / ann, masks)
        relative = world_to_lidar @ sensor_pose(nusc, data)[0]
        sweeps.append(dict(timestamp=stamp, scene=scene, split='train', lidar=path,
                           anns=ann, sweep2lidar=relative.tolist()))
        previous = data['prev']
    return sweeps


class LidarsegExport:
    """The expansion may reside outside the original, read-only nuScenes root."""
    def __init__(self, root, version, out):
        self.root = root
        self.out = out
        table = root / version
        if not (table / 'lidarseg.json').is_file():
            raise ValueError(f'Missing {table}/lidarseg.json. Install the lidarseg expansion or set --lidarseg-root')
        self.names = {r['index']: r['name'] for r in read_json(table / 'category.json')}
        self.lut = lidarseg_lut(self.names)
        rows = read_json(table / 'lidarseg.json')
        self.paths = {r['sample_data_token']: r['filename'] for r in rows}
        if len(self.paths) != len(rows):
            raise ValueError('Duplicate lidarseg sample_data_token')
        write_json(out / 'lidarseg_classes.json', dict(raw=self.names, semantic=SEMANTIC_CLASSES,
                                                      raw_to_semantic=self.lut.tolist()))

    def export(self, nusc, sample, split, scene):
        token = sample['data']['LIDAR_TOP']
        lidar = nusc.get('sample_data', token)
        pose = sensor_pose(nusc, lidar)[0]
        inv = np.linalg.inv(pose)
        base = 'lidar/' + token
        frame = dict(scene=scene, split=split, timestamp=sample['timestamp'], sample_token=sample['token'],
                     lidar_token=token, lidar=base+'.bin', lidar2world=pose.tolist(),
                     lidarseg=base+'.lidarseg.bin', point_labels=base+'.hits.npy',
                     point_semantics=base+'.semantic.npy', occ_boxes=base+'.tracks.json')
        cloud = Path(nusc.dataroot) / lidar['filename']
        raw = np.fromfile(str(self.root / self.paths[token]), dtype=np.uint8)
        if not len(raw) or raw.size * 20 != cloud.stat().st_size or raw.max() >= len(self.lut):
            raise ValueError(f'{token}: wrong lidarseg class or point count for LIDAR_TOP')
        shutil.copyfile(cloud, self.out / frame['lidar'])
        raw.tofile(str(self.out / frame['lidarseg']))
        np.save(str(self.out / frame['point_labels']), lidarseg_hits(raw, self.names))
        np.save(str(self.out / frame['point_semantics']), self.lut[raw])
        tracks = []
        for ann_token in sample['anns']:
            ann = nusc.get('sample_annotation', ann_token)
            local = inv @ transform(ann)
            tracks.append(dict(track_id=ann['instance_token'], category=ann['category_name'],
                               box2lidar=local.tolist(), size=[ann['size'][1], ann['size'][0], ann['size'][2]]))
        write_json(self.out / frame['occ_boxes'], tracks)
        return frame


def convert_frame(nusc, sample, out, split, scene, sweeps=0, scan=None):
    stamp = sample['timestamp']
    frame = dict(scene=scene, split=split, timestamp=stamp, cams={},
                 calib=f'calib/{stamp}.json', anns=f'labels/{stamp}.json',
                 lidar=f'lidar/{stamp}.bin')
    lidar = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
    world_to_lidar = np.linalg.inv(sensor_pose(nusc, lidar)[0])
    if scan is not None:
        frame.update(scan)
    else:
        shutil.copyfile(Path(nusc.dataroot) / lidar['filename'], out / frame['lidar'])
    if sweeps and split == 'train':
        frame['sweeps'] = export_history(nusc, lidar, world_to_lidar, out, scene, sweeps)
    calibration = {}
    for name in CAMERAS:
        data = nusc.get('sample_data', sample['data'][name])
        # The camera and LiDAR have different acquisition times.
        cam_to_world, calib = sensor_pose(nusc, data)
        calibration[name] = {
            'camera_intrinsic': calib['camera_intrinsic'],
            'cam2lidar': (world_to_lidar @ cam_to_world).tolist(),
        }
        dest = f'cams/{name}/{stamp}.jpg'
        frame['cams'][name] = dest
        shutil.copyfile(Path(nusc.dataroot) / data['filename'], out / dest)
    write_json(out / frame['calib'], calibration)

    objects = sample_boxes(nusc, sample, world_to_lidar)
    write_json(out / frame['anns'], objects)
    return frame, len(objects)


def sample_boxes(nusc, sample, world_to_lidar, with_tracks=False):
    objects = []
    for token in sample['anns']:
        ann = nusc.get('sample_annotation', token)
        category = category_to_detection_name(ann['category_name'])
        if category is None or ann['num_lidar_pts'] + ann['num_radar_pts'] == 0:
            continue
        box = nusc.get_box(token)
        center = world_to_lidar @ np.r_[box.center, 1.]
        # nuScenes' length axis is local +X. Store an upright box.
        heading = world_to_lidar[:3, :3] @ box.orientation.rotation_matrix[:, 0]
        velocity = nusc.box_velocity(token)
        vxy = None
        if np.isfinite(velocity[:2]).all():
            vxy = (world_to_lidar[:3, :3] @ np.r_[velocity[:2], 0.])[:2].tolist()
        attrs = ann['attribute_tokens']
        if len(attrs) > 1:
            raise ValueError(f'Multiple attributes on {token}')
        objects.append(dict(category=category, translation=center[:3].tolist(),
                            size=box.wlh[[1, 0, 2]].tolist(),
                            yaw=float(np.arctan2(heading[1], heading[0])),
                            attribute_name=nusc.get('attribute', attrs[0])['name'] if attrs else None,
                            velocity=vxy))
        if with_tracks:
            # Stable within this export, without leaking table references.
            objects[-1]['track_id'] = nusc.getind('instance', ann['instance_token'])
    return objects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('../VAD/data/nuscenes'))
    parser.add_argument('--data', type=Path, default=Path('data/mini'))
    parser.add_argument('--per-scene', type=int, default=4, help='0 selects every keyframe')
    parser.add_argument('--sweeps', type=int, default=0, help='past scans per train frame for OCC')
    parser.add_argument('--version', choices=['v1.0-mini', 'v1.0-trainval'], default='v1.0-mini')
    parser.add_argument('--lidarseg', action='store_true', help='retain raw 32 IDs, occupancy semantics and track poses')
    parser.add_argument('--lidarseg-root', type=Path, help='optional separate expansion root')
    parser.add_argument('--with-context', action='store_true', help='export all labelled keyframe scans for fusion')
    args = parser.parse_args()
    out = args.data
    if min(args.per_scene, args.sweeps) < 0:
        parser.error('--per-scene and --sweeps must be >= 0')
    if out.exists() and any(out.iterdir()):
        parser.error(f'{out} is non-empty. Choose a new --data directory to export.')
    if (args.with_context or args.lidarseg_root) and not args.lidarseg:
        parser.error('--with-context and --lidarseg-root require --lidarseg')
    nusc = NuScenes(version=args.version, dataroot=str(args.source), verbose=False)
    prefix = 'mini_' if args.version == 'v1.0-mini' else ''
    split_names = create_splits_scenes()
    train_scenes, val_scenes = split_names[prefix+'train'], split_names[prefix+'val']
    exporter = LidarsegExport(args.lidarseg_root or args.source, args.version, out) if args.lidarseg else None
    context = []
    for directory in ['lidar'] + [f'cams/{name}' for name in CAMERAS]:
        (out / directory).mkdir(parents=True, exist_ok=True)
    frames = []
    counts = Counter()
    for scene in nusc.scene:
        name = scene['name']
        if name not in train_scenes + val_scenes:
            continue
        split = 'train' if name in train_scenes else 'val'
        records = sorted((s for s in nusc.sample if s['scene_token'] == scene['token']),
                         key=lambda s: s['timestamp'])
        n = min(args.per_scene or len(records), len(records))
        selected = set(np.linspace(0, len(records) - 1, n, dtype=int))
        for i, sample in enumerate(records):
            if i not in selected and not args.with_context:
                continue
            scan = exporter.export(nusc, sample, split, name) if exporter else None
            if args.with_context:
                context.append(scan)
            if i not in selected:
                continue
            frame, count = convert_frame(nusc, sample, out, split, name, args.sweeps, scan)
            counts['sweeps'] += len(frame.get('sweeps', []))
            frames.append(frame)
            counts[split + '_boxes'] += count
            counts[split + '_frames'] += 1
        print(f'{split:5} {name}: {n} frames')
    if not counts['train_frames'] or not counts['val_frames']:
        raise RuntimeError('Expected both mini_train and mini_val scenes')
    if (args.source / 'LICENSE').exists():
        shutil.copyfile(args.source / 'LICENSE', out / 'LICENSE')
    if context:
        write_json(out / 'occ_scans.json', context)
        counts['labelled_keyframes'] = len(context)
    write_json(out / 'frames.json', frames)
    print(f'Exported {out}: {dict(counts)}')


if __name__ == '__main__':
    main()
