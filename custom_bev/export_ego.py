"""One-time mini conversion. Training only sees relative paths and direct matrices."""
import argparse
from collections import Counter
from pathlib import Path
import shutil
import tempfile

import numpy as np
from nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes

from .export_mini import CAMERAS, sample_boxes, sensor_pose
from .geometry import read_json, transform, write_json
from .taxonomy import lidarseg_lut


def point_reader(root):
    table = root / 'v1.0-mini'
    mapping = lidarseg_lut({r['index']: r['name'] for r in read_json(table / 'category.json')})
    paths = {r['sample_data_token']: root / r['filename'] for r in read_json(table / 'lidarseg.json')}

    def read(token, count):
        raw = np.fromfile(str(paths[token]), np.uint8)
        if not count or len(raw) != count or raw.max() >= len(mapping):
            raise ValueError(f'Invalid point label count or IDs in {paths[token]}')
        return mapping[raw]

    return read


def write_scan(nusc, sample, out, read_points, boxes):
    """Keyframe or earlier labelled LiDAR scan. Do not copy unused camera images."""
    lidar = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
    stamp = int(lidar['timestamp'])
    # Use the physical LiDAR capture time as the reference, including for cameras.
    ego2world = transform(nusc.get('ego_pose', lidar['ego_pose_token']))
    lidar2ego = transform(nusc.get('calibrated_sensor', lidar['calibrated_sensor_token']))
    lidar2world = ego2world @ lidar2ego
    calib = dict(lidar2ego=lidar2ego.tolist())
    frame = dict(timestamp=stamp, lidar=f'lidar/{stamp}.npy')
    raw = np.fromfile(str(Path(nusc.dataroot) / lidar['filename']), '<f4').reshape(-1, 5)
    if not len(raw):
        raise ValueError(f'Empty point cloud at {stamp}')
    # Keep raw XYZ in sensor space. The reader moves it to Ego exactly once.
    np.save(str(out / frame['lidar']), raw[:, :4])
    if read_points:
        frame['point_semantics'] = f'lidar/semantics/{stamp}.npy'
        np.save(str(out / frame['point_semantics']), read_points(lidar['token'], len(raw)))
    if boxes:
        frame['anns'] = f'lidar/boxes/{stamp}.json'
        write_json(out / frame['anns'], sample_boxes(nusc, sample, np.linalg.inv(lidar2world), with_tracks=True))
    return frame, calib, ego2world, lidar2world


def write_frame(nusc, sample, scene, split, out, read_points, boxes, poses, history=0):
    frame, calib, ego2world, lidar2world = write_scan(nusc, sample, out, read_points, boxes)
    stamp = frame['timestamp']
    frame.update(scene=scene, split=split, cams={})
    for name in CAMERAS:
        data = nusc.get('sample_data', sample['data'][name])
        cam2world, intrinsic = sensor_pose(nusc, data)
        calib[name] = dict(camera_intrinsic=intrinsic['camera_intrinsic'],
                           cam2ego=np.linalg.solve(ego2world, cam2world).tolist())
        path = f'cameras/{name}/{stamp}.jpg'
        shutil.copyfile(Path(nusc.dataroot) / data['filename'], out / path)
        frame['cams'][name] = path
    if read_points:
        frame['occ18'] = f'lidar/occ18/{stamp}.npz'
    previous = sample['prev']
    if split == 'train':
        for _ in range(history):
            if not previous:
                break
            source = nusc.get('sample', previous)
            if source['scene_token'] != sample['scene_token']:
                raise ValueError('History crossed a scene boundary')
            scan, _, _, matrix = write_scan(nusc, source, out, read_points, boxes)
            scan['sweep2lidar'] = np.linalg.solve(lidar2world, matrix).tolist()
            frame.setdefault('sweeps', []).append(scan)
            previous = source['prev']
    if poses:
        frame['lidar2world'] = lidar2world.tolist()
    return frame, calib


def convert(args, out):
    nusc = NuScenes(version='v1.0-mini', dataroot=str(args.source), verbose=False)
    splits = create_splits_scenes()
    read_points = point_reader(args.lidarseg_root) if args.lidarseg_root else None
    for name in CAMERAS:
        (out / 'cameras' / name).mkdir(parents=True)
    (out / 'lidar').mkdir()
    if read_points:
        (out / 'lidar/semantics').mkdir()
    frames, calibrations = [], {}
    for scene in nusc.scene:
        name = scene['name']
        if name not in splits['mini_train'] and name not in splits['mini_val']:
            continue
        split = 'train' if name in splits['mini_train'] else 'val'
        samples = sorted((s for s in nusc.sample if s['scene_token'] == scene['token']),
                         key=lambda s: s['timestamp'])
        count = min(args.per_scene or len(samples), len(samples))
        for index in np.linspace(0, len(samples) - 1, count, dtype=int):
            f, cal = write_frame(nusc, samples[index], name, split, out,
                                 read_points, args.boxes, args.poses, args.history)
            key = str(f['timestamp'])
            if key in calibrations:
                raise ValueError(f'Duplicate LiDAR time {key}')
            frames.append(f)
            calibrations[key] = cal
    if not frames:
        raise ValueError('No mini samples found')
    # A rigid, synchronized rig only needs one flat calib.json. Mini has several
    # rigs and time-dependent effective camera extrinsics, all kept in one file.
    first = next(iter(calibrations.values()))
    write_json(out / 'calib.json', first if all(c == first for c in calibrations.values())
               else dict(by_timestamp=calibrations))
    write_json(out / 'frames.json', frames)
    return dict(Counter(f['split'] for f in frames))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('../VAD/data/nuscenes'))
    parser.add_argument('--data', type=Path, default=Path('data/my_car'))
    parser.add_argument('--per-scene', type=int, default=4, help='0 exports all keyframes')
    parser.add_argument('--lidarseg-root', type=Path, help='Optional semantic point labels')
    parser.add_argument('--poses', action='store_true', help='Include LiDAR poses for temporal training')
    parser.add_argument('--boxes', action='store_true', help='Include optional LiDAR-frame detection JSON')
    parser.add_argument('--history', type=int, default=0,
                        help='Also copy N preceding consecutive keyframe scans for each training frame')
    args = parser.parse_args()
    if args.per_scene < 0 or args.history < 0:
        parser.error('--per-scene and --history must be nonnegative')
    out = args.data.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error(f'Choose an empty output directory: {out}')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(out.parent)) as tmp:
        stage = Path(tmp) / 'dataset'
        counts = convert(args, stage)
        stage.replace(out)
    print(f'{out} {counts} (Ego, raw XYZI, timestamps in microseconds)')


if __name__ == '__main__':
    main()
