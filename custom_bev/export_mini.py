"""Create a portable subset. Only this module reads the nuScenes tables."""
import argparse
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from nuscenes import NuScenes
from nuscenes.eval.detection.utils import category_to_detection_name
from nuscenes.utils.splits import mini_train, mini_val

from .geometry import transform, write_json

CAMERAS = ('CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
           'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT')


def sensor_pose(nusc, data):
    pose = nusc.get('ego_pose', data['ego_pose_token'])
    calib = nusc.get('calibrated_sensor', data['calibrated_sensor_token'])
    return transform(pose) @ transform(calib), calib


def convert_frame(nusc, sample, out, split, scene):
    stamp = sample['timestamp']
    frame = dict(scene=scene, split=split, timestamp=stamp, cams={},
                 calib=f'calib/{stamp}.json', anns=f'labels/{stamp}.json',
                 lidar=f'lidar/{stamp}.bin')
    lidar = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
    world_to_lidar = np.linalg.inv(sensor_pose(nusc, lidar)[0])
    shutil.copyfile(Path(nusc.dataroot) / lidar['filename'], out / frame['lidar'])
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
    write_json(out / frame['anns'], objects)
    return frame, len(objects)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('../VAD/data/nuscenes'))
    parser.add_argument('--data', type=Path, default=Path('data/mini'))
    parser.add_argument('--per-scene', type=int, default=4, help='0 selects every keyframe')
    args = parser.parse_args()
    out = args.data
    if args.per_scene < 0:
        parser.error('--per-scene must be >= 0')
    if out.exists() and any(out.iterdir()):
        parser.error(f'{out} is non-empty. Choose a new --data directory to export.')
    nusc = NuScenes(version='v1.0-mini', dataroot=str(args.source), verbose=False)
    for directory in ['lidar'] + [f'cams/{name}' for name in CAMERAS]:
        (out / directory).mkdir(parents=True, exist_ok=True)
    frames = []
    counts = Counter()
    for scene in nusc.scene:
        name = scene['name']
        if name not in mini_train + mini_val:
            continue
        split = 'train' if name in mini_train else 'val'
        records = sorted((s for s in nusc.sample if s['scene_token'] == scene['token']),
                         key=lambda s: s['timestamp'])
        n = min(args.per_scene or len(records), len(records))
        for i in np.linspace(0, len(records) - 1, n, dtype=int):
            frame, count = convert_frame(nusc, records[i], out, split, name)
            frames.append(frame)
            counts[split + '_boxes'] += count
            counts[split + '_frames'] += 1
        print(f'{split:5} {name}: {n} frames')
    if not counts['train_frames'] or not counts['val_frames']:
        raise RuntimeError('Expected both mini_train and mini_val scenes')
    if (args.source / 'LICENSE').exists():
        shutil.copyfile(args.source / 'LICENSE', out / 'LICENSE')
    write_json(out / 'frames.json', frames)
    print(f'Exported {out}: {dict(counts)}')


if __name__ == '__main__':
    main()
