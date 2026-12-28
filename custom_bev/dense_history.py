"""Past-only scan selection for the simple Ego manifest."""
from collections import defaultdict
import numpy as np

from .geometry import rigid_matrix


def training_history(root, frames, limit, max_age_us):
    """Yield (source, source LiDAR -> reference LiDAR) for each training row.

    Embedded sweeps are direct transforms. For a continuous capture, link
    consecutive LiDAR poses within a scene instead. Never assume identity motion.
    """
    if limit < 0 or max_age_us <= 0:
        raise ValueError('Invalid history window')
    links, paths, scenes, latest = {}, {}, {}, {}

    def register(row, scene, split):
        stamp = int(row['timestamp'])
        path = (root / row['lidar']).resolve()
        key = (scene, split, stamp)
        if paths.setdefault(path, key) != key:
            raise ValueError(f'{path}: same scan occurs at different times or in different partitions')
        if scene and scenes.setdefault(scene, split) != split:
            raise ValueError('Cannot share a scene across splits')
        return path

    for f in sorted(frames, key=lambda row: int(row['timestamp'])):
        scene, split = f.get('scene'), f.get('split', 'train')
        if f.get('lidar'):
            register(f, scene, split)
        if split != 'train' or not scene:
            continue
        prev = latest.get(scene)
        latest[scene] = f
        if prev is None:
            continue
        if int(prev['timestamp']) >= int(f['timestamp']):
            raise ValueError('Expected increasing timestamps within a scene')
        if 'curr2prev' in f:
            pose = np.linalg.inv(rigid_matrix(f['curr2prev'], 'curr2prev'))
        elif 'lidar2world' in f and 'lidar2world' in prev:
            pose = np.linalg.solve(rigid_matrix(f['lidar2world'], 'lidar2world'),
                                   rigid_matrix(prev['lidar2world'], 'lidar2world'))
        else:
            continue
        links[scene, int(f['timestamp'])] = prev, pose

    output = defaultdict(list)
    if not limit:
        return output
    for frame in frames:
        scene, stamp = frame.get('scene'), int(frame['timestamp'])
        key = (scene, stamp)
        if frame.get('split', 'train') != 'train':
            continue
        if frame.get('sweeps'):
            stamps = set()
            for scan in sorted(frame['sweeps'], key=lambda s: int(s['timestamp']), reverse=True):
                past = int(scan['timestamp'])
                if past >= stamp or past in stamps:
                    raise ValueError('Expected distinct, strictly earlier sweeps')
                if scan.get('scene', scene) != scene or scan.get('split', 'train') != 'train':
                    raise ValueError('History must stay in the same training scene')
                register(scan, scene, 'train')
                stamps.add(past)
                pose = rigid_matrix(scan['sweep2lidar'], 'sweep2lidar')
                if stamp - past <= max_age_us and len(output[key]) < limit:
                    output[key].append((scan, pose))
        else:
            cursor, matrix = key, np.eye(4)
            while cursor in links and len(output[key]) < limit:
                prev, pose = links[cursor]
                cursor = (scene, int(prev['timestamp']))
                if stamp - cursor[1] > max_age_us:
                    break
                matrix = matrix @ pose
                output[key].append((prev, matrix))
    return output
