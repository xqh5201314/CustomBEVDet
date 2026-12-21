import base64
from types import SimpleNamespace
import zlib

import numpy as np
import torch

from custom_bev.dataset import mm_boxes
from custom_bev.geometry import write_json
from custom_bev.record import ValidationRecorder
from custom_bev.report import snapshot_data


def test_saved_snapshots_preserve_frame_and_height(tmp_path):
    frame = dict(timestamp=12, scene='sample', split='val', cams={'camera': 'x.jpg'},
                 anns='labels.json')
    write_json(tmp_path / 'frames.json', [frame])
    write_json(tmp_path / 'calib.json', {'camera': {
        'camera_intrinsic': np.eye(3).tolist(), 'cam2lidar': np.eye(4).tolist()}})
    write_json(tmp_path / 'labels.json', [
        dict(category='car', translation=[1, 0, 0], size=[4, 2, 1.5], yaw=0)])
    gt = np.array([[1, 0, 0, 4, 2, 1.5, 0., np.nan, np.nan]], np.float32)
    ds = SimpleNamespace(records=[(frame, None, gt, np.array([0]))], CLASSES=['car'])

    class Dataset:
        CLASSES = ds.CLASSES
        records = ds.records
        root = tmp_path
        split = 'val'
        pc_range = [-4., -1., -1., 5., 2., 1.]
        single_class = False

        def __len__(self):
            return 1

    batch = dict(img=None, intrinsics=None, cam2lidar=None, img_metas=[dict(index=0, timestamp=12)])
    det = ValidationRecorder(tmp_path / 'det', 1, Dataset(), dict(yaw=True, velocity=False))
    det.update(lambda **kwargs: [dict(boxes_3d=mm_boxes(np.nan_to_num(gt)), labels_3d=torch.tensor([0]),
                                      scores_3d=torch.tensor([0.7]))], batch)
    m1 = det.save()
    assert m1['matches'] == 1 and m1['mean_velocity_error_mps'] is None
    assert np.isclose(m1['mAP'], 1.) and m1['NDS'] is None
    assert (tmp_path / 'det/epochs/001.metrics.json').exists()
    # Non-byte-aligned width checks row padding in the interactive slice viewer.
    target = torch.full((1, 2, 3, 9), 255, dtype=torch.uint8)
    target[0, 0, 1, 3] = 1
    target[0, 1, 1, 3] = 0
    scores = torch.ones_like(target, dtype=torch.float32)
    batch['occ'] = target
    occ = ValidationRecorder(tmp_path / 'occ', 1, Dataset(), {})
    occ.update(lambda **kwargs: scores, batch)
    m2 = occ.save()
    assert m2['observed'] == 2 and m2['occupied_iou'] == 0.5
    cfg = dict(classes=['car'], single_class=False, input_size=[32, 32], score_threshold=0.1,
               pc_range=[-4., -1., -1., 5., 2., 1.], max_objs=10, bev_step=1.)
    settings = [dict(config=cfg, cameras=['camera'])] * 2
    histories = [[dict(epoch=1, metrics=m)] for m in (m1, m2)]
    for history in histories:
        history[0]['val'] = {'loss': 1.}
    del histories[0][0]['metrics']['mAP']
    result = snapshot_data(tmp_path, tmp_path, settings, histories, rescore=True)
    assert np.isclose(result['det'][0]['mAP'], 1.)
    assert result['det'][0]['NDS'] is None
    assert result['frames'][0]['det'][0][0][-1] == 1
    stream = zlib.decompress(base64.b64decode(result['volume']))
    bits = np.unpackbits(np.frombuffer(stream, np.uint8)).reshape(3, 1, 2, 3, 16)
    assert bits[:, 0, 0, 1, 3].tolist() == [1, 1, 1]
    assert bits[:, 0, 1, 1, 3].tolist() == [1, 0, 1]
    assert bits[:, 0, 1, 0, 3].tolist() == [0, 0, 0]
