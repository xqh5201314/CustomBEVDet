"""Optional, compact per-epoch validation snapshots for the visual report."""
from collections import Counter

import numpy as np
import torch

from .dataset import public_boxes
from .detection_metrics import score_dataset
from .evaluate import match, metrics, objects
from .geometry import write_json
from .occ_metrics import confusion, decode_occupancy, occ_summary


class ValidationRecorder:
    def __init__(self, work, epoch, dataset, supervised, persist=True):
        self.base = work / 'epochs' / f'{epoch:03d}'
        self.persist = persist
        self.seen = 0
        if persist:
            self.base.parent.mkdir(exist_ok=True, parents=True)
        self.dataset = dataset
        self.supervised = supervised
        self.counts = Counter()
        self.frames = []
        self.occ_matrix = None

    @torch.no_grad()
    def update(self, model, batch):
        # The regular loss path mutates the head tensors. Use a fresh image-only
        # forward pass in eval mode, without altering optimizer or running stats.
        inputs = {k: batch[k] for k in ('img', 'intrinsics', 'cam2lidar', 'img_metas')}
        results = model(return_loss=False, **inputs)
        for i, (meta, result) in enumerate(zip(batch['img_metas'], results)):
            idx = meta['index']
            if idx != self.seen:
                raise ValueError('Recording requires unshuffled validation frames')
            self.seen += 1
            frame, _, gt, labels = self.dataset.records[idx]
            if 'occ' in batch:
                target = batch['occ'][i].cpu().numpy()
                score = result.cpu().numpy()
                pred = decode_occupancy(score)
                if self.occ_matrix is None:
                    n = score.shape[0] if score.ndim == 4 else 2
                    self.occ_matrix = np.zeros((n, n), np.int64)
                self.occ_matrix += confusion(target, pred, len(self.occ_matrix))
                if not self.persist:
                    continue
                pred[target == 255] = 255
                self.frames.append((meta['timestamp'], pred, target))
            else:
                boxes = public_boxes(result['boxes_3d'])
                classes = result['labels_3d'].cpu().numpy()
                scores = result['scores_3d'].cpu().numpy()
                if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
                    raise FloatingPointError('Non-finite box prediction')
                if getattr(self.dataset, 'supervision_cameras', None):
                    boxes, classes, scores = self.dataset.filter_predictions(idx, boxes, classes, scores)
                if not self.supervised['yaw']:
                    boxes[:, 6] = np.nan
                if not self.supervised['velocity']:
                    boxes[:, 7:] = np.nan
                self.counts.update(match(gt, labels, boxes, classes, scores))
                self.frames.append(dict(timestamp=meta['timestamp'], scene=frame.get('scene'),
                                        objects=objects(boxes, classes, scores, self.dataset.CLASSES)))

    def save(self):
        if self.seen != len(self.dataset):
            raise ValueError('Incomplete validation pass')
        if self.occ_matrix is not None:
            if not self.persist:
                return occ_summary(self.occ_matrix)
            stamp, pred, target = zip(*self.frames)
            np.savez_compressed(str(self.base) + '.npz', timestamp=stamp, pred=pred, target=target)
            return occ_summary(self.occ_matrix)
        if self.persist:
            write_json(str(self.base) + '.json', self.frames)
        report = metrics(self.counts)
        report.update(score_dataset(self.dataset, self.frames, str(self.base) + '.metrics.json' if self.persist else None))
        return report
