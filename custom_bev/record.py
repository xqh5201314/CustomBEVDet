"""Optional, compact per-epoch validation snapshots for the visual report."""
from collections import Counter

import numpy as np
import torch

from .dataset import public_boxes
from .detection_metrics import score_dataset
from .evaluate import match, metrics, objects
from .geometry import write_json


class ValidationRecorder:
    def __init__(self, work, epoch, dataset, supervised):
        self.base = work / 'epochs' / f'{epoch:03d}'
        self.base.parent.mkdir(exist_ok=True, parents=True)
        self.dataset = dataset
        self.supervised = supervised
        self.counts = Counter()
        self.frames = []

    @torch.no_grad()
    def update(self, model, batch):
        # The regular loss path mutates the head tensors. Use a fresh image-only
        # forward pass in eval mode, without altering optimizer or running stats.
        inputs = {k: batch[k] for k in ('img', 'intrinsics', 'cam2lidar', 'img_metas')}
        results = model(return_loss=False, **inputs)
        for i, (meta, result) in enumerate(zip(batch['img_metas'], results)):
            idx = meta['index']
            if idx != len(self.frames):
                raise ValueError('Recording requires unshuffled validation frames')
            frame, _, gt, labels = self.dataset.records[idx]
            if 'occ' in batch:
                target = batch['occ'][i].cpu().numpy()
                score = result.cpu().numpy()
                if not np.isfinite(score).all():
                    raise FloatingPointError('Non-finite occupancy score')
                pred = (score >= 0.5).astype(np.uint8)
                pred[target == 255] = 255
                self.counts.update(
                    tp=int(((pred == 1) & (target == 1)).sum()),
                    fp=int(((pred == 1) & (target == 0)).sum()),
                    fn=int(((pred == 0) & (target == 1)).sum()),
                    observed=int((target != 255).sum()))
                self.frames.append((meta['timestamp'], pred, target))
            else:
                boxes = public_boxes(result['boxes_3d'])
                classes = result['labels_3d'].cpu().numpy()
                scores = result['scores_3d'].cpu().numpy()
                if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
                    raise FloatingPointError('Non-finite box prediction')
                if not self.supervised['yaw']:
                    boxes[:, 6] = np.nan
                if not self.supervised['velocity']:
                    boxes[:, 7:] = np.nan
                self.counts.update(match(gt, labels, boxes, classes, scores))
                self.frames.append(dict(timestamp=meta['timestamp'], scene=frame.get('scene'),
                                        objects=objects(boxes, classes, scores, self.dataset.CLASSES)))

    def save(self):
        if len(self.frames) != len(self.dataset):
            raise ValueError('Incomplete validation pass')
        if 'observed' in self.counts:
            stamp, pred, target = zip(*self.frames)
            np.savez_compressed(str(self.base) + '.npz', timestamp=stamp, pred=pred, target=target)
            tp, fp, fn = (self.counts[k] for k in ('tp', 'fp', 'fn'))
            return dict(self.counts, occupied_iou=tp / max(1, tp + fp + fn))
        write_json(str(self.base) + '.json', self.frames)
        report = metrics(self.counts)
        report.update(score_dataset(self.dataset, self.frames, str(self.base) + '.metrics.json'))
        return report
