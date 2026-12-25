"""Common decoder and dataset-level voxel metrics for validation and inference."""
import numpy as np
from .taxonomy import SEMANTIC_CLASSES, FREE


THREE_CLASSES = ('free', 'ground', 'obstacle')


def decode_occupancy(score, threshold=.5):
    if not np.isfinite(score).all():
        raise FloatingPointError('Non-finite OCC probabilities')
    if score.ndim == 3:
        return (score >= threshold).astype(np.uint8)
    if score.ndim == 4 and score.shape[0] in (len(THREE_CLASSES), len(SEMANTIC_CLASSES)):
        return score.argmax(axis=0).astype(np.uint8)
    raise ValueError(f'Expected ZYX or CZYX occupancy scores, got {score.shape}')


def confusion(target, pred, classes):
    """Rows = reference, columns = prediction. Unknown is never evaluated."""
    if target.shape != pred.shape:
        raise ValueError('Mismatched occupancy grids')
    valid = target != 255
    y, p = target[valid].astype(np.int64), pred[valid].astype(np.int64)
    if ((y < 0) | (p < 0) | (y >= classes) | (p >= classes)).any():
        raise ValueError('Invalid occupancy ID on observed voxel')
    return np.bincount(classes * y + p, minlength=classes**2).reshape(classes, classes)


def occ_summary(matrix):
    """Aggregate counts before taking IoU. Omit zero-union classes from mIoU."""
    semantic = len(matrix) == len(SEMANTIC_CLASSES)
    free = FREE if semantic else 0
    hit = np.arange(len(matrix)) != free
    tp = int(matrix[np.ix_(hit, hit)].sum())
    fp = int(matrix[free, hit].sum())
    fn = int(matrix[hit, free].sum())
    report = dict(observed=int(matrix.sum()), tp=tp, fp=fp, fn=fn,
                  occupied_iou=tp / max(1, tp + fp + fn))
    if semantic or len(matrix) == 3:
        diag = matrix.diagonal()
        union = matrix.sum(0) + matrix.sum(1) - diag
        ious = [float(n / d) if d else None for n, d in zip(diag, union)]
        def mean(values):
            present = [v for v in values if v is not None]
            return sum(present) / len(present) if present else None
        if semantic:
            report.update(class_names=list(SEMANTIC_CLASSES), confusion_matrix=matrix.tolist(),
                          class_iou=dict(zip(SEMANTIC_CLASSES, ious)), free_iou=ious[FREE],
                          miou=mean(ious[:FREE]), miou_without_free=mean(ious[:FREE]),
                          miou_all=mean(ious), evaluated_classes=int((union[:FREE] > 0).sum()))
        else:
            report.update(class_names=list(THREE_CLASSES), confusion_matrix=matrix.tolist(),
                          free_iou=ious[0], ground_iou=ious[1], obstacle_iou=ious[2],
                          miou=mean(ious), miou_without_free=mean(ious[1:]))
    return report
