"""Hungarian assignment and final-layer detection supervision for fine tuning."""
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from . import CLASSES


def detection_loss(out, boxes, labels):
    logits, anchors, quality = out['logits'], out['boxes'][:, :10], out['quality']
    prob = logits.sigmoid()
    positive = .25 * (1 - prob).square() * F.softplus(-logits)
    negative = .75 * prob.square() * F.softplus(logits)
    target_cls = torch.zeros_like(logits)
    loss = {}
    count = len(boxes)
    if count:
        yaw = boxes[:, 6:7]
        encoded = torch.cat((boxes[:, :3], boxes[:, 3:6].log(), yaw.sin(), yaw.cos(),
                             boxes[:, 7:9]), -1)
        with torch.no_grad():
            cls_cost = (positive - negative)[:, labels]
            weights = anchors.new_tensor([2., 2., 2., .5, .5, .5])
            distance = torch.cdist(anchors[:, :6] * weights, encoded[:, :6] * weights, p=1)
            indices, gt = linear_sum_assignment((2 * cls_cost + .25 * distance).cpu().numpy())
            indices = torch.as_tensor(indices, device=logits.device)
            gt = torch.as_tensor(gt, device=logits.device)
            classes = labels[gt]
            target_cls[indices, classes] = 1
            valid = prob[indices].amax(1) > .05
            target = encoded[gt]
            weight = torch.isfinite(target).float()
            weight[:, :3] *= 2
            weight[classes == CLASSES.index('traffic_cone'), 6:8] = 0
            target = torch.nan_to_num(target)
            cosine = F.cosine_similarity(target[:, 6:8], anchors[indices, 6:8])
            reverse = (classes == CLASSES.index('barrier')) & (cosine < 0)
            target[reverse, 6:8] *= -1
        prediction = anchors[indices]
        loss['box'] = .25 * ((prediction - target).abs() * weight * valid[:, None]).sum() / count
        if quality is not None:
            center, heading = quality[indices].unbind(1)
            center_gt = (prediction[:, :3].detach() - target[:, :3]).norm(dim=-1).neg().exp()
            cns = F.binary_cross_entropy_with_logits(center, center_gt, reduction='none')
            same = (prediction[:, 6:8].detach() * target[:, 6:8]).sum(-1) > 0
            yawness = torch.where(same, F.softplus(-heading) * (-heading).sigmoid().square(),
                                  F.softplus(heading) * heading.sigmoid().square())
            loss['quality'] = ((cns + yawness * weight[:, 6]) * valid).sum() / count
    loss['cls'] = 2 * (target_cls * positive + (1-target_cls) * negative).sum() / max(count, 1)
    return loss
