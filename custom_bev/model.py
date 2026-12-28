"""A compact single-frame BEVDet implementation for MMDetection3D 0.17.1."""
import math
from contextlib import contextmanager

import torch
from mmcv import ConfigDict
from mmcv.cnn import ConvModule
from mmdet.core.bbox.builder import BBOX_CODERS
from mmdet.models import DETECTORS, LOSSES
from mmdet.models.backbones.resnet import BasicBlock
from mmdet.models.losses import L1Loss
from mmdet3d.core import circle_nms
from mmdet3d.core.bbox.coders import CenterPointBBoxCoder
from mmdet3d.models.builder import HEADS
from mmdet3d.models.dense_heads import CenterHead
from mmdet3d.models.detectors import CenterPoint
from torch import nn
from torch.nn import functional as F


@LOSSES.register_module()
class FiniteL1Loss(L1Loss):
    """The old CenterHead masks NaNs, but L1 still computes NaN * 0."""
    def forward(self, pred, target, weight=None, **kwargs):
        valid = torch.isfinite(target)
        weight = valid.float() if weight is None else weight * valid
        return super().forward(pred, target.masked_fill(~valid, 0.), weight, **kwargs)


@BBOX_CODERS.register_module()
class OrderedCenterPointBBoxCoder(CenterPointBBoxCoder):
    """Break top-K ties by larger class, then larger row-major cell index."""
    def _topk(self, scores, K=80):
        h, w = scores.shape[-2:]
        # A stable ascending sort reversed gives both keys in descending order.
        # Apply this before any pruning, including the per-class top-K in MMDet.
        values, flat = torch.sort(scores.flatten(1), stable=True)
        values, flat = values[:, -K:].flip(1), flat[:, -K:].flip(1)
        cells = flat % (h * w)
        labels = torch.div(flat, h * w, rounding_mode='floor')
        ys = torch.div(cells, w, rounding_mode='floor')
        return values, cells, labels, ys.float(), (cells % w).float()


@HEADS.register_module()
class OrderedCenterHead(CenterHead):
    """Keep the single-task CenterPoint decoder's order throughout circle NMS."""
    def get_bboxes(self, preds_dicts, img_metas, img=None, rescale=False):
        if len(preds_dicts) != 1 or self.test_cfg['nms_type'] != 'circle':
            raise ValueError('Expected one CenterHead task with circle NMS')
        p = preds_dicts[0][0]
        # Round just once to FP32 before comparing scores, also in decode.hpp.
        scores = p['heatmap'].double().sigmoid().float()
        batch = self.bbox_coder.decode(
            scores, p['rot'][:, :1], p['rot'][:, 1:2], p['height'],
            p['dim'].exp() if self.norm_bbox else p['dim'], p['vel'], reg=p['reg'], task_id=0)
        results = []
        for pred, meta in zip(batch, img_metas):
            boxes, scores = pred['bboxes'], pred['scores']
            # MMDet's circle_nms sorts again. Give it unique ranks for sorting,
            # retaining the original scores for filtering and output.
            ranks = torch.arange(len(scores), 0, -1, device=scores.device, dtype=scores.dtype)
            centers = torch.cat((boxes[:, :2], ranks[:, None]), dim=1)
            indices = circle_nms(centers.detach().cpu().numpy(), self.test_cfg['min_radius'][0],
                                 post_max_size=self.test_cfg['post_max_size'])
            keep = torch.as_tensor(indices, device=scores.device, dtype=torch.long)
            if self.bbox_coder.score_threshold == 0:  # MMDet skips a zero cutoff.
                keep = keep[scores[keep] > 0]
            boxes = meta['box_type_3d'](boxes[keep], self.bbox_coder.code_size, origin=(.5, .5, .5))
            results.append([boxes, scores[keep], pred['labels'][keep].int()])
        return results


def grid_shape(pc_range, step):
    if step <= 0:
        raise ValueError('bev_step must be positive')
    dims = [(pc_range[i + 3] - pc_range[i]) / step for i in (0, 1)]
    if (pc_range[5] <= pc_range[2] or
            any(x < 16 or not math.isclose(x, round(x)) or round(x) % 8 for x in dims)):
        raise ValueError('BEV X/Y grid sizes must be multiples of 8 and >= 16')
    return [round(x) for x in dims]


def sparse_depth_loss(logits, target):
    """Cross-entropy on occupied camera rays only, including empty minibatches."""
    labels = target.reshape(logits.size(0), -1)
    loss = F.cross_entropy(logits, labels, ignore_index=-1, reduction='sum')
    return loss / (labels >= 0).sum().clamp_min(1)


def occupancy_loss(logits, occ, positive_weight, confidence=None):
    """Normalize on supervised voxels, including weaker surface/history labels."""
    known = occ != 255
    loss = F.binary_cross_entropy_with_logits(
        logits[known], occ[known].float(), pos_weight=positive_weight, reduction='none')
    if confidence is None:
        return loss.sum() / max(loss.numel(), 1)
    weight = confidence[known]
    return (loss * weight).sum() / weight.sum().clamp_min(1.e-6)


def configure_occ_inference():
    """Use the same precision and reduction order for categorical FP32 inference."""
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    # Concurrent additions into a BEV cell can flip close argmax decisions.
    torch.use_deterministic_algorithms(True)


@contextmanager
def validation_precision(categorical):
    """Match the deployment reference for validation, then restore training settings."""
    if not categorical:
        yield
        return
    cudnn = torch.backends.cudnn.allow_tf32
    matmul = torch.backends.cuda.matmul.allow_tf32
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        configure_occ_inference()
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = cudnn
        torch.backends.cuda.matmul.allow_tf32 = matmul
        torch.use_deterministic_algorithms(deterministic)


def multiclass_occupancy_loss(logits, occ, class_weights, confidence=None):
    """Cross-entropy normalized by class and observation weights on known voxels."""
    valid = occ != 255
    labels = occ[valid].long()
    scores = logits.movedim(1, -1)[valid]
    weight = class_weights[labels]
    if confidence is not None:
        weight = weight * confidence[valid]
    loss = F.cross_entropy(scores, labels, reduction='none')
    return (loss * weight).sum() / weight.sum().clamp_min(1.e-6)


class LiftSplat(nn.Module):
    """Lift pixels along camera Z, then sum into a single LiDAR height slab."""
    def __init__(self, in_channels, out_channels, input_size, pc_range, step, depth):
        super().__init__()
        h, w = input_size
        if h % 32 or w % 32 or not 0 < depth[0] < depth[1] or depth[2] <= 0:
            raise ValueError('Expected H,W multiples of 32 and positive depth bins')
        self.nx, self.ny = grid_shape(pc_range, step)
        self.step = step
        # Match CUDA and the C++ runner's FP32 reciprocal followed by a multiply.
        # CPU division can round a position just below an integer before floor().
        self.inv_step = torch.tensor(step, dtype=torch.float32).reciprocal().item()
        self.register_buffer('bounds', torch.tensor(pc_range, dtype=torch.float32))
        d, y, x = torch.meshgrid(torch.arange(*depth, dtype=torch.float32),
                                 torch.linspace(0, h - 1, h // 16),
                                 torch.linspace(0, w - 1, w // 16))
        self.register_buffer('frustum', torch.stack((x * d, y * d, d), -1))
        self.bins = d.size(0)
        self.depth_net = nn.Conv2d(in_channels, self.bins + out_channels, 1)

    @torch.no_grad()
    @torch.cuda.amp.autocast(enabled=False)
    def indices(self, intrinsics, cam2lidar):
        b, n = intrinsics.shape[:2]
        proj = cam2lidar[..., :3, :3] @ torch.inverse(intrinsics)
        # [u*d,v*d,d] @ (R @ inv(K)).T + t, one transform per camera.
        xyz = self.frustum.reshape(-1, 3) @ proj.transpose(-2, -1)
        xyz = xyz + cam2lidar[..., :3, 3].unsqueeze(-2)
        valid = ((xyz >= self.bounds[:3]) & (xyz < self.bounds[3:])).all(-1)
        xy = torch.floor((xyz[..., :2] - self.bounds[:2]) * self.inv_step).long()
        x, y = xy.unbind(-1)
        valid &= (x < self.nx) & (y < self.ny)
        offset = torch.arange(b, device=x.device)[:, None, None] * (self.nx * self.ny)
        rows = (offset + self.nx * y + x)[valid]
        if not rows.numel():
            raise ValueError('No frustum points in BEV. Check calibration, depth and pc_range')
        return valid.reshape(b * n, self.bins, -1), rows

    def forward(self, features, intrinsics, cam2lidar, return_depth=False):
        b, n = intrinsics.shape[:2]
        if features.shape[-2:] != self.frustum.shape[1:3]:
            raise ValueError('Expected stride-16 image features')
        output = self.depth_net(features).flatten(2)
        if torch.is_autocast_enabled():
            # Depth probabilities and scatter reductions need FP32 range.
            output = output.float()
        logits = output[:, :self.bins]
        depth = logits.softmax(1)
        context = output[:, self.bins:].transpose(1, 2)
        valid, rows = self.indices(intrinsics, cam2lidar)
        cam, z, pixel = valid.nonzero(as_tuple=True)
        lifted = depth[cam, z, pixel, None] * context[cam, pixel]
        bev = lifted.new_zeros((b * self.ny * self.nx, context.size(-1)))
        bev.index_add_(0, rows, lifted)
        bev = bev.view(b, self.ny, self.nx, -1).permute(0, 3, 1, 2).contiguous()
        return (bev, logits) if return_depth else bev


class BEVEncoder(nn.Module):
    """Residual BEV backbone and FPN-LSS fusion at the original grid size."""
    def __init__(self, channels, output):
        super().__init__()
        self.stages = nn.ModuleList()
        for scale in (1, 2, 4):
            c = channels * scale
            self.stages.append(nn.Sequential(
                BasicBlock(c, 2 * c, stride=2, downsample=nn.Conv2d(c, 2 * c, 3, 2, 1)),
                BasicBlock(2 * c, 2 * c)))
        self.fusion = nn.Sequential(
            ConvModule(10 * channels, 2 * output, 3, padding=1, norm_cfg=dict(type='BN')),
            ConvModule(2 * output, 2 * output, 3, padding=1, norm_cfg=dict(type='BN')),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            ConvModule(2 * output, output, 3, padding=1, norm_cfg=dict(type='BN')),
            nn.Conv2d(output, output, 1))

    def forward(self, x):
        shallow = self.stages[0](x)
        deep = self.stages[2](self.stages[1](shallow))
        up = F.interpolate(deep, size=shallow.shape[-2:], mode='bilinear', align_corners=True)
        return self.fusion(torch.cat([shallow, up], dim=1))


@DETECTORS.register_module()
class CustomBEVDet(CenterPoint):
    def __init__(self, view, bev_channels, depth_weight=0., **kwargs):
        super().__init__(**kwargs)
        self.view = LiftSplat(**view)
        self.depth_weight = depth_weight
        self.bev_encoder = BEVEncoder(view['out_channels'], bev_channels)

    def _encode(self, img, intrinsics, cam2lidar, depth_target=None):
        features = self.img_backbone(img.flatten(0, 1))
        features = self.img_neck(features)[0]
        bev, logits = self.view(features, intrinsics, cam2lidar, return_depth=True)
        losses = {}
        if depth_target is not None and self.depth_weight:
            losses['loss_depth'] = self.depth_weight * sparse_depth_loss(logits, depth_target)
        return [self.bev_encoder(bev)], losses

    def extract_feat(self, img, intrinsics, cam2lidar):
        return self._encode(img, intrinsics, cam2lidar)[0]

    def forward_train(self, img, intrinsics, cam2lidar, img_metas,
                      gt_bboxes_3d, gt_labels_3d, depth_target=None):
        feats, losses = self._encode(img, intrinsics, cam2lidar, depth_target)
        # The legacy CenterHead focal loss takes logs of clipped probabilities.
        with torch.cuda.amp.autocast(enabled=False):
            losses.update(self.forward_pts_train([feats[0].float()], gt_bboxes_3d, gt_labels_3d, img_metas))
        return losses

    def forward_test(self, img, intrinsics, cam2lidar, img_metas):
        feats = self.extract_feat(img, intrinsics, cam2lidar)
        return self.simple_test_pts(feats, img_metas)


@DETECTORS.register_module()
class CameraOCC(CustomBEVDet):
    """One Bernoulli logit or C categorical logits at every voxel."""
    def __init__(self, z_bins, positive_weight, class_weights=None, **kwargs):
        super().__init__(**kwargs)
        self.z_bins = z_bins
        self.channels = 1 if class_weights is None else len(class_weights)
        self.voxel_head = nn.Conv2d(kwargs['bev_channels'], z_bins * self.channels, 1)
        if class_weights is None:
            self.register_buffer('positive_weight', torch.tensor(float(positive_weight)))
        else:
            if self.channels not in (3, 18) or not all(0 < w < math.inf for w in class_weights):
                raise ValueError('Expected 3 or 18 positive OCC class weights')
            self.register_buffer('class_weights', torch.tensor(class_weights, dtype=torch.float32))

    def voxel_logits(self, bev):
        out = self.voxel_head(bev)
        if self.channels == 1:
            return out
        return out.reshape(out.shape[0], self.channels, self.z_bins, *out.shape[-2:])

    def logits(self, img, intrinsics, cam2lidar):
        return self.voxel_logits(self.extract_feat(img, intrinsics, cam2lidar)[0])

    def forward_train(self, img, intrinsics, cam2lidar, img_metas, occ,
                      depth_target=None, occ_weight=None):
        feats, losses = self._encode(img, intrinsics, cam2lidar, depth_target)
        logits = self.voxel_logits(feats[0]).float()
        if self.channels == 1:
            losses['loss_occ'] = occupancy_loss(logits, occ, self.positive_weight, occ_weight)
        else:
            losses['loss_occ'] = multiclass_occupancy_loss(logits, occ, self.class_weights, occ_weight)
        return losses

    def forward_test(self, img, intrinsics, cam2lidar, img_metas):
        logits = self.logits(img, intrinsics, cam2lidar)
        return logits.sigmoid() if self.channels == 1 else logits.softmax(dim=1)


def detector_config(cfg):
    """Tie the head's targets, decoder and BEV projection to the same XY grid."""
    pc = list(cfg.pc_range)
    voxel = [cfg.bev_step, cfg.bev_step, pc[5] - pc[2]]
    grid = grid_shape(pc, cfg.bev_step) + [1]
    shared = dict(
        depth_weight=cfg.get('depth_weight', 0.),
        img_backbone=dict(type='ResNet', depth=50, out_indices=(2, 3),
                          frozen_stages=cfg.frozen_stages, norm_eval=True, style='pytorch'),
        img_neck=dict(type='FPN', in_channels=[1024, 2048],
                      out_channels=cfg.image_channels, num_outs=2),
        view=dict(in_channels=cfg.image_channels, out_channels=cfg.lift_channels,
                  input_size=cfg.input_size, pc_range=pc, step=cfg.bev_step, depth=cfg.depth),
        bev_channels=cfg.bev_channels)
    if cfg.get('task', 'det') == 'occ':
        weights = None
        if cfg.get('occ_mode') == 'semantic':
            weights = cfg.semantic_class_weights
            if len(weights) != 18:
                raise ValueError('Semantic OCC needs 18 class weights')
        elif cfg.get('occ_mode') == 'three':
            weights = cfg.occ_class_weights
            if len(weights) != 3:
                raise ValueError('Three-class OCC needs 3 class weights')
        return ConfigDict(type='CameraOCC', z_bins=cfg.z_bins, positive_weight=cfg.positive_weight,
                          class_weights=weights, **shared)
    return ConfigDict(
        type='CustomBEVDet', **shared,
        pts_bbox_head=dict(
            type='OrderedCenterHead', in_channels=cfg.bev_channels,
            tasks=[dict(num_class=len(cfg.classes), class_names=cfg.classes)],
            common_heads=dict(reg=(2, 2), height=(1, 2), dim=(3, 2), rot=(2, 2), vel=(2, 2)),
            share_conv_channel=64, norm_bbox=True,
            bbox_coder=dict(type='OrderedCenterPointBBoxCoder', pc_range=pc[:2],
                            post_center_range=pc, max_num=min(300, grid[0] * grid[1]),
                            score_threshold=cfg.score_threshold, out_size_factor=1,
                            voxel_size=voxel[:2], code_size=9),
            separate_head=dict(type='SeparateHead', init_bias=-2.19, final_kernel=3),
            loss_cls=dict(type='GaussianFocalLoss', reduction='mean'),
            loss_bbox=dict(type='FiniteL1Loss', reduction='mean', loss_weight=0.25)),
        train_cfg=dict(pts=dict(
            point_cloud_range=pc, grid_size=grid, voxel_size=voxel, out_size_factor=1,
            dense_reg=1, gaussian_overlap=0.1, max_objs=cfg.max_objs, min_radius=2,
            code_weights=[1., 1., 1., 1., 1., 1., 1., 1., 0.2, 0.2])),
        test_cfg=dict(pts=dict(nms_type='circle', min_radius=[1.0], post_max_size=100)))
