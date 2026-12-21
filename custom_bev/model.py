"""A compact single-frame BEVDet implementation for MMDetection3D 0.17.1."""
import math

import torch
from mmcv import ConfigDict
from mmcv.cnn import ConvModule
from mmdet.models import DETECTORS, LOSSES
from mmdet.models.backbones.resnet import BasicBlock
from mmdet.models.losses import L1Loss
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


def grid_shape(pc_range, step):
    if step <= 0:
        raise ValueError('bev_step must be positive')
    dims = [(pc_range[i + 3] - pc_range[i]) / step for i in (0, 1)]
    if (pc_range[5] <= pc_range[2] or
            any(x < 16 or not math.isclose(x, round(x)) or round(x) % 8 for x in dims)):
        raise ValueError('BEV X/Y grid sizes must be multiples of 8 and >= 16')
    return [round(x) for x in dims]


class LiftSplat(nn.Module):
    """Lift pixels along camera Z, then sum into a single LiDAR height slab."""
    def __init__(self, in_channels, out_channels, input_size, pc_range, step, depth):
        super().__init__()
        h, w = input_size
        if h % 32 or w % 32 or not 0 < depth[0] < depth[1] or depth[2] <= 0:
            raise ValueError('Expected H,W multiples of 32 and positive depth bins')
        self.nx, self.ny = grid_shape(pc_range, step)
        self.step = step
        self.register_buffer('bounds', torch.tensor(pc_range, dtype=torch.float32))
        d, y, x = torch.meshgrid(torch.arange(*depth, dtype=torch.float32),
                                 torch.linspace(0, h - 1, h // 16),
                                 torch.linspace(0, w - 1, w // 16))
        self.register_buffer('frustum', torch.stack((x * d, y * d, d), -1))
        self.bins = d.size(0)
        self.depth_net = nn.Conv2d(in_channels, self.bins + out_channels, 1)

    @torch.no_grad()
    def indices(self, intrinsics, cam2lidar):
        b, n = intrinsics.shape[:2]
        proj = cam2lidar[..., :3, :3] @ torch.inverse(intrinsics)
        # [u*d,v*d,d] @ (R @ inv(K)).T + t, one transform per camera.
        xyz = self.frustum.reshape(-1, 3) @ proj.transpose(-2, -1)
        xyz = xyz + cam2lidar[..., :3, 3].unsqueeze(-2)
        valid = ((xyz >= self.bounds[:3]) & (xyz < self.bounds[3:])).all(-1)
        xy = torch.floor((xyz[..., :2] - self.bounds[:2]) / self.step).long()
        x, y = xy.unbind(-1)
        valid &= (x < self.nx) & (y < self.ny)
        offset = torch.arange(b, device=x.device)[:, None, None] * (self.nx * self.ny)
        rows = (offset + self.nx * y + x)[valid]
        if not rows.numel():
            raise ValueError('No frustum points in BEV. Check calibration, depth and pc_range')
        return valid.reshape(b * n, self.bins, -1), rows

    def forward(self, features, intrinsics, cam2lidar):
        b, n = intrinsics.shape[:2]
        if features.shape[-2:] != self.frustum.shape[1:3]:
            raise ValueError('Expected stride-16 image features')
        output = self.depth_net(features).flatten(2)
        depth = output[:, :self.bins].softmax(1)
        context = output[:, self.bins:].transpose(1, 2)
        valid, rows = self.indices(intrinsics, cam2lidar)
        cam, z, pixel = valid.nonzero(as_tuple=True)
        lifted = depth[cam, z, pixel, None] * context[cam, pixel]
        bev = lifted.new_zeros((b * self.ny * self.nx, context.size(-1)))
        bev.index_add_(0, rows, lifted)
        return bev.view(b, self.ny, self.nx, -1).permute(0, 3, 1, 2).contiguous()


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
    def __init__(self, view, bev_channels, **kwargs):
        super().__init__(**kwargs)
        self.view = LiftSplat(**view)
        self.bev_encoder = BEVEncoder(view['out_channels'], bev_channels)

    def extract_feat(self, img, intrinsics, cam2lidar):
        features = self.img_backbone(img.flatten(0, 1))
        features = self.img_neck(features)[0]
        return [self.bev_encoder(self.view(features, intrinsics, cam2lidar))]

    def forward_train(self, img, intrinsics, cam2lidar, img_metas,
                      gt_bboxes_3d, gt_labels_3d):
        feats = self.extract_feat(img, intrinsics, cam2lidar)
        return self.forward_pts_train(feats, gt_bboxes_3d, gt_labels_3d, img_metas)

    def forward_test(self, img, intrinsics, cam2lidar, img_metas):
        feats = self.extract_feat(img, intrinsics, cam2lidar)
        return self.simple_test_pts(feats, img_metas)


@DETECTORS.register_module()
class CameraOCC(CustomBEVDet):
    """Camera-only baseline using height channels to predict binary voxels."""
    def __init__(self, z_bins, positive_weight, **kwargs):
        super().__init__(**kwargs)
        self.voxel_head = nn.Conv2d(kwargs['bev_channels'], z_bins, 1)
        self.register_buffer('positive_weight', torch.tensor(float(positive_weight)))

    def logits(self, img, intrinsics, cam2lidar):
        return self.voxel_head(self.extract_feat(img, intrinsics, cam2lidar)[0])

    def forward_train(self, img, intrinsics, cam2lidar, img_metas, occ):
        logits = self.logits(img, intrinsics, cam2lidar)
        known = occ != 255
        loss = F.binary_cross_entropy_with_logits(
            logits[known], occ[known].float(), pos_weight=self.positive_weight)
        return dict(loss_occ=loss)

    def forward_test(self, img, intrinsics, cam2lidar, img_metas):
        return self.logits(img, intrinsics, cam2lidar).sigmoid()


def detector_config(cfg):
    """Tie the head's targets, decoder and BEV projection to the same XY grid."""
    pc = list(cfg.pc_range)
    voxel = [cfg.bev_step, cfg.bev_step, pc[5] - pc[2]]
    grid = grid_shape(pc, cfg.bev_step) + [1]
    shared = dict(
        img_backbone=dict(type='ResNet', depth=50, out_indices=(2, 3),
                          frozen_stages=cfg.frozen_stages, norm_eval=True, style='pytorch'),
        img_neck=dict(type='FPN', in_channels=[1024, 2048],
                      out_channels=cfg.image_channels, num_outs=2),
        view=dict(in_channels=cfg.image_channels, out_channels=cfg.lift_channels,
                  input_size=cfg.input_size, pc_range=pc, step=cfg.bev_step, depth=cfg.depth),
        bev_channels=cfg.bev_channels)
    if cfg.get('task', 'det') == 'occ':
        return ConfigDict(type='CameraOCC', z_bins=cfg.z_bins, positive_weight=cfg.positive_weight,
                          **shared)
    return ConfigDict(
        type='CustomBEVDet', **shared,
        pts_bbox_head=dict(
            type='CenterHead', in_channels=cfg.bev_channels,
            tasks=[dict(num_class=len(cfg.classes), class_names=cfg.classes)],
            common_heads=dict(reg=(2, 2), height=(1, 2), dim=(3, 2), rot=(2, 2), vel=(2, 2)),
            share_conv_channel=64, norm_bbox=True,
            bbox_coder=dict(type='CenterPointBBoxCoder', pc_range=pc[:2],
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
