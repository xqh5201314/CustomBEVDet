"""Native training graph and named SDK deployment boundary."""
import inspect
from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from . import blocks as b
from .ops import _AlignBEVOp, _GatherBEVOp
from .profiles import RANKS


class FamilyModel(nn.Module):
    def __init__(self, profile):
        super().__init__()
        self.profile = p = profile
        self.swin = p.size[0] == 512
        if self.swin:
            self.img_backbone = b.SwinTransformerBackbone()
            self.img_neck = b.FPN_LSS(1536, 512, scale_factor=2, input_feature_index=(0, 1),
                                      extra_upsample=None)
        else:
            self.img_backbone = b.ResNet50Backbone(out_indices=(0, 2, 3) if p.stereo else (2, 3))
            self.img_neck = b.CustomFPN()
        start, end, step = p.depth
        bins = round((end - start) / step)
        if p.stereo:
            self.img_view_transformer = b.StereoViewTransformer(
                512 if self.swin else 256, p.channels, bins, 96, start, end, step, int(p.sid),
                input_h=p.size[0], input_w=p.size[1])
        elif p.cam_params:
            self.img_view_transformer = b.BEVDepthViewTransformer(256, p.channels, bins, 96)
        else:
            self.img_view_transformer = b.SimpleViewTransformer(256, p.channels, bins)
        if p.voxel:
            from .voxel import VoxelEncoder
            if p.stereo:
                self.img_stereo_projection = nn.Conv2d(128 if self.swin else 256, p.stereo_channels, 1)
            self.voxel_encoder = VoxelEncoder(p)
            return
        if p.temporal:
            self.pre_process_net = b.CustomResNetBEV(p.channels, (1 if p.stereo else 2,), (p.channels,), (1,))
            self.img_bev_encoder_backbone = b.CustomResNetBEV(
                (1 + p.adj_num) * p.channels, (2, 2, 2), (160, 320, 640))
        else:
            self.img_bev_encoder_backbone = b.CustomResNetBEV(p.channels)
        width = 128 if p.name == 'flashocc_m0' or p.task in ('panoptic', 'joint') else 256
        self.img_bev_encoder_neck = b.FPN_LSS(800 if p.temporal else 640, width)
        if p.task != 'det':
            self.occ_head = b.BEVOCCHead2D_V2(width, width)
            self.occ_head.final_conv.with_relu = p.name == 'flashocc_m1'
        if p.name == 'bevdet_multi':
            from .multihead import MultiTaskHead
            self.pts_bbox_head = MultiTaskHead(width)
        elif p.task != 'occ':
            head = b.AuxCenternessHead(width, 64, len(p.classes))
            nn.init.constant_(head.task_heads[0].heatmap[-1].bias, -2.19)
            if p.task == 'det':
                self.pts_bbox_head = head
            else:
                self.aux_centerness_head = head

    def _encode(self, img):
        features = self.img_backbone(img)
        x = self.img_neck(features[-2:])
        return (x if self.swin else x[0]), features[0]

    def forward(self, inputs):
        p = self.profile
        img = inputs['img']
        if self.swin and not torch.onnx.is_in_onnx_export():
            # Only Swin is split by camera. The BN neck still sees all six views.
            if self.img_backbone.training and torch.is_grad_enabled():
                options = {'use_reentrant': False} if 'use_reentrant' in inspect.signature(checkpoint).parameters else {}

                def encode(view):
                    return tuple(self.img_backbone(view))

                parts = [checkpoint(encode, v.detach().requires_grad_(), **options) for v in img.split(1)]
            else:
                parts = [self.img_backbone(v) for v in img.split(1)]
            stereo, low, high = (torch.cat(v) for v in zip(*parts))
            x = self.img_neck([low, high])
        else:
            x, stereo = self._encode(img)
        args, out = [], {}
        if p.cam_params:
            args.append(inputs['cam_params'])
        if p.stereo:
            if p.voxel:
                stereo = self.img_stereo_projection(stereo)
            out['curr_stereo_feat'] = stereo
            args.extend([inputs['prev_stereo_feat'], stereo, inputs['curr2adjsensor'], inputs['flag']])
        args.extend(inputs[k] for k in RANKS)
        bev = self.img_view_transformer(x, *args, bev_h=p.grid, bev_w=p.grid, bev_z=16 if p.voxel else 1)
        if p.voxel:
            out.update(self.voxel_encoder(bev, inputs))
            return out
        if p.temporal:
            current = self.pre_process_net(bev)[0]
            out['curr_bevfeat'] = current
            aligned = _AlignBEVOp.apply(inputs['adj_feats'], inputs['transforms'])
            bev = _GatherBEVOp.apply(aligned, current, inputs['flag'], int(not p.stereo))
        x = self.img_bev_encoder_neck(self.img_bev_encoder_backbone(bev))
        if p.task != 'det':
            out['occ_logits'] = self.occ_head(x)
        if p.name == 'bevdet_multi':
            out.update(self.pts_bbox_head(x))
        elif p.task != 'occ':
            head = self.pts_bbox_head if p.task == 'det' else self.aux_centerness_head
            out.update({k + '_0': v for k, v in head(x).items()})
        return out


def deployment(out, profile):
    result = dict(out)
    if profile.task != 'det':
        label = out['occ_logits'].argmax(-1)
        # 3D graphs have no MLP fusion pass to perform the final INT32 cast.
        result['cls_occ_label'] = label.int() if profile.voxel else label
    if profile.task == 'panoptic':
        result.update(inst_center=out['heatmap_0'].sigmoid(), inst_offset=out['reg_0'])
    return {name: result[name] for name in profile.outputs}


class Deploy(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, *tensors):
        p = self.model.profile
        return tuple(deployment(self.model(dict(zip(p.inputs, tensors))), p).values())


def load(model, path):
    """Only load trusted local training checkpoints."""
    path = Path(path)
    if path.suffix == '.onnx':
        if model.profile.name != 'flashocc_m1':
            raise ValueError('Folded ONNX weight import is specific to FlashOCC M1')
        from .import_m1 import import_weights
        import_weights(model, path)
        return {}
    options = {'weights_only': False} if 'weights_only' in inspect.signature(torch.load).parameters else {}
    payload = torch.load(str(path), map_location='cpu', **options)
    if payload.get('family', model.profile.name) != model.profile.name:
        raise ValueError('Checkpoint model/profile mismatch')
    model.load_state_dict(payload.get('state_dict', payload), strict=True)
    return payload
