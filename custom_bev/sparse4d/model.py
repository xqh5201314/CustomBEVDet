"""One ordered sequence per stream. History contains only detached inference state."""
from collections import deque

import numpy as np
import torch
from torch import nn

from . import WEIGHTS
from .blocks import (Aggregation, AnchorEncoder, Attention, DepthReweight, FeedForward,
                     Pyramid, Refine, backbone)


def project_anchor(a, transform, dt, legacy=False):
    """Move by velocity, then rotate and translate into the destination LiDAR."""
    rot = transform[:3, :3]
    xyz = (a[:, :3] + a[:, 8:] * dt) @ rot.T + transform[:3, 3]
    heading = a[:, [7, 6]] @ rot[:2, :2].T
    # v3 deployment ABI writes rotated (cos,sin) directly into (sin,cos) slots.
    yaw = heading if legacy else heading.flip(1)
    return torch.cat((xyz, a[:, 3:6], yaw, a[:, 8:] @ rot.T), -1)


def relative_motion(old, meta, max_interval=2.):
    """Return elapsed seconds and previous-to-current LiDAR transform if available."""
    if (old and meta['scene'] and old['scene'] == meta['scene'] and old['split'] == meta['split']
            and old['pose'] is not None and meta['pose'] is not None):
        dt = (meta['timestamp'] - old['timestamp']) * 1e-6
        if 0 < dt <= max_interval:
            return dt, np.linalg.solve(meta['pose'], old['pose'])
    return .5, None


class Stream:
    def __init__(self):
        self.previous = self.memory = None
        self.history = deque(maxlen=3)
        self.next_id = 0
        self.temporal_frames = 0

    def begin(self, meta, device, max_interval=2.):
        old = self.previous
        self.previous = meta
        dt, relative = relative_motion(old, meta, max_interval)
        if relative is not None:
            self.temporal_frames += 1
            return dt, torch.as_tensor(relative, device=device, dtype=torch.float32)
        self.memory = None
        self.history.clear()
        if not old or old['scene'] != meta['scene']:
            self.next_id = 0
        return .5, None

    def cache(self, x, box, logits, k=600):
        with torch.no_grad():
            score = logits.amax(1).sigmoid()
            if self.memory is None:
                carried = torch.empty(0, device=x.device, dtype=torch.long)
            else:
                _, _, prev_score, carried = self.memory
                score[:k] = torch.maximum(score[:k], prev_score * .6)
            fresh = len(x) - len(carried)
            ids = torch.cat((carried, torch.arange(fresh, device=x.device) + self.next_id))
            self.next_id += fresh
            select = score.sort(descending=True, stable=True).indices[:k]
            self.memory = (x[select], box[select], score[select], ids[select])
            return ids


class Head(nn.Module):
    def __init__(self, version):
        super().__init__()
        self.v1, self.v3 = version == 'v1', version == 'v3'
        self.instance_bank = nn.Module()
        self.instance_bank.anchor = nn.Parameter(torch.zeros(900, 11))
        self.instance_bank.instance_feature = nn.Parameter(torch.zeros(900, 256))
        self.anchor_encoder = AnchorEncoder(self.v3)
        if self.v3:
            self.fc_before = nn.Linear(256, 512, bias=False)
            self.fc_after = nn.Linear(512, 256, bias=False)
            self.instance_bank.anchor_handler = nn.Module()
            self.instance_bank.anchor_handler.register_buffer('fix_scale', torch.zeros(1, 3))
        if self.v1:
            self.depth_module = DepthReweight()
        self.layers = nn.ModuleList()
        for i in range(6):
            if self.v1:
                self.layers.extend([Attention(256), nn.LayerNorm(256), Aggregation(version),
                                    nn.LayerNorm(256), FeedForward(256, 512)])
            else:
                if i:
                    dim = 512 if self.v3 else 256
                    self.layers.extend([Attention(dim), Attention(dim), nn.LayerNorm(256)])
                self.layers.extend([Aggregation(version), FeedForward(512, 1024)])
            self.layers.extend([nn.LayerNorm(256), Refine(version)])

    def attention(self, op, x, pos, memory=None, temporal=False):
        key, key_pos = memory if memory is not None else (x, pos)
        if self.v3:
            q = torch.cat((x, pos), -1)
            k = torch.cat((key, key_pos), -1)
            v = q if temporal and memory is None else self.fc_before(key)
            return self.fc_after(op(q, k, v, q))
        return op(x + pos, key + key_pos, key, x)

    def fuse_v1(self, op, x, pos, a, points, levels, projection, history):
        fused = None if history else x.new_zeros(len(a), 13, 256)
        for dt, matrix, old_feats, old_proj in history:
            old_a = project_anchor(a, matrix, -dt)
            old_pts = (points - dt * a[:, None, 8:]) @ matrix[:3, :3].T + matrix[:3, 3]
            sample = op.sample(x, self.anchor_encoder(old_a), old_pts, old_feats, old_proj)
            sample = self.depth_module(sample, old_a)
            if fused is None:
                fused = sample
            else:
                fused = op.temp_module.fusion_layer(torch.cat((fused, sample * .9**(10*dt)), -1))
        current = self.depth_module(op.sample(x, pos, points, levels, projection), a)
        fused = op.temp_module.fusion_layer(torch.cat((fused, current), -1))
        return x + op.output_proj(fused.sum(1))

    def forward(self, levels, projection, dt, transform, stream):
        x, a = self.instance_bank.instance_feature, self.instance_bank.anchor
        pos = self.anchor_encoder(a)
        memory, history = None, []
        if self.v1:
            meta = stream.previous
            for old, features, proj in stream.history:
                age = (meta['timestamp'] - old['timestamp']) * 1e-6
                matrix = a.new_tensor(np.linalg.solve(old['pose'], meta['pose']))
                history.append((age, matrix, features, proj))
            stream.history.append((meta, [f.detach() for f in levels], projection))
        elif stream.memory is not None:
            prev, anchors, _, _ = stream.memory
            projected = project_anchor(anchors, transform, dt, legacy=self.v3)
            memory = prev, self.anchor_encoder(projected)
        for stage in range(6):
            if self.v1:
                attn, norm, op, norm2, ffn, post, refine = self.layers[7*stage:7*stage+7]
                x = norm(self.attention(attn, x, pos))
                points = op.kps_generator(x, a)
                x = norm2(self.fuse_v1(op, x, pos, a, points, levels, projection, history))
            else:
                i = stage * 7
                if i:
                    temp, attn, norm = self.layers[i-3:i]
                    x = self.attention(temp, x, pos, memory, temporal=True)
                    x = norm(self.attention(attn, x, pos))
                op, ffn, post, refine = self.layers[i:i+4]
                points = op.kps_generator(x, a)
                sample = op.sample(x, pos, points, levels, projection)
                x = torch.cat((op.output_proj(sample.sum(1)), x), -1)
            x = post(ffn(x))
            # R101-H4 regresses displacement over 0.5 s. Its point warps still use measured dt.
            a, logits, quality = refine(x, a, pos, .5 if self.v1 else dt)
            if memory is not None and stage == 0:
                keep = logits.amax(-1).topk(len(x) - len(prev)).indices
                x, a = torch.cat((prev, x[keep])), torch.cat((projected, a[keep]))
            if stage < 5:
                pos = self.anchor_encoder(a)
                if memory is not None and stage > 0:
                    memory = prev, pos[:len(prev)]
        ids = None if self.v1 else stream.cache(x, a, logits)
        return dict(features=x, boxes=a, logits=logits, quality=quality, ids=ids)


class Sparse4D(nn.Module):
    def __init__(self, version, history=None):
        super().__init__()
        if version not in WEIGHTS:
            raise ValueError(version)
        if history is not None and (version != 'v1' or history not in (1, 4)):
            raise ValueError('Only v1 supports --history 1 or 4')
        self.version = version
        self.history_len = (history or 4) if version == 'v1' else None
        self.img_backbone = backbone(version == 'v1')
        self.img_neck = Pyramid(version == 'v1')
        self.head = Head(version)
        if version != 'v1':
            self.depth_branch = nn.Module()
            self.depth_branch.depth_layers = nn.ModuleList(nn.Conv2d(256, 1, 1) for _ in range(3))

    def tune(self, scope):
        # Keep the frozen backbone's normalization and all frozen dropout in eval mode.
        self.eval().requires_grad_(False)
        layers = {'refine': 1, 'tail': 3, 'block': 7}[scope]
        self.head.layers[-layers:].train().requires_grad_(True)
        return [p for p in self.parameters() if p.requires_grad]

    def forward(self, images, projection, meta, stream):
        interval = {1: 0., 4: 5., None: 2.}[self.history_len]
        dt, transform = stream.begin(meta, images.device, interval)
        levels = self.img_neck(self.img_backbone, images)
        result = self.head(levels, projection, dt, transform, stream)
        if self.history_len == 1:
            stream.history.clear()
        return result
