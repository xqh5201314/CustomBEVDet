"""Sparse4D building blocks. State names follow the released Horizon checkpoints."""
import torch
from torch import nn
from torch.nn import functional as F


class ModulatedConv(nn.Conv2d):
    """DCNv2 with the offset/mask layout of the R101 Caffe model."""
    def __init__(self, channels):
        super().__init__(channels, channels, 3, padding=1, bias=False)
        self.conv_offset = nn.Conv2d(channels, 27, 3, padding=1)

    def forward(self, x):
        from torchvision.ops import deform_conv2d
        offset, mask = self.conv_offset(x).split((18, 9), dim=1)
        return deform_conv2d(x, offset, self.weight, padding=(1, 1), mask=mask.sigmoid())


def backbone(v1):
    from torchvision.models import resnet50, resnet101
    net = resnet101() if v1 else resnet50()
    del net.fc, net.avgpool
    if v1:
        for stage in (net.layer2, net.layer3, net.layer4):
            stage[0].conv1.stride, stage[0].conv2.stride = (2, 2), (1, 1)
            if stage is not net.layer2:
                for block in stage:
                    block.conv2 = ModulatedConv(block.conv2.in_channels)
    return net


def conv(channels, size, stride=1):
    layer = nn.Module()
    layer.conv = nn.Conv2d(channels, 256, size, stride, size // 2)
    return layer


class Pyramid(nn.Module):
    def __init__(self, v1):
        super().__init__()
        self.start = int(v1)
        self.lateral_convs = nn.ModuleList(conv(c, 1) for c in (256, 512, 1024, 2048)[self.start:])
        self.fpn_convs = nn.ModuleList(conv(256, 3, 2 if v1 and i == 3 else 1) for i in range(4))

    def forward(self, net, x):
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        lateral = []
        for i, block in enumerate((net.layer1, net.layer2, net.layer3, net.layer4)):
            x = block(x)
            if i >= self.start:
                lateral.append(self.lateral_convs[i - self.start].conv(x))
        return self.fuse(lateral)

    def fuse(self, lateral):
        for i in range(len(lateral) - 1, 0, -1):
            lateral[i-1] = lateral[i-1] + F.interpolate(lateral[i], scale_factor=2)
        levels = [layer.conv(feat) for layer, feat in zip(self.fpn_convs, lateral)]
        if self.start:
            # MMDetection applies ReLU only before subsequent extra FPN levels.
            levels.append(self.fpn_convs[-1].conv(levels[-1]))
        return levels


def mlp(width=256, src=256, repeats=2, inner=1):
    parts = []
    for _ in range(repeats):
        for _ in range(inner):
            parts.extend((nn.Linear(src, width), nn.ReLU()))
            src = width
        parts.append(nn.LayerNorm(width))
    return nn.Sequential(*parts)


class AnchorEncoder(nn.Module):
    def __init__(self, v3):
        super().__init__()
        widths = (128, 32, 32, 64) if v3 else (256,) * 4
        for name, src, dst in zip(('pos_fc', 'size_fc', 'yaw_fc', 'vel_fc'), (3, 3, 2, 3), widths):
            setattr(self, name, mlp(dst, src, 4 if v3 else 2))
        self.output_fc = None if v3 else mlp()

    def forward(self, a):
        p, s, r, v = a.split((3, 3, 2, 3), -1)
        encoded = [self.pos_fc(p), self.size_fc(s), self.yaw_fc(r), self.vel_fc(v)]
        if self.output_fc is None:
            return torch.cat(encoded, -1)
        return self.output_fc(sum(encoded))


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attn = nn.MultiheadAttention(width, 8, dropout=.1, batch_first=True)

    def forward(self, q, k, v, residual):
        return residual + self.attn(q[None], k[None], v[None], need_weights=False)[0][0]


class FeedForward(nn.Module):
    def __init__(self, width, hidden, drop=.1):
        super().__init__()
        self.pre_norm = nn.LayerNorm(width) if width != 256 else nn.Identity()
        self.identity_fc = nn.Linear(width, 256) if width != 256 else nn.Identity()
        self.layers = nn.Sequential(
            nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(drop)),
            nn.Linear(hidden, 256), nn.Dropout(drop))

    def forward(self, x):
        x = self.pre_norm(x)
        return self.identity_fc(x) + self.layers(x)


class DepthReweight(nn.Module):
    def __init__(self):
        super().__init__()
        self.depth_fc = nn.Sequential(FeedForward(256, 256, 0.), FeedForward(256, 256, 0.),
                                      nn.Linear(256, 12))
        self.register_buffer('bins', torch.arange(1., 57., 5.), persistent=False)

    def forward(self, x, anchor):
        radius = anchor[:, :2].norm(dim=-1, keepdim=True).clamp(1.00001, 55.99999)
        weights = (1 - (radius - self.bins).abs() / 5).clamp_min(0)
        factor = weights / weights.square().sum(-1, keepdim=True)
        return x * (self.depth_fc(x).softmax(-1) * factor[:, None]).sum(-1, keepdim=True)


class Scale(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(11))

    def forward(self, x):
        return x * self.scale


class Refine(nn.Module):
    def __init__(self, version):
        super().__init__()
        self.layers = nn.Sequential(*mlp(inner=2), nn.Linear(256, 11), Scale())
        self.cls_layers = nn.Sequential(*mlp(), nn.Linear(256, 10))
        self.quality_layers = nn.Sequential(*mlp(), nn.Linear(256, 2)) if version == 'v3' else None
        self.refine_yaw = version != 'v1'

    def forward(self, x, a, pos, dt):
        raw = self.layers(x + pos)
        rot = a[:, 6:8] + raw[:, 6:8] if self.refine_yaw else raw[:, 6:8]
        box = torch.cat((a[:, :6] + raw[:, :6], rot, a[:, 8:] + raw[:, 8:] / dt), -1)
        quality = self.quality_layers(x + pos) if self.quality_layers is not None else None
        return box, self.cls_layers(x), quality


class Points(nn.Module):
    def __init__(self, v3):
        super().__init__()
        axes = torch.eye(3) * .45
        fixed = torch.cat((torch.zeros(1, 3), torch.stack((axes, -axes), 1).flatten(0, 1)))
        self.register_buffer('fix_scale', fixed, persistent=v3)
        self.learnable_fc = nn.Linear(256, 18)

    def forward(self, x, a):
        learned = self.learnable_fc(x).view(-1, 6, 3).sigmoid() - .5
        scale = torch.cat((self.fix_scale.expand(len(a), -1, -1), learned), 1)
        dx, dy, dz = (scale * a[:, None, 3:6].exp()).unbind(-1)
        s, c = a[:, 6:7], a[:, 7:8]
        return torch.stack((c*dx - s*dy, s*dx + c*dy, dz), -1) + a[:, None, :3]


def aggregate(levels, points, projection, weights, v1):
    """Project Q x 13 points, bilinear interpolation and weighted sum over cameras/levels."""
    q, n = points.shape[:2]
    xyz = F.pad(points.reshape(-1, 3), (0, 1), value=1.) @ projection[:, :3].transpose(1, 2)
    uv = xyz[..., :2] / xyz[..., 2:].clamp_min(1e-5)
    uv = uv / uv.new_tensor([1600, 640] if v1 else [704, 256])
    # v1 uses torch grid_sample's border support. The DFA kernel masks outside (0,1).
    if not v1:
        valid = ((uv > 0) & (uv < 1)).all(-1, keepdim=True)
        uv = torch.where(valid, uv, uv.new_full((), -1.))
    grid = (uv * 2 - 1).reshape(6, q, n, 2)
    out = 0
    for i, feat in enumerate(levels):
        values = F.grid_sample(feat, grid, align_corners=False).view(6, 8, 32, q, n)
        w = weights[:, :, i].permute(1, 3, 0, 2).unsqueeze(2)
        out = out + (values * w).sum(0)
    return out.reshape(256, q, n).permute(1, 2, 0)


class Aggregation(nn.Module):
    def __init__(self, version):
        super().__init__()
        self.kps_generator = Points(version == 'v3')
        self.v1 = version == 'v1'
        if self.v1:
            self.temp_module = nn.Module()
            self.temp_module.fusion_layer = nn.Linear(512, 256)
        else:
            self.camera_encoder = mlp(src=12)
        self.weights_fc = nn.Linear(256, 2496 if self.v1 else 416)
        self.output_proj = nn.Linear(256, 256)

    def sample(self, x, pos, points, levels, projection):
        h = x + pos
        if not self.v1:
            h = h[:, None] + self.camera_encoder(projection[:, :3].flatten(1))[None]
        w = self.weights_fc(h).reshape(len(x), -1, 8).softmax(1).reshape(len(x), 6, 4, 13, 8)
        return aggregate(levels, points, projection, w, self.v1)
