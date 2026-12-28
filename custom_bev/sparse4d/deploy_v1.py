"""R101 export adapters. Keep the training FPN and grid_sample edge semantics."""
import numpy as np
import torch
from torch import nn

from .model import relative_motion


class ExportPyramid(nn.Module):
    """Consume the runtime R101 stages using the exact training neck."""
    def __init__(self, neck):
        super().__init__()
        self.neck = neck

    def forward(self, stages):
        lateral = [layer.conv(x) for layer, x in zip(self.neck.lateral_convs, stages[1:])]
        return self.neck.fuse(lateral)


def dfa_edges(uv, weights, wh):
    """DFA skips centers outside (0,1). Reproduce partial, zero-padded border pixels.

    In the outer half pixel the sample is proportional to distance to the padding.
    Move the point just inside all levels and compensate each level's weights.
    The inset must be representable in fp16 and smaller than 0.5 / 200.
    """
    eps = 1 / 1024
    edge = torch.minimum(uv, 1 - uv).clamp(-1, eps).unsqueeze(-2)
    ratio = (.5 + edge * wh).clamp_min(0) / (.5 + eps * wh)
    return uv.clamp(eps, 1 - eps), weights * (ratio[..., :1] * ratio[..., 1:])


class EdgeSampler:
    def __init__(self, op):
        self.op = op

    def apply(self, features, shapes, starts, uv, weights):
        wh = shapes[0, :, [1, 0]].to(dtype=uv.dtype)
        uv, weights = dfa_edges(uv, weights, wh)
        return self.op.apply(features, shapes, starts, uv, weights)


class R101Export(nn.Module):
    def __init__(self, runtime, definitions, model):
        super().__init__()
        ref = definitions.Sparse4Dv1Detector()
        ref.load_state_dict(model.state_dict(), strict=True)
        ref.img_neck = ExportPyramid(model.img_neck)
        self.detector = definitions.UnifiedSparse4Dv1Onnx(
            ref, num_cams=6, img_h=640, img_w=1600, history_len=model.history_len,
            dfa_op=EdgeSampler(runtime.OnnxDeformableAggregation),
            explicit_mha_fn=runtime._explicit_mha, flatten_fn=runtime._feature_maps_format_flat)

    def forward(self, image, projection, wh, dt, hist=None, old_proj=None, transforms=None,
                ages=None, valid=None):
        if hist is None:
            return self.detector(image, projection, wh, dt)
        # The C++ queue supplies the newest frame interval in both dt and ages[-1].
        # R101 predicts displacement over 0.5s regardless of the capture interval.
        measured = torch.cat((ages[:-1], dt))
        return self.detector(image, projection, wh, torch.full_like(dt, .5), hist,
                             old_proj, transforms, measured, valid)


def flatten(levels):
    # Camera-major, then level, row and column, with channels contiguous.
    levels = torch.cat([x.flatten(2) for x in levels], -1)
    return levels.transpose(1, 2).reshape(-1, 256)


def inputs_v1(stream, image, projection, meta, history_len):
    common = (image.contiguous(), projection[None], image.new_tensor([[[1600., 640.]] * 6]))
    if history_len == 1:
        return (*common, image.new_tensor([.5]))
    dt, relative = relative_motion(stream.previous, meta, 5.)
    queue = stream.history if relative is not None else ()
    tokens = 6 * sum((1600 // s) * (640 // s) for s in (8, 16, 32, 64))
    features = image.new_zeros(3, tokens, 256)
    projections = projection.repeat(3, 1, 1, 1)
    transforms = torch.eye(4, dtype=image.dtype, device=image.device).repeat(3, 1, 1)
    ages = image.new_full((3,), .5)
    valid = image.new_zeros(3, dtype=torch.int32)
    for j, (old, levels, old_projection) in enumerate(queue, start=3-len(queue)):
        features[j] = flatten(levels)
        projections[j] = old_projection
        transforms[j] = image.new_tensor(np.linalg.solve(old['pose'], meta['pose']))
        ages[j] = (meta['timestamp'] - old['timestamp']) * 1e-6
        valid[j] = 1
    return (*common, image.new_tensor([dt]), features, projections, transforms, ages, valid)
