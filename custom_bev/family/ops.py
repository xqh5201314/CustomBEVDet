"""PyTorch counterparts of the BEV and stereo plugins for one scene per call.

Only the ONNX exporter uses the shape-only autograd functions at the end of this
module. Normal training and inference use the same differentiable tensor code.
"""
import inspect
import math

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def depth_bins(start, end, step, count, sid, device, dtype=torch.float32):
    """Use the same depth samples for the frustum and the stereo sweep."""
    indices = torch.arange(count, device=device, dtype=dtype)
    if sid:
        # The SDK uses end - 1 metre even when the linear step is 0.5 metre.
        fraction = indices / max(count - 1, 1)
        return (math.log(start) + fraction * math.log((end - 1.) / start)).exp()
    return start + indices * step


def _accum_dtype(tensor):
    return torch.float64 if tensor.dtype == torch.float64 else torch.float32


def _pool_shape(channels, out_h, out_w, out_z):
    spatial = (out_z, out_h, out_w) if out_z > 1 else (out_h, out_w)
    return (1,) + spatial + (channels,)


class _BEVPoolV2Op:
    @staticmethod
    def apply(depth, feat, ranks_depth, ranks_feat, ranks_bev,
              interval_starts, interval_lengths, out_h, out_w, out_z):
        if torch.onnx.is_in_onnx_export():
            return _ExportPool.apply(depth, feat, ranks_depth, ranks_feat, ranks_bev,
                                     interval_starts, interval_lengths, out_h, out_w, out_z)

        # Each interval writes one voxel at ranks_bev[start]. Pack just its
        # selected points so padding or gaps in the input ranks are ignored.
        starts = interval_starts.long()
        lengths = interval_lengths.long()
        offsets = lengths.cumsum(0) - lengths
        positions = torch.repeat_interleave(starts - offsets, lengths)
        positions += torch.arange(positions.numel(), device=positions.device)

        channels = feat.shape[-1]
        features = feat.reshape(-1, channels).to(_accum_dtype(feat))
        weights = depth.flatten()[ranks_depth[positions].long()].to(features.dtype)
        # Weighted bags sum each interval without expanding all features to
        # [num_frustum_points, channels]. Both depth and feature get gradients.
        pooled = F.embedding_bag(ranks_feat[positions].long(), features, offsets,
                                 mode='sum', per_sample_weights=weights)
        output = features.new_zeros(out_z * out_h * out_w, channels)
        output.index_copy_(0, ranks_bev[starts].long(), pooled)
        return output.view(_pool_shape(channels, out_h, out_w, out_z)).to(feat.dtype)


class _AlignBEVOp:
    @staticmethod
    def apply(adj_feats, transforms):
        if torch.onnx.is_in_onnx_export():
            return _ExportAlign.apply(adj_feats, transforms)

        b, adj, c, h, w = adj_feats.shape
        dtype = _accum_dtype(adj_feats)
        x = torch.arange(w, device=adj_feats.device, dtype=dtype)
        y = torch.arange(h, device=adj_feats.device, dtype=dtype)[:, None]
        a, bxy, tx, byx, d, ty = transforms.to(dtype).reshape(b * adj, 6, 1, 1).unbind(1)
        # The transform maps current pixel indices directly to adjacent indices.
        # Half-pixel normalization works even along a singleton spatial axis.
        gx = (a * x + bxy * y + tx + .5) * (2. / w) - 1.
        gy = (byx * x + d * y + ty + .5) * (2. / h) - 1.
        warped = F.grid_sample(adj_feats.reshape(b * adj, c, h, w).to(dtype),
                               torch.stack((gx, gy), -1), mode='bilinear',
                               padding_mode='zeros', align_corners=False)
        return warped.reshape_as(adj_feats).to(adj_feats.dtype)


class _GatherBEVOp:
    @staticmethod
    def apply(adj_feats, curr_feat, flag, curr_first):
        if torch.onnx.is_in_onnx_export():
            return _ExportGather.apply(adj_feats, curr_feat, flag, curr_first)

        # At scene boundaries the plugin fills every history slot with current.
        valid = flag.reshape(-1, 1, 1, 1, 1) != 0
        history = torch.where(valid, adj_feats, curr_feat[:, None]).flatten(1, 2)
        parts = (curr_feat, history) if curr_first else (history, curr_feat)
        return torch.cat(parts, dim=1)


def _rotated_rays(camera, motion, x, y):
    """Undo image augmentation and intrinsics, then rotate into the prior camera."""
    fx, fy, cx, cy, a, b, tx, c, d, ty = camera[:10].unbind()
    inv_det = 1. / (a * d - b * c)
    px, py = x - tx, y - ty
    u = (d * px - b * py) * inv_det
    v = (a * py - c * px) * inv_det
    rx, ry = (u - cx) / fx, (v - cy) / fy
    rotation = motion[:3, :3, None, None]
    return rotation[:, 0] * rx + rotation[:, 1] * ry + rotation[:, 2]


def _stereo_logits(previous, current, ray, translation, camera, depths, bias, input_h, input_w):
    """Warp one camera and a block of depth planes with zero-padded bilinear sampling."""
    c, h, w = current.shape
    x, y, z = (ray[:, None] * depths[:, None, None] + translation[:, None, None, None]).unbind()
    fx, fy, cx, cy, a, b, tx, r, s, ty = camera[:10].unbind()
    denom = z.clamp_min(1.e-3)
    u = fx * (x / denom) + cx
    v = fy * (y / denom) + cy
    gx = (a * u + b * v + tx) / (input_w - 1) * 2. - 1.
    gy = (r * u + s * v + ty) / (input_h - 1) * 2. - 1.
    # Stack planes along the output height so grid_sample reads a single image.
    grid = torch.stack((gx, gy), -1).reshape(1, -1, w, 2)
    sampled = F.grid_sample(previous[None], grid, mode='bilinear',
                            padding_mode='zeros', align_corners=True).view(c, -1, h, w)
    sampled.masked_fill_(z[None] < 1.e-3, 0.)
    # The plugin checks one sampled channel, including zero-valued in-frame pixels.
    invalid = sampled[max(c - 4, 0)] == 0.
    cost = (current[:, None] - sampled).abs().sum(0)
    return -(cost + invalid * bias)


# Limit one sampled block to about 48 MiB of float32 features on M2 and M3.
_CHECKPOINT_OPTIONS = {'use_reentrant': False} if 'use_reentrant' in inspect.signature(checkpoint).parameters else {}
_STEREO_BLOCK_ELEMENTS = 12 * 1024 * 1024


class _StereoCostVolumeOp:
    @staticmethod
    def apply(prev_stereo, curr_stereo, curr2adjsensor, cam_params, flag,
              depth_start, depth_end, depth_step, depth_num, sid, bias, input_h, input_w):
        if torch.onnx.is_in_onnx_export():
            return _ExportStereo.apply(prev_stereo, curr_stereo, curr2adjsensor, cam_params, flag,
                                       depth_start, depth_end, depth_step, depth_num,
                                       sid, bias, input_h, input_w)

        n, c, h, w = curr_stereo.shape
        if flag.flatten()[0].item() == 0:
            # No prior frame. Empty sums give zero gradients without reading
            # uninitialized history or dividing by unset camera parameters.
            zero = prev_stereo[:0].sum() + curr_stereo[:0].sum()
            return zero.expand(n, depth_num, h, w).contiguous()

        device, dtype = curr_stereo.device, _accum_dtype(curr_stereo)
        depths = depth_bins(depth_start, depth_end, depth_step, depth_num, sid, device, dtype)
        x = torch.arange(w, device=device, dtype=dtype) * (input_w - 1) / max(w - 1, 1)
        y = torch.arange(h, device=device, dtype=dtype)[:, None] * (input_h - 1) / max(h - 1, 1)
        cameras = cam_params.reshape(n, 27).to(dtype)
        motions = curr2adjsensor.reshape(n, 4, 4).to(dtype)
        block = max(1, _STEREO_BLOCK_ELEMENTS // (c * h * w))

        volumes = []
        for i in range(n):
            camera, motion = cameras[i], motions[i]
            ray = _rotated_rays(camera, motion, x, y)
            args = (prev_stereo[i].to(dtype), curr_stereo[i].to(dtype),
                    ray, motion[:3, 3], camera)
            # Recompute large sampled blocks during backpropagation instead of
            # retaining an entire [N,C,D,H,W] volume of channel differences.
            recompute = (block < depth_num and torch.is_grad_enabled()
                         and any(t.requires_grad for t in args))
            logits = []
            for planes in depths.split(block):
                inputs = args + (planes, bias, input_h, input_w)
                if recompute:
                    part = checkpoint(_stereo_logits, *inputs, preserve_rng_state=False, **_CHECKPOINT_OPTIONS)
                else:
                    part = _stereo_logits(*inputs)
                logits.append(part)
            volumes.append(torch.cat(logits, dim=0).softmax(dim=0))
        return torch.stack(volumes).to(curr_stereo.dtype)


# The TensorRT parser expects these exact op names in the default ONNX domain.
class _ExportPool(torch.autograd.Function):
    @staticmethod
    def forward(ctx, depth, feat, ranks_depth, ranks_feat, ranks_bev,
                interval_starts, interval_lengths, out_h, out_w, out_z):
        return feat.new_zeros(_pool_shape(feat.shape[-1], out_h, out_w, out_z))

    @staticmethod
    def symbolic(g, depth, feat, ranks_depth, ranks_feat, ranks_bev,
                 interval_starts, interval_lengths, out_h, out_w, out_z):
        return g.op('bev_pool_v2', depth, feat, ranks_depth, ranks_feat, ranks_bev,
                    interval_starts, interval_lengths, output_height_i=int(out_h),
                    output_width_i=int(out_w), output_z_i=int(out_z))


class _ExportAlign(torch.autograd.Function):
    @staticmethod
    def forward(ctx, adj_feats, transforms):
        return adj_feats.clone()

    @staticmethod
    def symbolic(g, adj_feats, transforms):
        return g.op('AlignBEV', adj_feats, transforms)


class _ExportGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, adj_feats, curr_feat, flag, curr_first):
        b, adj, c, h, w = adj_feats.shape
        return curr_feat.new_zeros((b, (adj + 1) * c, h, w))

    @staticmethod
    def symbolic(g, adj_feats, curr_feat, flag, curr_first):
        return g.op('GatherBEV', adj_feats, curr_feat, flag, curr_first_i=int(curr_first))


class _ExportStereo(torch.autograd.Function):
    @staticmethod
    def forward(ctx, prev_stereo, curr_stereo, curr2adjsensor, cam_params, flag,
                depth_start, depth_end, depth_step, depth_num, sid, bias, input_h, input_w):
        n, _, h, w = curr_stereo.shape
        return curr_stereo.new_zeros((n, int(depth_num), h, w))

    @staticmethod
    def symbolic(g, prev_stereo, curr_stereo, curr2adjsensor, cam_params, flag,
                 depth_start, depth_end, depth_step, depth_num, sid, bias, input_h, input_w):
        return g.op('StereoCostVolume', prev_stereo, curr_stereo, curr2adjsensor,
                    cam_params, flag, depth_start_f=float(depth_start),
                    depth_end_f=float(depth_end), depth_step_f=float(depth_step),
                    depth_num_i=int(depth_num), sid_i=int(sid), bias_f=float(bias),
                    input_h_i=int(input_h), input_w_i=int(input_w))
