import inspect
import io

import numpy as np
import pytest
import torch

from custom_bev.family import ops


def test_pool_uses_interval_starts_lengths_and_zyx_ranks():
    depth = torch.tensor([.25, .5, .75], requires_grad=True)
    feat = torch.tensor([[[[1., 3., 5.], [2., 4., 6.]]]], requires_grad=True)
    # Padding between intervals and non-leading BEV ranks must never be read.
    ranks = [torch.tensor(x, dtype=torch.int32) for x in (
        [99, 2, 0, 99, 1], [99, 0, 1, 99, 0], [99, 5, 99, 99, 9], [1, 4], [2, 1])]
    pooled = ops._BEVPoolV2Op.apply(depth, feat, *ranks, 2, 3, 2)
    expected = torch.zeros(1, 2, 2, 3, 3)
    expected[0, 0, 1, 2] = torch.tensor([1.25, 3.25, 5.25])
    expected[0, 1, 1, 0] = torch.tensor([.5, 1.5, 2.5])
    assert torch.equal(pooled, expected)
    pooled.sum().backward()
    assert depth.grad.tolist() == [12., 9., 9.]
    assert feat.grad.flatten().tolist() == [1.25] * 3 + [.25] * 3


def test_pool_empty_frustum_is_differentiable():
    empty = torch.empty(0, dtype=torch.int32)
    depth = torch.ones(1, 2, 1, 1, requires_grad=True)
    feat = torch.ones(1, 1, 1, 2, requires_grad=True)
    pooled = ops._BEVPoolV2Op.apply(depth, feat, *([empty] * 5), 3, 4, 1)
    assert torch.equal(pooled, torch.zeros(1, 3, 4, 2))
    pooled.sum().backward()
    assert not depth.grad.any() and not feat.grad.any()


def test_align_affine_pixel_coordinates_and_zero_padding():
    adj = torch.tensor([[2., 4., 8.], [10., 14., 18.]]).repeat(1, 2, 1, 1, 1).requires_grad_()
    transforms = torch.tensor([[[1., 0., .5, 0., 1., -.5],
                                [0., 1., 0., -1., 0., 1.]]], requires_grad=True)
    aligned = ops._AlignBEVOp.apply(adj, transforms)
    expected = torch.tensor([[[1.5, 3., 2.], [7.5, 11., 6.5]],
                             [[10., 2., 0.], [14., 4., 0.]]])
    assert torch.allclose(aligned[0, :, 0], expected, atol=1.e-6)
    aligned.sum().backward()
    assert adj.grad.abs().sum() > 0 and transforms.grad.abs().sum() > 0


@pytest.mark.parametrize('curr_first', [0, 1])
def test_gather_scene_boundaries_and_channel_order(curr_first):
    adj = torch.arange(1., 9.).reshape(2, 2, 2, 1, 1).requires_grad_()
    curr = torch.arange(9., 13.).reshape(2, 2, 1, 1).requires_grad_()
    flag = torch.tensor([[0], [1]], dtype=torch.int32)
    output = ops._GatherBEVOp.apply(adj, curr, flag, curr_first)
    second = [11, 12, 5, 6, 7, 8] if curr_first else [5, 6, 7, 8, 11, 12]
    assert output.flatten(1).tolist() == [[9, 10] * 3, second]
    output.sum().backward()
    assert curr.grad.flatten().tolist() == [3., 3., 1., 1.]
    assert adj.grad.flatten().tolist() == [0.] * 4 + [1.] * 4


def test_sdk_depth_endpoints():
    sid = ops.depth_bins(1., 45., .5, 88, True, 'cpu')
    linear = ops.depth_bins(1., 45., .5, 88, False, 'cpu')
    assert torch.allclose(sid[[0, -1]], torch.tensor([1., 44.]))
    assert torch.allclose(sid[1:] / sid[:-1], torch.full((87,), 44. ** (1. / 87)))
    assert torch.equal(linear, torch.arange(1., 45., .5))


def test_stereo_first_frame_ignores_uninitialized_history():
    prev = torch.full((2, 5, 2, 3), float('nan'), requires_grad=True)
    curr = torch.ones_like(prev, requires_grad=True)
    cv = ops._StereoCostVolumeOp.apply(prev, curr, torch.zeros(1, 2, 4, 4),
                                       torch.zeros(1, 2, 27), torch.tensor([[0]]),
                                       1., 5., 1., 4, 0, 5., 2, 3)
    assert torch.equal(cv, torch.zeros(2, 4, 2, 3))
    cv.sum().backward()
    assert not prev.grad.any() and not curr.grad.any()


def test_stereo_penalizes_one_zero_channel_and_points_behind_camera():
    prev = torch.ones(2, 5, 2, 3)
    prev[:, 1] = torch.tensor([2., 0., 2.])
    curr = torch.ones_like(prev)
    curr[:, 1] = 0.
    cam = torch.zeros(1, 2, 27)
    cam[:, :, [0, 1, 4, 8]] = 1.
    motion = torch.eye(4).repeat(1, 2, 1, 1)
    motion[0, 0, 0, 3] = 1.
    motion[0, 1, 2, 3] = -1.
    cv = ops._StereoCostVolumeOp.apply(prev, curr, motion, cam, torch.tensor([[1]]),
                                       1., 3., 1., 2, 0, 5., 2, 3)
    # At the origin, camera 0 samples channel C-4 at x=1 and x=0.5.
    # Camera 1 has z=0 then z=1, so its first cost is sum(abs(curr)) + bias.
    expected = torch.tensor([[-5., -1.], [-9., -2.]]).softmax(1)
    assert torch.allclose(cv[:, :, 0, 0], expected)


def _reference_costs(prev, curr, motion, camera, depths, input_h, input_w):
    """Scalar reference with full camera matrices and a bilinear tent kernel."""
    _, h, w = curr.shape
    fx, fy, cx, cy = camera[:4]
    intrinsics = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
    post = np.eye(3)
    post[:2] = camera[4:10].reshape(2, 3)
    projection = post @ intrinsics
    scale = np.array([(input_w - 1) / (w - 1), (input_h - 1) / (h - 1)])
    costs = np.empty((len(depths), h, w))
    for d, y, x in np.ndindex(costs.shape):
        ray = np.linalg.solve(projection, [scale[0] * x, scale[1] * y, 1.])
        point = motion[:3, :3] @ (ray * depths[d]) + motion[:3, 3]
        sample = np.zeros(curr.shape[0])
        if point[2] >= 1.e-3:
            gx, gy = (projection @ point)[:2] / point[2] / scale
            for row, col in np.ndindex(h, w):
                weight = max(0., 1. - abs(gx - col)) * max(0., 1. - abs(gy - row))
                sample += prev[:, row, col] * weight
        costs[d, y, x] = np.abs(sample - curr[:, y, x]).sum() + 5. * (sample[0] == 0)
    return torch.from_numpy(-costs).softmax(0)


@pytest.mark.parametrize('sid,depths', [(0, [1., 2., 3.]), (1, [1., 2., 4.])])
def test_stereo_warp_and_checkpoint_gradients(monkeypatch, sid, depths):
    rng = np.random.RandomState(7)
    prev = torch.from_numpy(rng.rand(2, 4, 3, 4)).requires_grad_()
    curr = torch.from_numpy(rng.rand(2, 4, 3, 4)).requires_grad_()
    cam = torch.zeros(1, 2, 27, dtype=torch.float64)
    cam[0, :, :10] = torch.tensor([[4., 3., 2., 3., .8, .1, -2., -.1, .8, 1.],
                                  [2., 5., 1., 2., 0., -1., 7., 1., 0., -1.]])
    motion = torch.eye(4, dtype=torch.float64).repeat(1, 2, 1, 1)
    motion[0, :, :3, 3] = torch.tensor([[.4, -.5, .1], [-.8, .5, -.2]])
    motion[0, 1, :2, :2] = torch.tensor([[.8, -.6], [.6, .8]])
    inputs = (prev, curr, motion, cam, torch.tensor([1]), 1., 5., 1., 3, sid, 5., 7, 9)
    expected = torch.stack([
        _reference_costs(prev[i].detach().numpy(), curr[i].detach().numpy(),
                         motion[0, i].numpy(), cam[0, i].numpy(), depths, 7, 9)
        for i in range(2)])
    eager = ops._StereoCostVolumeOp.apply(*inputs)
    assert torch.allclose(eager, expected, atol=1.e-10, rtol=1.e-10)
    eager[:, 0].sum().backward()
    grads = (prev.grad.clone(), curr.grad.clone())
    prev.grad = curr.grad = None

    # Force one plane per block, as on the large M3 input with limited memory.
    monkeypatch.setattr(ops, '_STEREO_BLOCK_ELEMENTS', prev[0].numel())
    chunked = ops._StereoCostVolumeOp.apply(*inputs)
    assert torch.allclose(chunked, expected, atol=1.e-10, rtol=1.e-10)
    chunked[:, 0].sum().backward()
    for tensor, reference in zip((prev, curr), grads):
        assert reference.abs().sum() > 0
        assert torch.allclose(tensor.grad, reference)


class _PluginGraph(torch.nn.Module):
    def forward(self, prev, curr, motion, cam, adj, transforms, flag, rd, rf, rb, starts, lengths):
        # A stereo feature feeds the custom op, another normal subgraph and
        # the final output. This checks that partitioning preserves branches.
        stereo = curr + .25
        depth = ops._StereoCostVolumeOp.apply(prev, stereo, motion, cam, flag,
                                              1., 5., 1., 3, 1, 5., 2, 3)
        bev = ops._BEVPoolV2Op.apply(depth, stereo.permute(0, 2, 3, 1),
                                     rd, rf, rb, starts, lengths, 2, 3, 1)
        current = bev.permute(0, 3, 1, 2)
        aligned = ops._AlignBEVOp.apply(adj, transforms)
        features = ops._GatherBEVOp.apply(aligned, current, flag, 0)
        return features * .5, current, stereo


def _export():
    cam = torch.zeros(1, 1, 27)
    cam[0, 0, [0, 1, 4, 8]] = 1.
    motion = torch.eye(4)[None, None]
    motion[0, 0, 0, 3] = .75
    prev = torch.arange(24.).reshape(1, 4, 2, 3) / 24.
    ranks = torch.arange(6, dtype=torch.int32)
    inputs = dict(prev=prev, curr=1. - prev, motion=motion, cam=cam, adj=prev[None],
                  transforms=torch.tensor([[[1., 0., .5, 0., 1., 0.]]]),
                  flag=torch.ones(1, 1, dtype=torch.int32),
                  rd=torch.tensor([0, 7, 14, 3, 10, 17], dtype=torch.int32),
                  rf=ranks, rb=ranks.clone(), starts=ranks.clone(), lengths=torch.ones_like(ranks))
    options = {'enable_onnx_checker': False, 'dynamo': False}
    params = inspect.signature(torch.onnx.export).parameters
    output = io.BytesIO()
    torch.onnx.export(_PluginGraph(), tuple(inputs.values()), output, opset_version=13,
                      input_names=list(inputs), output_names=['features', 'curr_bevfeat', 'curr_stereo_feat'],
                      **{k: v for k, v in options.items() if k in params})
    return inputs, output.getvalue()


def test_onnx_uses_tensor_rt_plugins():
    _, blob = _export()
    for name in ('bev_pool_v2', 'AlignBEV', 'GatherBEV', 'StereoCostVolume',
                 'output_height', 'output_width', 'output_z', 'curr_first',
                 'depth_start', 'depth_end', 'depth_step', 'depth_num', 'sid', 'bias',
                 'input_h', 'input_w'):
        assert name.encode() in blob


def test_hybrid_ort_matches_eager_across_scene_boundary(tmp_path):
    onnx = pytest.importorskip('onnx')
    pytest.importorskip('onnxruntime')
    from custom_bev.family.ort import Runner

    inputs, blob = _export()
    path = tmp_path / 'tiny.onnx'
    path.write_bytes(blob)
    runner = Runner(path, 'cpu')
    for flag in (0, 1):
        inputs['flag'].fill_(flag)
        expected = _PluginGraph()(*inputs.values())
        actual = runner(inputs)
        assert tuple(actual) == ('features', 'curr_bevfeat', 'curr_stereo_feat')
        for got, want in zip(actual.values(), expected):
            assert got.device.type == 'cpu' and torch.allclose(got, want)
    assert path.read_bytes() == blob
    with pytest.raises(ValueError, match='Missing ONNX inputs'):
        runner({})
    fused = onnx.load_from_string(blob)
    fused.graph.node[-1].op_type = 'TRT_FusedOccHead'
    path.write_bytes(fused.SerializeToString())
    with pytest.raises(ValueError, match='unfused'):
        Runner(path, 'cpu')
