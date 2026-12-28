import inspect
import io
from types import SimpleNamespace

import pytest
import torch

from custom_bev.family.ops import _BEVPoolV2Op
from custom_bev.family.voxel import VoxelEncoder


def _history(flag=1):
    prev = torch.arange(512 * 2 * 4, dtype=torch.float32).reshape(1, 1, 512, 2, 4)
    return dict(adj_feats=prev, transforms=torch.tensor([[[1., 0., 1., 0., 1., 0.]]]),
                flag=torch.tensor([[flag]], dtype=torch.int32))


def test_voxel_output_axes_and_head_only_training():
    encoder = VoxelEncoder(SimpleNamespace(temporal=False)).eval()
    # Route one nonzero voxel to class 7 without mixing neighbouring locations.
    with torch.no_grad():
        encoder.stem[0].weight.zero_()
        encoder.stem[0].weight[0, 8] = 1.
        encoder.residual[-1].weight.zero_()
        encoder.occ_head.weight.zero_()
        encoder.occ_head.bias.zero_()
        encoder.occ_head.weight[7, 0] = 1.
    encoder.requires_grad_(False)
    encoder.occ_head.requires_grad_(True)
    bev = torch.zeros(1, 16, 2, 4, 32)
    bev[0, 12, 1, 3, 8] = 2.
    output = encoder(bev, {})
    assert set(output) == {'occ_logits'}
    logits = output['occ_logits']
    assert logits.shape == (1, 4, 2, 16, 18)
    assert logits.nonzero().tolist() == [[0, 3, 1, 12, 7]]
    logits.square().mean().backward()
    assert encoder.occ_head.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in encoder.stem.parameters())


@pytest.mark.parametrize('flag', [0, 1])
def test_voxel_history_layout_warp_order_and_gradients(flag):
    encoder = VoxelEncoder(SimpleNamespace(temporal=True))
    bev = torch.randn(1, 16, 2, 4, 32, requires_grad=True)
    inputs = _history(flag)
    inputs['adj_feats'].requires_grad_()
    observed = []
    hook = encoder.stem.register_forward_pre_hook(lambda module, args: observed.append(args[0]))
    output = encoder(bev, inputs)
    hook.remove()
    current = bev.permute(0, 4, 1, 2, 3)
    cache = output['curr_bevfeat']
    assert cache.shape == (1, 512, 2, 4)
    assert torch.equal(cache[:, 9 * 16 + 13], bev[:, 13, :, :, 9])
    assert torch.equal(observed[0][:, :32], current)
    shifted = torch.zeros_like(cache)
    shifted[..., :-1] = inputs['adj_feats'][:, 0, :, :, 1:]
    expected = shifted.view_as(current) if flag else current
    assert torch.equal(observed[0][:, 32:], expected)
    output['occ_logits'].square().mean().backward()
    assert bev.grad.abs().sum() > 0
    assert (inputs['adj_feats'].grad.abs().sum() > 0).item() == bool(flag)
    assert encoder.residual[0].weight.grad.abs().sum() > 0


def test_voxel_onnx_keeps_3d_pool_and_temporal_plugins():
    class Graph(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = VoxelEncoder(SimpleNamespace(temporal=True))

        def forward(self, depth, feat, rd, rf, rb, starts, lengths, adj, transforms, flag):
            bev = _BEVPoolV2Op.apply(depth, feat, rd, rf, rb, starts, lengths, 2, 4, 16)
            out = self.encoder(bev, dict(adj_feats=adj, transforms=transforms, flag=flag))
            return out['occ_logits'].argmax(-1), out['curr_bevfeat']

    ranks = tuple(torch.zeros(1, dtype=torch.int32) for _ in range(4)) + (torch.ones(1, dtype=torch.int32),)
    inputs = (torch.ones(1, 1, 1, 1), torch.ones(1, 1, 1, 32)) + ranks + tuple(_history().values())
    options = {'enable_onnx_checker': False, 'dynamo': False}
    params = inspect.signature(torch.onnx.export).parameters
    output = io.BytesIO()
    torch.onnx.export(Graph().eval(), inputs, output, opset_version=13,
                      **{k: v for k, v in options.items() if k in params})
    for op in (b'bev_pool_v2', b'output_z', b'AlignBEV', b'GatherBEV', b'Conv', b'ArgMax'):
        assert op in output.getvalue()
