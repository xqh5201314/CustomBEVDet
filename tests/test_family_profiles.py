from dataclasses import replace

import json

import pytest
import torch

from custom_bev.family.__main__ import output_directory
from custom_bev.family.evaluation import check_manifest, comparison, differences
from custom_bev.family.export import _fold, example
from custom_bev.family.model import FamilyModel, deployment, load
from custom_bev.family.multihead import HEADS as MULTI
from custom_bev.family.pipeline import train_mode
from custom_bev.family.profiles import get, PROFILES


def test_profile_coverage_and_io():
    assert len({p.config for p in PROFILES.values()}) == 16
    assert sum(bool(p.engine) for p in PROFILES.values()) == 7
    assert get('bevdet_multi').outputs == MULTI
    assert get('m1').depth == (1., 45., .5)
    assert get('m2').sid and not get('m3').sid
    assert get('m3').stereo_channels == 128
    assert get('panoptic').depth[-1] == 1.
    assert get('joint').outputs[-1] == 'cls_occ_label'
    for p in PROFILES.values():
        assert p.temporal == ('curr_bevfeat' in p.outputs) == ('adj_feats' in p.inputs)
        assert p.stereo == ('curr_stereo_feat' in p.outputs) == ('prev_stereo_feat' in p.inputs)
        assert not p.stereo or p.temporal and p.cam_params
        assert p.grid * p.step == pytest.approx(p.bounds[3] - p.bounds[0])


def test_deployment_panoptic_and_logits():
    raw = dict(occ_logits=torch.tensor([[[[[2., 3.]]]]]), heatmap_0=torch.zeros(1), reg_0=torch.ones(2))
    deployed = deployment(raw, get('panoptic'))
    assert tuple(deployed) == ('cls_occ_label', 'inst_center', 'inst_offset')
    assert deployed['cls_occ_label'].item() == 1
    assert deployed['inst_center'].item() == .5
    assert 'occ_logits' in raw


def test_export_example_history_shapes():
    p = get('flashocc_4d_longterm')
    feed = dict(zip(p.inputs, example(p, 'cpu')))
    assert feed['adj_feats'].shape == (1, 8, 64, 200, 200)
    assert feed['transforms'].shape == (1, 8, 6)
    assert feed['flag'].dtype == torch.int32


def test_native_small_forward_backprop_and_fold():
    # Keep the actual ResNet, view transformer and head. Shrink camera tensors.
    p = replace(get('m0'), size=(32, 64))
    m = FamilyModel(p)
    train_mode(m, 'heads')
    assert not m.img_backbone.training and m.occ_head.training
    assert not m.img_backbone.conv1.weight.requires_grad
    x = dict(zip(p.inputs, example(p, 'cpu')))
    x['img'].normal_()
    x['ranks_feat'].remainder_(8)
    with torch.no_grad():
        before = m.img_backbone(x['img'])[-1]
        _fold(m.img_backbone)
        assert torch.allclose(before, m.img_backbone(x['img'])[-1], atol=1.e-5)
    logits = m(x)['occ_logits']
    assert logits.shape == (1, 200, 200, 16, 18)
    logits[..., 1].mean().backward()
    assert m.occ_head.predicter[-1].weight.grad.abs().sum() > 0


def test_comparison_valid_counts_and_score_deltas():
    base = dict(cls_occ_label=torch.tensor([1, 2]), feat=torch.tensor([1., 2.]))
    actual = dict(cls_occ_label=torch.tensor([1, 0]), feat=torch.tensor([2., 0.]))
    rows = [dict(differences={'candidate': differences(base, actual, dict(occ=torch.tensor(v)))})
            for v in ([1, 255], [1, 2])]
    stats = comparison(rows, {'torch': {'occ': {'miou': .45}}, 'candidate': {'occ': {'miou': .42}}})
    label = stats['candidate']['outputs']['cls_occ_label']
    assert label['agreement'] == .5 and label['valid_agreement'] == pytest.approx(2/3)
    assert stats['candidate']['gt_delta']['miou'] == pytest.approx(-.03)
    assert stats['candidate']['outputs']['feat'] == dict(mae=1.5, max_abs=2.)
    assert 'valid' not in differences(base, actual, {})['cls_occ_label']
    with pytest.raises(ValueError, match='shape'):
        differences(base, dict(actual, feat=torch.zeros(1)), {})


def test_refuse_wrong_checkpoint_and_sdk_writes(tmp_path):
    sdk = tmp_path / 'TRT_FlashOcc'
    sdk.mkdir()
    link = tmp_path / 'link'
    link.symlink_to(sdk, target_is_directory=True)
    with pytest.raises(ValueError, match='read-only'):
        output_directory(link / 'test', sdk)
    assert not (sdk / 'test').exists()
    path = tmp_path / 'checkpoint.pth'
    torch.save(dict(family=get('m0').name, state_dict={}), str(path))
    dummy = torch.nn.Linear(1, 2)
    dummy.profile = get('m1')
    with pytest.raises(ValueError, match='mismatch'):
        load(dummy, path)


def test_wrong_occupancy_plan_does_not_reach_cuda(tmp_path):
    engine = tmp_path / 'm0.engine'
    manifest = tmp_path / 'm0.engine.manifest.json'
    p = get('m0')
    data = dict(config_file='cfgs/flashocc_m0.yaml',
                tensors=[dict(name=k, io='input') for k in p.inputs] +
                        [dict(name=k, io='output') for k in p.outputs])
    manifest.write_text(json.dumps(data))
    check_manifest(engine, p)
    with pytest.raises(ValueError, match='does not match'):
        check_manifest(engine, get('m1'))
