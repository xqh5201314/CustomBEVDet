"""Exercise the actual training loop with a cheap stochastic CPU model."""

import random
from types import SimpleNamespace

import mmcv
import numpy as np
import pytest
import torch

from custom_bev import train
from custom_bev.strategy import configure, learning_rate, selection


class Synthetic:
    cameras = ['camera']

    def __len__(self):
        return 7

    def __getitem__(self, i):
        return dict(
            img=torch.tensor([i, random.random(), np.random.random(), torch.rand(()).item()])
        )


class Tiny(torch.nn.Module):
    def __init__(self, *_):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.rand(4))
        self.samples = []

    def train_step(self, batch, optimizer):
        x = batch['img']
        self.samples.extend(x.tolist())
        loss = ((x @ self.weight) - 1).square().mean()
        return dict(loss=loss, num_samples=len(x), log_vars=dict(loss=loss.item()))


def config(**values):
    cfg = mmcv.Config(
        dict(
            task='occ',
            occ_mode='three',
            lr=0.02,
            grad_clip=10.0,
            batch_size=2,
            workers=0,
            epochs=3,
            warmup_steps=2,
            lr_schedule='cosine',
            accum_steps=2,
            record_val=False,
        )
    )
    cfg.update(values)
    configure(SimpleNamespace(resume=None), cfg)
    return cfg


@pytest.mark.parametrize('workers', [0, 2])
def test_rng_order_and_optimizer_match_after_resume(tmp_path, monkeypatch, workers):
    if workers:
        from multiprocessing.connection import Listener

        try:
            with Listener(family='AF_UNIX'):
                pass
        except PermissionError:
            pytest.skip('Local sockets for multiprocessing are blocked')
    monkeypatch.setattr(train, 'detector_config', lambda cfg: None)
    monkeypatch.setattr(train, 'init_model', lambda *args: None)
    built = []

    def build(_):
        built.append(Tiny())
        return built[-1]

    monkeypatch.setattr(train, 'build_detector', build)
    cfg = config(workers=workers)

    def run(name, pause=None, ckpt=None):
        folder = tmp_path / name
        folder.mkdir(exist_ok=True)
        seed = 222 if ckpt else 42
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        train.train(cfg, Synthetic(), [], folder, torch.device('cpu'), ckpt, stop_after=pause)
        return torch.load(str(folder / 'latest.pth'), map_location='cpu')

    full = run('full')
    split = run('split', pause=1)
    resumed = run('split', ckpt=split)
    assert built[0].samples == built[1].samples + built[2].samples
    assert [r['optimization'] for r in full['history']] == [
        r['optimization'] for r in resumed['history']
    ]
    assert resumed['updates'] == full['updates'] == 6
    assert torch.equal(full['state_dict']['weight'], resumed['state_dict']['weight'])
    for key in ('exp_avg', 'exp_avg_sq'):
        assert torch.equal(
            full['optimizer']['state'][0][key], resumed['optimizer']['state'][0][key]
        )


def test_accumulation_matches_unbalanced_full_batch():
    def step(batch_size, accum):
        model = Tiny()
        model.weight.data.zero_()
        cfg = config(batch_size=batch_size, accum_steps=accum, epochs=1, warmup_steps=0)
        data = [dict(img=torch.tensor([float(i), 0.0, 0.0, 0.0])) for i in range(5)]
        batches = train.loader(data, cfg)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.02)
        train.run_epoch(model, batches, torch.device('cpu'), cfg, 1, optimizer)
        return model.weight.detach()

    assert torch.allclose(step(2, 3), step(5, 1))
    assert torch.allclose(step(2, 2), step(4, 1))


def test_warmup_cosine_and_horizon():
    cfg = config()
    assert [learning_rate(cfg, step, 5) for step in range(5)] == pytest.approx(
        [0.01, 0.02, 0.01505, 0.00515, 0.0002]
    )
    with pytest.raises(ValueError):
        learning_rate(cfg, 0, 1)
    cfg.epochs += 1
    with pytest.raises(ValueError, match='horizon'):
        configure(SimpleNamespace(resume='latest.pth'), cfg)


@pytest.mark.parametrize(
    'task,mode,primary',
    [
        ('det', 'binary', 'mAP'),
        ('occ', 'binary', 'occupied_iou'),
        ('occ', 'three', 'miou'),
        ('occ', 'semantic', 'miou'),
    ],
)
def test_selection_and_resume_safe_aliases(tmp_path, task, mode, primary):
    cfg = config(task=task, occ_mode=mode)
    assert cfg.best_metric == primary
    best = {}
    for epoch, value in [(1, 0.6), (2, 0.4)]:
        r = dict(epoch=epoch, val=dict(loss=3 - epoch), metrics={primary: value})
        changed = selection(cfg, r, best)
        state = dict(
            config=dict(data_root='/private'),
            selection=dict(primary=primary, best=best),
            epoch=epoch,
            cameras=[],
            history=[r],
            supervised={},
            state_dict={},
            optimizer={},
        )
        train.save_best(tmp_path, state, changed)
    selected = torch.load(str(tmp_path / 'best.pth'))
    assert selected['epoch'] == 1
    assert 'optimizer' not in selected and 'data_root' not in selected['config']
    assert torch.load(str(tmp_path / 'best_loss.pth'))['epoch'] == 2
    assert torch.load(str(tmp_path / best[primary]['path']))['epoch'] == 1
    assert r['best_epoch'] == 1


def test_metric_prerequisites():
    with pytest.raises(ValueError, match='best-metric'):
        config(task='det', best_metric='miou')
    with pytest.raises(ValueError, match='NDS'):
        selection(config(task='det', best_metric='NDS'), dict(epoch=1, val={'loss': 1.0}), {})
    assert config(overfit_frames=2, image_aug={'scale': 1.1}).image_aug is None


def test_legacy_best_survives_migration_and_new_work_dir(tmp_path):
    history = [dict(epoch=1, val=dict(loss=0.5)), dict(epoch=2, val=dict(loss=0.6))]
    legacy = dict(epoch=1, config={}, history=history[:1], state_dict={})
    torch.save(legacy, tmp_path / 'best.pth')
    (tmp_path / 'epochs').mkdir()
    (tmp_path / 'epochs' / '001.json').write_text('[]')
    latest = dict(epoch=2, config={}, history=history)
    best = {'loss': dict(epoch=1, value=0.5, path='best_loss.pth')}
    train.carry_best(tmp_path, tmp_path, latest, best, 'loss')
    new = tmp_path / 'branch'
    new.mkdir()
    latest.update(config=dict(data_fingerprint='new'), selection=dict(primary='loss', best=best))
    train.carry_best(tmp_path, new, latest, best, 'loss')
    assert (new / 'epochs' / '001.json').read_text() == '[]'
    for name in ('best_loss.pth', 'best.pth'):
        assert torch.load(new / name)['epoch'] == 1
    latest['history'][0]['val']['loss'] = 0.8
    with pytest.raises(ValueError, match='disagree'):
        train.carry_best(tmp_path, new, latest, best, 'loss')


def test_latest_recovers_interrupted_best_save(tmp_path):
    (tmp_path / 'best.pth').write_bytes(b'stale')
    latest = dict(epoch=2, config={}, history=[{}, {}], cameras=[], state_dict={}, supervised={})
    best = {'mAP': dict(epoch=2, value=0.2, path='best_map.pth')}
    train.carry_best(tmp_path, tmp_path, latest, best, 'mAP')
    assert torch.load(tmp_path / 'best.pth')['epoch'] == 2
    assert (tmp_path / 'best_map.pth').read_bytes() == (tmp_path / 'best.pth').read_bytes()


def test_report_tracks_actual_validation_choice():
    from custom_bev.report import best as best_row
    from custom_bev.strategy import selection_label

    rows = [
        dict(epoch=1, val=dict(loss=2)),
        dict(
            epoch=2, val=dict(loss=1), best_epoch=1, best_metric='NDS_custom', metrics={'mAP': 0.0}
        ),
    ]
    assert best_row(rows)['epoch'] == 1
    assert selection_label(rows) == '验证 NDS_custom 最高'
    assert selection_label([dict(metrics={'miou': 0.1})]) == '验证 mIoU 最高'
