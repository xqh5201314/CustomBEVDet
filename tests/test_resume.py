"""Epoch-boundary state, input integrity and CLI compatibility."""

import random
import shutil
import sys

import numpy as np
import pytest
import torch

from custom_bev import main
from custom_bev.dataset import LidarFrameDataset
from custom_bev.geometry import read_json, write_json
from custom_bev.occupancy import RayOccupancyDataset
from custom_bev.resume import (
    capture_rng_state,
    data_fingerprint,
    restore_rng_state,
    validate_resume_checkpoint,
)
from custom_bev.semantic_dataset import SemanticOccupancyDataset
from custom_bev.taxonomy import label_path


def test_rng_roundtrip_after_rebuilding_model(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: False)
    initial = capture_rng_state()

    def draw():
        return random.random(), np.random.randn(), torch.randperm(8).tolist()

    try:
        draw()  # also exercise NumPy's cached normal variate
        path = tmp_path / 'latest.pth'
        torch.save(dict(rng_state=capture_rng_state()), path)
        expected = [draw(), draw()]
        torch.nn.Linear(12, 4)
        restore_rng_state(torch.load(path, map_location='cpu'))
        assert [draw(), draw()] == expected
        with pytest.warns(RuntimeWarning, match='no RNG state'):
            restore_rng_state({})
        with pytest.raises(ValueError, match='Missing RNG'):
            restore_rng_state(dict(config=dict(data_fingerprint='sample')))
        with pytest.raises(ValueError, match='Incomplete RNG'):
            restore_rng_state(dict(rng_state={}))
    finally:
        restore_rng_state(dict(rng_state=initial))


def test_all_cuda_streams_and_device_count_change(monkeypatch):
    streams = [torch.tensor([1], dtype=torch.uint8), torch.tensor([2], dtype=torch.uint8)]
    restored = []
    monkeypatch.setattr(torch.cuda, 'is_initialized', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 2)
    monkeypatch.setattr(torch.cuda, 'get_rng_state_all', lambda: streams)
    monkeypatch.setattr(torch.cuda, 'set_rng_state_all', restored.extend)
    checkpoint = dict(rng_state=capture_rng_state())
    restore_rng_state(checkpoint)
    assert restored == streams
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    with pytest.warns(RuntimeWarning, match='device count'):
        restore_rng_state(checkpoint)
    assert restored == streams + streams[:1]


def scene(root):
    write_json(
        root / 'calib.json',
        dict(front=dict(camera_intrinsic=np.eye(3).tolist(), cam2lidar=np.eye(4).tolist())),
    )
    frames = []
    for i, split in enumerate(('train', 'train', 'val'), 1):
        frame = dict(
            timestamp=i,
            split=split,
            cams=dict(front=f'{i}.png'),
            lidar=f'{i}.bin',
            point_labels=f'{i}.hits.npy',
            anns=f'{i}.json',
        )
        (root / f'{i}.png').write_bytes(bytes([i]))
        (root / frame['lidar']).write_bytes(bytes([i]))
        (root / frame['point_labels']).write_bytes(bytes([i]))
        write_json(root / frame['anns'], [])
        if i == 2:
            frame['occ18'] = 'custom.npz'
            frame['sweeps'] = [
                dict(
                    timestamp=0,
                    lidar='past.bin',
                    point_labels='past.npy',
                    anns='past.json',
                    sweep2lidar=np.eye(4).tolist(),
                )
            ]
            for file in ('past.bin', 'past.npy', 'past.json'):
                (root / file).write_bytes(b'past')
        label = label_path(root, frame)
        label.parent.mkdir(exist_ok=True)
        label.write_bytes(bytes([i]))
        frames.append(frame)
    write_json(root / 'frames.json', frames)


@pytest.mark.parametrize(
    'kind,extra,files',
    [
        (LidarFrameDataset, {}, ['1.json', '3.json', '1.bin']),
        (
            RayOccupancyDataset,
            dict(occ_mode='three', occ_sweeps=1, bev_step=1.0, z_bins=8),
            ['2.json', '3.bin', '3.hits.npy', 'past.bin', 'past.npy', 'past.json'],
        ),
        (
            SemanticOccupancyDataset,
            dict(bev_step=1.0, z_bins=8),
            ['occ18/1.npz', 'custom.npz', 'occ18/3.npz'],
        ),
    ],
)
def test_fingerprint_covers_inputs_order_and_relocation(tmp_path, kind, extra, files):
    root = tmp_path / 'data'
    scene(root)

    def dataset(base, split):
        return kind(
            root=base,
            classes=['car'],
            input_size=[32, 32],
            split=split,
            pc_range=[-8, -8, -4, 8, 8, 4],
            lidar_dim=5,
            depth=[1.0, 5.0, 1.0],
            training=split == 'train',
            **extra,
        )

    train, val = dataset(root, 'train'), dataset(root, 'val')
    original = data_fingerprint(train, val)
    copy = tmp_path / 'copy'
    shutil.copytree(root, copy)
    assert data_fingerprint(dataset(copy, 'train'), dataset(copy, 'val')) == original
    for name in ['1.png', '3.png', 'calib.json'] + files:
        path = root / name
        content = path.read_bytes()
        path.write_bytes(bytes([content[0] ^ 1]) + content[1:])
        assert data_fingerprint(train, val) != original, name
        path.write_bytes(content)
    assert data_fingerprint(train, val) == original
    train.records.reverse()
    assert data_fingerprint(train, val) != original


def parse(monkeypatch, *options):
    monkeypatch.setattr(sys, 'argv', ['main', 'train', *map(str, options)])
    args = main.arguments()
    cfg, state = main.configured(args)
    return args, cfg, state


def checkpoint(config):
    state = dict(
        config=config,
        cameras=['front'],
        state_dict={},
        supervised={},
        optimizer={},
        epoch=1,
        history=[dict(epoch=1)],
    )
    if 'data_fingerprint' in config:
        state.update(
            rng_state=capture_rng_state(),
            updates=1,
            selection=dict(primary=config['best_metric'], best={}),
        )
    return state


def test_cli_resume_preserves_run_and_rejects_edited_inputs(tmp_path, monkeypatch):
    root, work = tmp_path / 'data', tmp_path / 'work'
    scene(root)
    latest = work / 'latest.pth'
    calls = []

    def train(cfg, train_set, val_set, directory, device, state, stop_after, resume_dir=None):
        assert directory == work
        calls.append((dict(cfg), stop_after))
        if state is None:
            torch.save(checkpoint(dict(cfg)), latest)

    monkeypatch.setattr(main, 'train', train)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(
        sys,
        'argv',
        [
            'main',
            'train',
            '--data',
            str(root),
            '--work-dir',
            str(work),
            '--task',
            'occ',
            '--occ-mode',
            'semantic',
            '--seed',
            '17',
            '--record-val',
            '--no-image-aug',
            '--accum-steps',
            '3',
            '--stop-after',
            '1',
            '--lr-schedule',
            'cosine',
            '--epochs',
            '5',
        ],
    )
    main.main()
    monkeypatch.setattr(
        sys, 'argv', ['main', 'train', '--resume', str(latest), '--aug-profile', 'flashocc']
    )
    main.main()
    assert calls[0][0] == calls[1][0]
    assert [stop for _, stop in calls] == [1, None]
    settings = read_json(work / 'settings.json')
    assert settings['seed'] == 17 and settings['data'] == str(root)
    assert settings['config']['image_aug'] is None and settings['config']['record_val']
    (root / 'custom.npz').write_bytes(b'X')
    with pytest.raises(ValueError, match='fingerprint'):
        main.main()
    assert len(calls) == 2 and read_json(work / 'settings.json') == settings


def test_resume_validates_training_overrides_and_history(tmp_path, monkeypatch):
    _, cfg, _ = parse(monkeypatch, '--epochs', '3')
    latest = tmp_path / 'latest.pth'
    saved = dict(cfg, data_root=str(tmp_path), data_fingerprint='abc')
    torch.save(checkpoint(saved), latest)
    args, cfg, state = parse(monkeypatch, '--resume', latest, '--epochs', '6')
    validate_resume_checkpoint(args, cfg, state)
    assert cfg.epochs == 6 and state['config']['epochs'] == 3
    for options in (
        ['--seed', '99'],
        ['--batch-size', '1'],
        ['--workers', '0'],
        ['--depth-weight', '0'],
        ['--lidar-dim', '4'],
        ['--no-bev-aug'],
        ['--aug-profile', 'legacy'],
        ['--amp'],
        ['--lr', '.1'],
        ['--accum-steps', '3'],
        ['--best-metric', 'loss'],
    ):
        with pytest.raises(ValueError, match='checkpoint'):
            parse(monkeypatch, '--resume', latest, *options)
    with pytest.raises(SystemExit):
        parse(monkeypatch, '--resume', latest, '--from-scratch')
    with pytest.raises(ValueError, match='history'):
        validate_resume_checkpoint(args, cfg, dict(state, epoch=2))
    for key in ('updates', 'selection', 'rng_state', 'optimizer'):
        with pytest.raises(ValueError):
            validate_resume_checkpoint(args, cfg, {k: v for k, v in state.items() if k != key})
    with pytest.raises(ValueError, match='update count'):
        validate_resume_checkpoint(args, cfg, dict(state, updates=-1))
    changed = dict(
        state,
        history=[
            dict(epoch=1, optimization=dict(updates=1), val=dict(loss=1.0), metrics=dict(mAP=0.8))
        ],
    )
    with pytest.raises(ValueError, match='validation history'):
        validate_resume_checkpoint(args, cfg, changed)
    args.stop_after = 1
    with pytest.raises(ValueError, match='exceed'):
        validate_resume_checkpoint(args, cfg, state)


def test_legacy_checkpoint_uses_sidecar_and_requires_known_data(tmp_path, monkeypatch):
    _, cfg, _ = parse(monkeypatch)
    saved = dict(cfg)
    for key in ('seed', 'best_metric', 'accum_steps'):
        saved.pop(key)
    latest = tmp_path / 'latest.pth'
    torch.save(checkpoint(saved), latest)
    with pytest.warns(RuntimeWarning, match='no data fingerprint'):
        args, cfg, state = parse(monkeypatch, '--resume', latest)
    with pytest.raises(ValueError, match='--data'):
        validate_resume_checkpoint(args, cfg, state)
    write_json(tmp_path / 'settings.json', dict(seed=12, data=str(tmp_path / 'data')))
    with pytest.warns(RuntimeWarning, match='no data fingerprint'):
        args, cfg, state = parse(monkeypatch, '--resume', latest)
    validate_resume_checkpoint(args, cfg, state)
    assert args.data == tmp_path / 'data' and args.seed == 12 and cfg.best_metric == 'loss'
    with pytest.warns(RuntimeWarning), pytest.raises(ValueError, match='accum-steps'):
        parse(monkeypatch, '--resume', latest, '--accum-steps', '2')


def test_overfit_prefix_limits_supervision_and_fingerprint(tmp_path):
    scene(tmp_path)
    car = dict(category='car', translation=[1, 0, 0], size=[4, 2, 1.5])
    write_json(tmp_path / '1.json', [car])
    write_json(tmp_path / '2.json', [dict(car, yaw=0, velocity=[2.0, 1.0])])
    options = dict(
        root=tmp_path,
        classes=['car'],
        split='train',
        input_size=[32, 32],
        training=True,
        pc_range=[-8, -8, -4, 8, 8, 4],
    )
    train = LidarFrameDataset(**options, train_limit=1)
    assert len(train) == train.stats['boxes'] == train.stats['missing_yaw'] == 1
    assert train.stats['missing_velocity'] == 1
    val = LidarFrameDataset(**dict(options, split='val', training=False))
    assert len(val) == 1 and val.records[0][0]['timestamp'] == 3
    digest = data_fingerprint(train, val)
    (tmp_path / '2.png').write_bytes(b'not used')
    assert digest == data_fingerprint(train, val)
    with pytest.raises(ValueError, match='overfit-frames'):
        LidarFrameDataset(**options, train_limit=3)


def test_overfit_scoring_uses_only_the_fixed_training_subset(tmp_path):
    from custom_bev.detection_metrics import score_dataset
    from custom_bev.strategy import selection

    scene(tmp_path)
    car = dict(category='car', translation=[1, 0, 0], size=[4, 2, 1.5], yaw=0.0)
    write_json(tmp_path / '1.json', [car])
    write_json(tmp_path / '2.json', [car])
    train = LidarFrameDataset(
        root=tmp_path,
        classes=['car'],
        split='train',
        input_size=[32, 32],
        pc_range=[-8, -8, -4, 8, 8, 4],
        training=True,
        train_limit=1,
    )
    pred = [dict(timestamp=1, objects=[dict(car, score=0.9)])]
    scores = score_dataset(train, pred, None)
    assert scores['mAP'] == pytest.approx(1.0)
    best = {}
    row = dict(epoch=1, val=dict(loss=2.0), metrics=dict(mAP=0.2), overfit=scores)
    selection(dict(task='det', best_metric='mAP'), row, best)
    assert best['mAP']['value'] == 0.2
    assert selection(dict(task='det', best_metric='mAP'), dict(epoch=2, overfit=scores), best) == []
