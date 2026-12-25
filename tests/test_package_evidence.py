"""CPU regression checks for packaging scores against the exact measured plan."""

import hashlib
import json
import shutil
from types import SimpleNamespace
import zipfile

import pytest

from tools.custom_bev.quantization import package
from tools.custom_bev.quantization.common import digest, load, save, stats

MODE = 'int8_entropy'


def experiment(root, mode=MODE, task='det', occ='semantic', status='passed', release=None):
    from tools.custom_bev.quantization.evidence import bind_score, source_inputs

    data, study = root / 'data', root / 'study'
    model = root / mode / task
    onnx = model if mode == 'int8_qdq' else root / 'fp32' / task
    for path in (data / 'occ18', study / task, model, onnx, root / 'calib'):
        path.mkdir(parents=True, exist_ok=True)
    checkpoint = study / task / 'best.pth'
    checkpoint.write_bytes(b'private checkpoint')
    frames = [
        dict(scene='train', timestamp=1, cams={'cam': 'a.jpg'}),
        dict(
            scene='test',
            timestamp=2,
            split='test',
            cams={'cam': 'b.jpg'},
            calib='b.json',
            anns='boxes.json',
            sample_token='frame',
            lidar='cloud.bin',
            point_labels='points.bin',
        ),
    ]
    save(data / 'frames.json', frames)
    for name in (
        'a.jpg',
        'b.jpg',
        'calib.json',
        'b.json',
        'boxes.json',
        'occ18/frame.npz',
        'cloud.bin',
        'points.bin',
    ):
        (data / name).write_bytes(name.encode())
    meta = dict(task=task, cameras=['front'], input_size=[32, 64], epoch=1)
    if task == 'occ':
        meta.update(occ_mode=occ, layout='BCZYX')
    save(model / 'model.json', meta)
    files = [model / name for name in ('model.engine', 'frustum.f32', 'layers.json')]
    files.extend([root / 'libcustom_pool.so', onnx / 'model.onnx'])
    if mode.startswith('int8'):
        files.extend([root / 'policy.json', root / 'calib/manifest.json'])
    if mode == 'int8_qdq':
        files.append(model / 'calibration.json')
    for path in files:
        contents = root.name if path.name == 'model.engine' else path.name
        path.write_bytes(hashlib.sha256(contents.encode()).digest())
    files.append(model / 'model.json')
    manifest = dict(
        mode=mode,
        task=task,
        epoch=1,
        inputs={},
        outputs={},
        weights={},
        preprocess='RGB',
        onnx=str((onnx / 'model.onnx').relative_to(root)),
        sha256={str(p.relative_to(root)): digest(p) for p in files},
    )
    save(model / 'manifest.json', manifest)
    args = SimpleNamespace(
        out=root, study=study, data=data, task=task, weights='best.pth', mode=mode
    )
    cfg = dict(
        task=task,
        weights='best.pth',
        modes=[mode],
        calib_frames=1,
        checkpoint_sha256=digest(checkpoint),
        frames_sha256=digest(data / 'frames.json'),
    )
    evaluation = dict(split='test', labels=True, warmup=0, repeats=1, lidar_dim=5, scenes=1)
    limits = dict(max_drop=0.01)
    performance = {'pth': {'device': 'cpu'}, mode: dict(stats([1.0]), times_ms=[1.0])}
    sources = source_inputs(args, cfg, evaluation)
    score = dict(
        status=status,
        epoch=1,
        frames=1,
        timestamps=[2],
        weights={},
        onnx=manifest['onnx'],
        engine_bytes=(model / 'model.engine').stat().st_size,
        errors=[],
        integrity_ok=True,
    )
    if release:
        limits = dict(
            min_gt=dict(miou=0.5, occupied_iou=0.5),
            max_drop=0.01,
            min_retention=0.95,
            min_agreement=0.95,
            min_frames=1,
            min_scenes=1,
            max_p95_ms=2.0 if release['status'] == 'passed' else 0.5,
        )
        score['metrics'] = {
            key: dict(miou=0.8, occupied_iou=0.7) for key in ('pth', 'onnx', 'engine')
        }
        score['pairs'] = {
            key: dict(observed_agreement=0.99)
            for key in ('pth_vs_onnx', 'pth_vs_engine', 'onnx_vs_engine')
        }
        score['release'] = release
    bind_score(root, mode, score, cfg, evaluation, limits, sources, performance)
    overall = release['status'] if release else status
    save(model / 'alignment.json', score)
    save(root / 'status.json', dict(status=overall))
    save(
        root / 'comparison.json',
        dict(
            status=overall,
            task=task,
            inputs=cfg,
            evaluation=evaluation,
            limits=limits,
            performance=performance,
            results={mode: score},
        ),
    )
    return args, cfg, evaluation


def test_reject_swapped_comparison_and_alignment_even_with_valid_manifests(tmp_path):
    ordinary = tmp_path / 'quant'
    trial = tmp_path / 'mixed_search/trials/int8_entropy_003'
    for root in (ordinary, trial):
        experiment(root)
        package.package(root, MODE, diagnostic=True)
    for filename in ('comparison.json', 'status.json', MODE + '/det/alignment.json'):
        shutil.copyfile(trial / filename, ordinary / filename)
    with pytest.raises(ValueError, match='evidence'):
        package.package(ordinary, MODE, diagnostic=True)


@pytest.mark.parametrize('status', ['review', 'passed'])
def test_software_results_are_diagnostic_only(tmp_path, status):
    experiment(tmp_path, status=status)
    with pytest.raises(ValueError, match='verify-release'):
        package.package(tmp_path, MODE)
    with zipfile.ZipFile(package.package(tmp_path, MODE, diagnostic=True)) as archive:
        info = json.loads(archive.read('deployment.json'))
        assert archive.filename.endswith('-diagnostic.zip')
        assert info['diagnostic'] and info['acceptance'] != 'passed'


def test_release_recomputed_and_private_inputs_kept_outside_zip(tmp_path, monkeypatch):
    release = dict(status='passed', errors=[])
    experiment(tmp_path, 'int8_qdq', 'occ', release=release)
    with zipfile.ZipFile(package.package(tmp_path, 'int8_qdq')) as archive:
        assert set(archive.namelist()) == {
            'model.engine',
            'model.json',
            'libcustom_pool.so',
            'frustum.f32',
            'deployment.json',
            'LICENSE-BEVPoolV2',
        }
        deployment = archive.read('deployment.json')
        assert str(tmp_path).encode() not in deployment
        info = json.loads(deployment)
        assert info['input_shape'] == [1, 3, 32, 64]
        assert info['acceptance'] == 'passed' and not info['diagnostic']
        assert all(
            hashlib.sha256(archive.read(k)).hexdigest() == v for k, v in info['sha256'].items()
        )
    monkeypatch.setattr(package, 'check_release', lambda *args: dict(status='failed'))
    with pytest.raises(ValueError):
        package.package(tmp_path, 'int8_qdq')


def test_failed_release_remains_visible_in_diagnostic_bundle(tmp_path):
    release = dict(status='failed', errors=['P95 latency above limit'])
    experiment(tmp_path, 'fp16', 'occ', release=release)
    with pytest.raises(ValueError):
        package.package(tmp_path, 'fp16')
    with zipfile.ZipFile(package.package(tmp_path, 'fp16', diagnostic=True)) as archive:
        info = json.loads(archive.read('deployment.json'))
        assert info['acceptance'] != 'passed' and info['release'] == release


def test_changed_engine_during_zip_does_not_replace_existing_bundle(tmp_path, monkeypatch):
    experiment(tmp_path)
    bundle = package.package(tmp_path, MODE, diagnostic=True)
    original = digest(bundle)
    write = zipfile.ZipFile.write

    def replace_engine(archive, path, name):
        if name == 'model.engine':
            (tmp_path / MODE / 'det/model.engine').write_bytes(b'different engine')
        write(archive, path, name)

    monkeypatch.setattr(zipfile.ZipFile, 'write', replace_engine)
    with pytest.raises(ValueError, match='model.engine'):
        package.package(tmp_path, MODE, diagnostic=True)
    assert digest(bundle) == original
    assert list(bundle.parent.iterdir()) == [bundle]


@pytest.mark.parametrize(
    'name',
    [
        MODE + '/det/model.engine',
        MODE + '/det/model.json',
        MODE + '/det/frustum.f32',
        'libcustom_pool.so',
        'fp32/det/model.onnx',
        'policy.json',
        'calib/manifest.json',
        'study/det/best.pth',
        'data/frames.json',
        'data/b.jpg',
        'data/b.json',
        'data/boxes.json',
        'data/a.jpg',
        'data/calib.json',
    ],
)
def test_reject_changed_assets_and_verified_inputs(tmp_path, name):
    experiment(tmp_path)
    path = tmp_path / name
    path.write_bytes(path.read_bytes() + b' ')
    with pytest.raises(ValueError, match='changed|evidence'):
        package.package(tmp_path, MODE, diagnostic=True)


@pytest.mark.parametrize('mode', ['fp32', 'fp16', 'int8_entropy', 'int8_minmax', 'int8_qdq'])
def test_require_the_real_onnx_even_if_the_manifest_omits_it(tmp_path, mode):
    from tools.custom_bev.quantization.evidence import bind_score

    _, cfg, evaluation = experiment(tmp_path, mode)
    model = tmp_path / mode / 'det'
    info = load(model / 'manifest.json')
    report = load(tmp_path / 'comparison.json')
    score = report['results'][mode]
    evidence = score.pop('evidence')
    del info['sha256'][info['onnx']]
    save(model / 'manifest.json', info)
    with pytest.raises(ValueError, match='evidence'):
        bind_score(
            tmp_path,
            mode,
            score,
            cfg,
            evaluation,
            report['limits'],
            evidence['sources'],
            report['performance'],
        )


@pytest.mark.parametrize(
    'kind, name',
    [('semantic', 'occ18/frame.npz'), ('binary', 'cloud.bin'), ('three', 'points.bin')],
)
def test_occ_checks_the_label_source_used_by_the_dataset(tmp_path, kind, name):
    experiment(tmp_path, MODE, 'occ', kind)
    (tmp_path / 'data' / name).write_bytes(b'new labels')
    with pytest.raises(ValueError, match='evidence'):
        package.package(tmp_path, MODE, diagnostic=True)


@pytest.mark.parametrize('part', ['inputs', 'evaluation', 'limits', 'performance', 'results'])
def test_reject_changed_settings_or_matching_edited_scores(tmp_path, part):
    experiment(tmp_path)
    path = tmp_path / 'comparison.json'
    report = load(path)
    if part == 'results':
        score = report[part][MODE]
        score['agreement'] = 1.0
        save(tmp_path / MODE / 'det/alignment.json', score)
    elif part == 'performance':
        report[part][MODE]['p50_ms'] = 0.1
    else:
        report[part]['changed'] = True
    save(path, report)
    with pytest.raises(ValueError, match='evidence'):
        package.package(tmp_path, MODE, diagnostic=True)


@pytest.mark.parametrize('overlap', ['scene', 'timestamp', 'cams', 'image_copy', 'unnamed'])
def test_test_split_requires_named_isolated_scenes(tmp_path, overlap):
    from tools.custom_bev.quantization.evidence import source_inputs

    args, cfg, evaluation = experiment(tmp_path)
    path = args.data / 'frames.json'
    train, test = load(path)
    if overlap == 'image_copy':
        shutil.copyfile(args.data / 'a.jpg', args.data / 'b.jpg')
    elif overlap == 'unnamed':
        del test['scene']
    else:
        test[overlap] = train[overlap]
    save(path, [train, test])
    cfg['frames_sha256'] = digest(path)
    with pytest.raises(ValueError, match='scene|overlap'):
        source_inputs(args, cfg, evaluation)
