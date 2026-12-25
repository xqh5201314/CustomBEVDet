"""Assemble the inference ABI, plugin and engine without exporting datasets or checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile

from .common import MODES, digest, load
from .evidence import verify_score
from .release_policy import check_release


def _write_archive(archive, files, contract):
    payload = (json.dumps(contract, indent=2, allow_nan=False) + '\n').encode()
    with TemporaryDirectory(dir=str(archive.parent)) as work:
        temp = Path(work) / archive.name
        with zipfile.ZipFile(temp, 'w') as z:
            for key, source in files.items():
                z.write(str(source), key)
            z.writestr('deployment.json', payload)
        # Files can change between evidence verification and zipfile opening them.
        with zipfile.ZipFile(temp) as z:
            if z.namelist() != [*files, 'deployment.json'] or z.read('deployment.json') != payload:
                raise ValueError('Unexpected deployment archive contents')
            for key, expected in contract['sha256'].items():
                h = hashlib.sha256()
                with z.open(key) as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                        h.update(chunk)
                if h.hexdigest() != expected:
                    raise ValueError('Artifact changed during packaging: ' + key)
        temp.replace(archive)


def package(root, mode, diagnostic=False):
    status = load(root / 'status.json')['status']
    report = load(root / 'comparison.json')
    task = report['task']
    score = verify_score(root, mode, report)
    if (
        status != report['status']
        or score['status'] not in ('passed', 'review')
        or score.get('integrity_ok') is not True
        or score['errors']
    ):
        raise ValueError('Run verification before packaging')
    path = root / mode / task
    evidence = score['evidence']
    manifest = (path / 'manifest.json').read_bytes()
    if hashlib.sha256(manifest).hexdigest() != evidence['manifest_sha256']:
        raise ValueError('Manifest changed during packaging')
    info = json.loads(manifest)
    meta = load(path / 'model.json')
    release = score.get('release', dict(status='not_evaluated'))
    if 'release' in score:
        actual = check_release(
            score, meta, report['evaluation'], report['limits'], report['performance'][mode]
        )
        if release != actual or status != actual['status']:
            raise ValueError('Release decision changed. Run verify-release again.')
    elif status not in ('passed', 'review'):
        raise ValueError('Run verification before packaging')
    if not diagnostic and (release['status'] != 'passed' or score['status'] != 'passed'):
        raise ValueError(
            'A passed verify-release is required. Use --diagnostic for inspection only.'
        )
    files = {k: path / k for k in ('model.engine', 'model.json', 'frustum.f32')}
    files['libcustom_pool.so'] = root / 'libcustom_pool.so'
    checksums = {k: info['sha256'][str(p.relative_to(root))] for k, p in files.items()}
    files['LICENSE-BEVPoolV2'] = Path(__file__).resolve().parents[1] / 'plugin/LICENSE'
    checksums['LICENSE-BEVPoolV2'] = digest(files['LICENSE-BEVPoolV2'])
    contract = dict(
        task=task,
        precision=mode,
        epoch=info['epoch'],
        diagnostic=diagnostic,
        acceptance='review' if diagnostic else 'passed',
        alignment=score['status'],
        release=release,
        evaluation=report['evaluation'],
        limits=report['limits'],
        evidence_sha256=evidence['sha256'],
        manifest_sha256=evidence['manifest_sha256'],
        onnx_sha256=evidence['onnx_sha256'],
        frames_sha256=evidence['sources']['frames_sha256'],
        dataset_sha256=evidence['sources']['files_sha256'],
        gpu=report['performance']['pth']['device'],
        tensorrt=info.get('tensorrt'),
        checkpoint_sha256=report['inputs']['checkpoint_sha256'],
        plugin=dict(name='bev_pool_v2', version='1', namespace=''),
        input_shape=[len(meta['cameras']), 3, *meta['input_size']],
        inputs=info['inputs'],
        outputs=info['outputs'],
        preprocess=info['preprocess'],
        output_layout=meta.get('layout', 'NCHW'),
        weights=info['weights'],
        sha256=checksums,
    )
    dest = root / 'deploy'
    dest.mkdir(exist_ok=True)
    suffix = '-diagnostic' if diagnostic else ''
    archive = dest / f'{task}-{mode}{suffix}.zip'
    _write_archive(archive, files, contract)
    print(archive, 'acceptance:', contract['acceptance'])
    return archive


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--mode', choices=MODES, required=True)
    parser.add_argument(
        '--diagnostic', action='store_true', help='Export a non-release diagnostic ZIP'
    )
    args = parser.parse_args()
    try:
        package(args.out, args.mode, args.diagnostic)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
