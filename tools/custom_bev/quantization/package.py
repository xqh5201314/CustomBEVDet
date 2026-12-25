"""Assemble the inference ABI, plugin and engine without exporting datasets or checkpoints."""

import argparse
import json
from pathlib import Path
import zipfile

from .cli import verify_files
from .common import MODES, digest, load


def package(root, mode):
    status = load(root / 'status.json')['status']
    report = load(root / 'comparison.json')
    task = report['task']
    if status not in ('passed', 'review') or status != report['status']:
        raise ValueError('Run verification before packaging')
    if mode not in report['results']:
        raise ValueError('Mode missing from this run')
    path = root / mode / task
    info = load(path / 'manifest.json')
    if info['mode'] != mode or info['task'] != task:
        raise ValueError('Mismatched inference manifest')
    verify_files(root, info['sha256'])
    score = report['results'][mode]
    if score['status'] not in ('passed', 'review') or score != load(path / 'alignment.json'):
        raise ValueError('Verify the selected engine before packaging')
    meta = load(path / 'model.json')
    files = {k: path / k for k in ('model.engine', 'model.json', 'frustum.f32')}
    files['libcustom_pool.so'] = root / 'libcustom_pool.so'
    files['LICENSE-BEVPoolV2'] = Path(__file__).resolve().parents[1] / 'plugin/LICENSE'
    contract = dict(
        task=task,
        precision=mode,
        epoch=info['epoch'],
        acceptance=score['status'],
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
        sha256={k: digest(p) for k, p in files.items()},
    )
    dest = root / 'deploy'
    dest.mkdir(exist_ok=True)
    archive = dest / f'{task}-{mode}.zip'
    temp = archive.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temp, 'w') as z:
        for key, source in files.items():
            z.write(str(source), key)
        z.writestr('deployment.json', json.dumps(contract, indent=2) + '\n')
    temp.replace(archive)
    print(archive, 'acceptance:', score['status'])
    return archive


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--mode', choices=MODES, required=True)
    args = parser.parse_args()
    package(args.out, args.mode)
