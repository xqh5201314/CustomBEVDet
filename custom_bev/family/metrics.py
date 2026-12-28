"""Bridge a standalone ModelOpt environment to the existing nuScenes scorer."""
import json
import os
from pathlib import Path
import subprocess
import sys


def score_records(*args):
    try:
        from ..detection_metrics import score_records as score
    except ModuleNotFoundError as exc:
        if exc.name != 'nuscenes':
            raise
        executable = os.getenv('BEV_PYTHON', str(Path.home() / 'anaconda3/envs/vad/bin/python'))
        if not Path(executable).exists():
            raise RuntimeError('Set BEV_PYTHON to a Python with nuscenes-devkit installed') from exc
        process = subprocess.run([executable, '-m', 'custom_bev.family.metrics'],
                                 text=True, input=json.dumps(args), stdout=subprocess.PIPE, check=True)
        return json.loads(process.stdout)
    return score(*args)


if __name__ == '__main__':
    from ..detection_metrics import score_records as evaluate
    json.dump(evaluate(*json.load(sys.stdin)), sys.stdout, allow_nan=False)
