"""Time actual samples frame-by-frame, never add stage percentiles."""

import csv
from copy import deepcopy

import pytest

from tools.custom_bev.quantization.common import save
from tools.custom_bev.quantization.frame_perf import KEYS, STAGES, measure, summarize, write_report
from tools.custom_bev.quantization.release_policy import check_release


def capture(path):
    rows = []
    times = []
    for i in range(6):
        row = dict.fromkeys(STAGES, 1.0)
        row['geometry_ms'] = 20.0 if i == 0 else 2.0
        row['execute_ms'] = 20.0 if i == 1 else 2.0
        times.append(row['execute_ms'] + 2)
        row.update(
            e2e_ms=sum(row.values()),
            inference_ms=times[-1],
            repeat=i // 2,
            frame=i % 2,
            timestamp=i % 2 + 1,
            device_free_bytes=800,
            io_buffer_bytes=10,
        )
        rows.append(row)
    with (path / 'profile.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=KEYS)
        writer.writeheader()
        writer.writerows(rows)
    save(
        path / 'profile_memory.json',
        dict(total_bytes=2000, initial_free_bytes=1000, loaded_free_bytes=900, context_bytes=50),
    )
    (path / 'device_delta_bytes.txt').write_text('200')
    (path / 'timing_ms.txt').write_text(' '.join(map(str, times)))
    return measure(path, [1, 2], 3)


def test_e2e_measured_not_added(tmp_path):
    latency = capture(tmp_path)
    stages = latency['profile']['summary']['stages']
    assert stages['e2e_ms']['p50_ms'] == 10.0
    assert stages['e2e_ms']['p99_ms'] == 28.0
    assert sum(stages[k]['p99_ms'] for k in STAGES) == 46.0
    assert stages['inference_ms']['p95_ms'] == latency['p95_ms']
    write_report(tmp_path, 'fp16', latency, dict(split='val', repeats=3, warmup=1), 'GPU', 'sha')
    assert '28.000' in (tmp_path / 'performance.md').read_text()


@pytest.mark.parametrize(
    'name,value',
    [
        ('timestamp', 99),
        ('frame', 1),
        ('repeat', 1),
        ('inference_ms', 0.01),
        ('e2e_ms', 0.01),
        ('d2h_ms', float('nan')),
        ('geometry_ms', -1),
        ('device_free_bytes', 3000),
        ('io_buffer_bytes', 0),
    ],
)
def test_corrupt_samples_rejected(tmp_path, name, value):
    latency = capture(tmp_path)
    prof = latency['profile']
    prof['rows'][0][name] = value
    with pytest.raises(ValueError):
        summarize(
            prof['rows'],
            prof['memory'],
            [1, 2],
            3,
            latency['times_ms'],
            latency['device_delta_mib'],
        )


def test_optional_e2e_release_gate_is_fail_closed(tmp_path):
    score = dict(
        status='passed',
        errors=[],
        integrity_ok=True,
        frames=2,
        timestamps=[1, 2],
        pairs={
            k: dict(observed_agreement=0.99)
            for k in ('pth_vs_onnx', 'pth_vs_engine', 'onnx_vs_engine')
        },
        metrics={k: dict(occupied_iou=0.8) for k in ('pth', 'onnx', 'engine')},
    )
    limits = dict(
        min_gt={'occupied_iou': 0.7},
        max_drop=0.01,
        min_retention=0.95,
        min_agreement=0.95,
        min_frames=2,
        min_scenes=1,
        max_p95_ms=25.0,
        max_e2e_p95_ms=28.0,
    )
    evaluation = dict(
        profile='file_to_prediction_v1', split='test', labels=True, scenes=1, repeats=3
    )

    def check(latency):
        return check_release(score, {'task': 'occ'}, evaluation, limits, latency)['status']

    latency = capture(tmp_path)
    assert check(latency) == 'passed'
    changed = deepcopy(latency)
    changed['profile']['summary']['stages']['e2e_ms']['p95_ms'] = 1.0
    assert check(changed) == 'failed'
    limits['max_e2e_p99_ms'] = 27.0
    assert check(latency) == 'failed'
    del latency['profile']
    assert check(latency) == 'failed'
