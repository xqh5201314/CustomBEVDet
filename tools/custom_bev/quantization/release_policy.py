"""Independent, fail-closed quality checks for a measured deployment candidate."""

import math

from .common import stats
from .frame_perf import summarize

EPS = 1e-12


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_policy(meta, limits):
    required = {
        'min_gt',
        'max_drop',
        'min_retention',
        'min_agreement',
        'min_frames',
        'min_scenes',
        'max_p95_ms',
    }
    task = meta['task']
    if task == 'det':
        required.add('max_decoded')
        fields = {'score', 'center_m', 'size_m'}
        if meta['supervised']['yaw']:
            fields.add('yaw_rad')
        if meta['supervised']['velocity']:
            fields.add('speed_mps')
        decoded = limits.get('max_decoded')
        if (
            not isinstance(decoded, dict)
            or set(decoded) != fields
            or not all(number(v) and v >= 0 for v in decoded.values())
        ):
            raise ValueError('Expected max_decoded for ' + ', '.join(sorted(fields)))
        choices = [{'mAP', 'NDS'}, {'mAP', 'NDS_custom'}]
    elif task == 'occ':
        keys = {
            'binary': {'occupied_iou'},
            'three': {'occupied_iou', 'miou', 'obstacle_iou'},
            'semantic': {'occupied_iou', 'miou'},
        }
        mode = meta.get('occ_mode', 'binary')
        if mode not in keys:
            raise ValueError('Unsupported OCC mode')
        choices = [keys[mode]]
    else:
        raise ValueError('Unsupported task')
    diff = (required ^ set(limits)) - {'max_device_delta_mib', 'max_e2e_p95_ms', 'max_e2e_p99_ms'}
    if diff:
        raise ValueError('Missing or unknown policy fields: ' + ', '.join(sorted(diff)))
    floors = limits['min_gt']
    if (
        not isinstance(floors, dict)
        or set(floors) not in choices
        or not all(number(v) and 0 < v <= 1 for v in floors.values())
    ):
        raise ValueError('Set positive min_gt floors for this task: ' + str(choices))
    for name in ('min_retention', 'min_agreement', 'max_drop'):
        value = limits[name]
        if not number(value) or not 0 <= value <= 1 or (value == 0 and name != 'max_drop'):
            raise ValueError('Invalid ' + name)
    for name in ('min_frames', 'min_scenes'):
        if type(limits[name]) != int or limits[name] < 1:
            raise ValueError('Invalid ' + name)
    for name in ('max_p95_ms', 'max_device_delta_mib', 'max_e2e_p95_ms', 'max_e2e_p99_ms'):
        if name in limits and not (number(limits[name]) and limits[name] > 0):
            raise ValueError('Invalid ' + name)


def check_release(score, meta, evaluation, limits, latency):
    """Recompute all gates both after inference and immediately before packaging."""
    validate_policy(meta, limits)
    errors = []
    if (
        score.get('status') != 'passed'
        or score.get('integrity_ok') is not True
        or score.get('errors')
    ):
        errors.append('Alignment did not pass')
    if evaluation.get('split') != 'test' or evaluation.get('labels') is not True:
        errors.append('Independent labeled test split required')
    frames = score['frames']
    if frames < limits['min_frames'] or len(score['timestamps']) != frames:
        errors.append('Insufficient test frames')
    if evaluation.get('scenes', 0) < limits['min_scenes']:
        errors.append('Insufficient test scenes')
    if meta['task'] == 'det':
        decode = score.get('engine_decode', {})
        if decode.get('passed') is not True or decode.get('frames') != frames:
            errors.append('Missing C++ decode parity')
    metrics = score.get('metrics', {})
    for name, floor in limits['min_gt'].items():
        base = metrics.get('pth', {}).get(name)
        for backend in ('pth', 'onnx', 'engine'):
            v = metrics.get(backend, {}).get(name)
            if not number(v) or v <= 0 or not floor - EPS <= v <= 1 + EPS:
                errors.append(f'{backend} {name} invalid or below {floor}')
            elif number(base) and (
                v + EPS < base - limits['max_drop'] or v + EPS < base * limits['min_retention']
            ):
                errors.append(f'{backend} {name} regression vs PTH')
    for name in ('pth_vs_onnx', 'pth_vs_engine', 'onnx_vs_engine'):
        pair = score['pairs'].get(name, {})
        agreement = pair.get('agreement' if meta['task'] == 'det' else 'observed_agreement')
        if not number(agreement) or not limits['min_agreement'] <= agreement <= 1:
            errors.append(name + ' agreement missing or below limit')
        for key, limit in limits.get('max_decoded', {}).items():
            v = pair.get('decoded_max', {}).get(key)
            if not number(v) or not 0 <= v <= limit + EPS:
                errors.append(f'{name} {key} missing or exceeds {limit}')
    samples = latency.get('times_ms', [])
    if len(samples) != frames * evaluation['repeats'] or not all(
        number(v) and v > 0 for v in samples
    ):
        errors.append('Incomplete or invalid timings')
    elif any(latency.get(k) != v for k, v in stats(samples).items()):
        errors.append('Timing summary mismatch')
    elif latency['p95_ms'] > limits['max_p95_ms']:
        errors.append('P95 latency above limit')
    if 'max_device_delta_mib' in limits:
        mem = latency.get('device_delta_mib')
        if not number(mem) or not 0 < mem <= limits['max_device_delta_mib']:
            errors.append('Device memory delta missing or exceeds limit')
    if evaluation.get('profile') or 'max_e2e_p95_ms' in limits or 'max_e2e_p99_ms' in limits:
        try:
            profile = latency['profile']
            measured = summarize(profile['rows'], profile['memory'], score['timestamps'],
                                 evaluation['repeats'], samples, latency['device_delta_mib'])
            if measured != profile['summary']:
                errors.append('Frame profile summary mismatch')
            for field in ('p95_ms', 'p99_ms'):
                limit = 'max_e2e_' + field
                if limit in limits and measured['stages']['e2e_ms'][field] > limits[limit]:
                    errors.append('End-to-end latency exceeds ' + limit)
        except (TypeError, KeyError, ValueError) as exc:
            errors.append('Missing or invalid full-frame profile: ' + str(exc))
    return dict(status='failed' if errors else 'passed', errors=errors)
