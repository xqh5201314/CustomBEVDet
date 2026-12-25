"""Rank existing INT8 convolutions and accept only measured release engines."""

from bisect import bisect_left, bisect_right
import math

from .common import stats


def ranks(values):
    # Average percentile of tied values, high error first.
    if not values or any(not math.isfinite(x) or x < 0 for x in values.values()):
        raise ValueError('Missing or invalid ranking signal')
    levels = sorted(values.values())
    return {
        name: (bisect_left(levels, x) + bisect_right(levels, x) - 1) / (2 * max(1, len(levels) - 1))
        for name, x in values.items()
    }


def ranking(policy, sensitivity, audit, mode, weights, layer_weight=0.5):
    """Layer observations guide the order only. A real build decides accuracy."""
    act = policy['quantize']
    if (
        not act
        or len(set(act)) != len(act)
        or set(act).intersection(policy['protect'])
        or not 0 <= layer_weight <= 1
    ):
        raise ValueError('Invalid source policy or layer weight')
    probes = {row['name']: row['relative_l2'] for row in sensitivity['layers']}
    if not set(act) <= weights.keys():
        raise ValueError('Missing source engine convolution mapping')
    candidates = [name for name in act if weights[name]['weight'] == 'Int8']
    rows = [
        r
        for r in audit['layers']
        if r['kind'] == 'layer' and r['op'] == 'Conv' and r['pair'] == 'pth vs ' + mode
    ]
    features = {r['name']: r for r in rows}
    if (
        len(probes) != len(sensitivity['layers'])
        or len(features) != len(rows)
        or not set(act) <= probes.keys() & features.keys()
        or not candidates
        or not audit['layer_frames']
    ):
        raise ValueError('Incomplete/duplicate probe or layer mapping for ' + mode)
    probe_ranks = ranks({n: probes[n] for n in candidates})
    layer_ranks = ranks({n: features[n]['relative_l2'] for n in candidates})
    drift = next(r['diagnostic_rel_l2'] for r in audit['production'] if r['model'] == mode)
    if not math.isfinite(drift) or drift < 0:
        raise ValueError('Invalid diagnostic endpoint drift')
    result = []
    for name in candidates:
        row = features[name]
        if row['frames'] != len(audit['layer_frames']) or row['release_weight'] != 'Int8':
            raise ValueError('Stale audit for ' + name)
        # Additional diagnostic outputs can disable INT8 kernels. Discount this
        # signal when the observed path or the endpoint is unlike production.
        w = layer_weight / (1 + drift)
        if row['diagnostic_weight'] != 'Int8':
            w *= 0.5
        score = (1 - w) * probe_ranks[name] + w * layer_ranks[name]
        result.append(
            dict(
                name=name,
                score=score,
                probe_l2=probes[name],
                layer_l2=row['relative_l2'],
                effective_layer_weight=w,
                diagnostic_weight=row['diagnostic_weight'],
                diagnostic_rel_l2=drift,
            )
        )
    return sorted(result, key=lambda r: (-r['score'], -r['probe_l2'], r['name']))


def policies(policy, ordered, steps):
    """Keep every existing exclusion. Always rebuild the original control."""
    names = [r['name'] for r in ordered]
    if not names or len(set(names)) != len(names) or not set(names) <= set(policy['quantize']):
        raise ValueError('Bad fallback names')
    if any(k < 0 for k in steps):
        raise ValueError('Negative fallback count')
    for k in sorted({0} | {min(k, len(names) - 1) for k in steps}):
        protected = dict(policy['protect'])
        protected.update({name: 'mixed_search' for name in names[:k]})
        selected = [name for name in policy['quantize'] if name not in protected]
        yield dict(policy, protect=protected, quantize=selected, fallback=names[:k])


def check_precision(policy, actual):
    """PREFER_PRECISION_CONSTRAINTS is a preference. Inspect the compiled plan."""
    errors = []
    expected = set(policy['quantize']) | set(policy['protect'])
    if expected != set(actual):
        errors.append('Unmapped Conv names: ' + str(sorted(expected ^ set(actual))))
    int8 = {k for k, v in actual.items() if v['weight'] == 'Int8'}
    if not int8:
        errors.append('No actual INT8 convolutions')
    unexpected = int8 - set(policy['quantize'])
    if unexpected:
        errors.append('Protected Conv still INT8: ' + ', '.join(sorted(unexpected)))
    missed = [n for n in policy['fallback'] if actual.get(n, {}).get('weight') != 'Half']
    if missed:
        errors.append('Requested FP16 fallback not applied: ' + ', '.join(missed))
    return errors


def check_gt(result, task, min_retention):
    keys = ('mAP', 'NDS', 'NDS_custom') if task == 'det' else ('miou', 'occupied_iou')
    base = result['metrics']['pth']
    candidate = result['metrics']['engine']
    errors = []
    valid = 0
    for key in keys:
        a, b = base.get(key), candidate.get(key)
        if a is None and b is None:
            continue
        if a is None or b is None or not all(math.isfinite(v) and -1e-12 <= v <= 1 + 1e-12 for v in (a, b)):
            errors.append('Undefined GT comparison: ' + key)
            continue
        valid += 1
        if b + 1e-12 < a * min_retention:
            errors.append(key + ' below relative retention limit')
    if not valid:
        errors.append('No valid GT metrics')
    return errors


def choose(rows, objective):
    if objective not in ('p50_ms', 'p95_ms', 'mean_ms'):
        raise ValueError('Unknown timing objective')
    eligible = [r for r in rows if r['status'] == 'passed' and r['int8'] > 0]
    for r in eligible:
        if not r['times_ms'] or stats(r['times_ms']) != r['latency']:
            raise ValueError('Invalid elapsed time measurements')
    return min(
        eligible,
        key=lambda r: (r['latency'][objective], r['latency']['p95_ms'], -r['agreement'], r['id']),
        default=None,
    )
