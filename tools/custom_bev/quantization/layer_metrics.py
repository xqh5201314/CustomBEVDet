"""Statistics over all elements. Fail closed on shape, dtype and NaN/Inf drift."""

import math

import numpy as np


def measure(a, b):
    if a.shape != b.shape or not a.size or a.dtype != np.float32 or b.dtype != np.float32:
        raise ValueError('Activation shape / type mismatch: {} vs {}'.format(a.shape, b.shape))

    def energy(x):
        flat = x.reshape(-1)
        return float(np.einsum('i,i->', flat, flat, dtype=np.float64))

    # Compute the small difference directly. Deriving it from a dot product
    # loses precision when comparing nearly identical FP32 activations.
    with np.errstate(invalid='ignore', over='ignore'):
        diff = np.subtract(a, b)
        np.abs(diff, out=diff)
        aa, bb, error = energy(a), energy(b), energy(diff)
    if not math.isfinite(aa + bb + error):
        raise ValueError('Non-finite activation or difference')
    if aa and bb:
        cosine = max(-1.0, min(1.0, (aa + bb - error) / (2 * math.sqrt(aa * bb))))
        # A float32 subtraction can swamp the dot product of dissimilar vectors.
        if cosine < 0.99:
            cosine = float(
                np.einsum('i,i->', a.reshape(-1), b.reshape(-1), dtype=np.float64)
            ) / math.sqrt(aa * bb)
    else:
        cosine = float(aa == bb)
    return dict(
        max_abs=float(diff.max()),
        mae=float(diff.mean(dtype=np.float64)),
        relative_l2=math.sqrt(error / max(aa, 1e-24)),
        cosine=cosine,
        sqnr_db=10 * math.log10(aa / error) if aa and error else None,
    )


def verdict(stats, strict, args):
    if strict:
        # A near-zero reference may be dominated by roundoff. Accept only
        # if either the scale-aware or the absolute FP32 bound is met.
        ok = stats['relative_l2'] <= args.fp32_rel_l2 or stats['max_abs'] <= 2e-5
        return 'passed' if ok else 'failed'
    if args.max_rel_l2 is None and args.min_cosine is None:
        return 'review'
    if (args.max_rel_l2 is not None and stats['relative_l2'] > args.max_rel_l2) or (
        args.min_cosine is not None and stats['cosine'] < args.min_cosine
    ):
        return 'failed'
    return 'passed'


def summarize(rows):
    groups = {}
    for row in rows:
        key = row['kind'], row['pair'], row['tensor']
        groups.setdefault(key, []).append(row)
    result = []
    for group in groups.values():
        if len({tuple(r['shape']) for r in group}) != 1:
            raise ValueError('Layer changed shape between frames')
        worst = max(group, key=lambda r: r['relative_l2'])
        first = group[0]
        states = {r['status'] for r in group}
        sqnr = [r['sqnr_db'] for r in group if r['sqnr_db'] is not None]
        result.append(
            dict(
                kind=first['kind'],
                pair=first['pair'],
                order=first['order'],
                name=first['name'],
                op=first['op'],
                tensor=first['tensor'],
                shape='x'.join(map(str, first['shape'])),
                frames=len(group),
                max_abs=max(r['max_abs'] for r in group),
                mae=sum(r['mae'] for r in group) / len(group),
                relative_l2=worst['relative_l2'],
                cosine=min(r['cosine'] for r in group),
                sqnr_db=min(sqnr) if sqnr else None,
                worst_frame=worst['frame'],
                worst_timestamp=worst['timestamp'],
                status='failed'
                if 'failed' in states
                else ('review' if 'review' in states else 'passed'),
            )
        )
    return result
