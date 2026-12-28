"""Validate per-frame wall times before computing deployment percentiles."""

import csv
import math

from .common import load, save, stats

STAGES = (
    'read_decode_ms',
    'preprocess_ms',
    'geometry_ms',
    'setup_ms',
    'h2d_ms',
    'execute_ms',
    'd2h_ms',
    'postprocess_ms',
)
TOTALS = ('inference_ms', 'e2e_ms')
KEYS = ('repeat', 'frame', 'timestamp') + STAGES + TOTALS + ('device_free_bytes', 'io_buffer_bytes')
NAMES = (
    '图像读取与解码',
    '图像预处理',
    '标定与几何索引',
    '绑定与缓冲区准备',
    'H2D',
    'TensorRT 执行',
    'D2H',
    '输出检查与后处理',
    '传输和推理合计',
    '完整帧',
)


def _close(a, b):
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-5)


def summarize(rows, memory, timestamps, repeats, times, delta):
    n = len(timestamps) * repeats
    if not n or n != len(rows) or n != len(times):
        raise ValueError('Incomplete frame profile')
    total = memory['total_bytes']
    if (
        type(total) is not int
        or total <= 0
        or any(
            type(memory[k]) is not int or not 0 <= memory[k] <= total
            for k in ('initial_free_bytes', 'loaded_free_bytes', 'context_bytes')
        )
    ):
        raise ValueError('Invalid device memory readings')
    for i, row in enumerate(rows):
        rep, frame = divmod(i, len(timestamps))
        if (row['repeat'], row['frame'], row['timestamp']) != (
            rep,
            frame,
            timestamps[frame],
        ) or set(row) != set(KEYS):
            raise ValueError('Frame profile order or columns mismatch')
        if any(not math.isfinite(row[k]) or row[k] < 0 for k in STAGES + TOTALS):
            raise ValueError('Invalid stage duration')
        if (
            not _close(row['inference_ms'], times[i])
            or not _close(sum(row[k] for k in STAGES[4:7]), times[i])
            or not _close(sum(row[k] for k in STAGES), row['e2e_ms'])
            or min(row['inference_ms'], row['e2e_ms']) <= 0
        ):
            raise ValueError('Inconsistent frame timings')
        if not 0 <= row['device_free_bytes'] <= total or not 0 < row['io_buffer_bytes'] <= total:
            raise ValueError('Invalid frame memory readings')
    measured = max(0, memory['initial_free_bytes'] - min(r['device_free_bytes'] for r in rows))
    if measured / 2**20 != delta:
        raise ValueError('Inconsistent memory delta')
    stages = {}
    for name in STAGES + TOTALS:
        values = sorted(r[name] for r in rows)
        # The same P50 and nearest-rank P95 definition as the engine benchmark.
        stages[name] = dict(
            mean_ms=sum(values) / n,
            p50_ms=(values[(n - 1) // 2] + values[n // 2]) / 2,
            p95_ms=values[(95 * n + 99) // 100 - 1],
            p99_ms=values[(99 * n + 99) // 100 - 1],
        )
    return dict(
        samples=n,
        stages=stages,
        device_delta_mib=delta,
        io_capacity_mib=max(r['io_buffer_bytes'] for r in rows) / 2**20,
        context_mib=memory['context_bytes'] / 2**20,
    )


def measure(folder, timestamps, repeats):
    times = [float(x) for x in (folder / 'timing_ms.txt').read_text().split()]
    delta = int((folder / 'device_delta_bytes.txt').read_text()) / 2**20
    memory = load(folder / 'profile_memory.json')
    with (folder / 'profile.csv').open(newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != list(KEYS):
            raise ValueError('Unexpected timing CSV columns')
        rows = [
            {k: float(v) if k in STAGES + TOTALS else int(v) for k, v in row.items()}
            for row in reader
        ]
    summary = summarize(rows, memory, timestamps, repeats, times, delta)
    return dict(
        stats(times),
        times_ms=times,
        device_delta_mib=delta,
        profile=dict(rows=rows, memory=memory, summary=summary),
    )


def write_report(root, mode, latency, eval_args, device, engine_sha256):
    summary = latency['profile']['summary']
    stages = summary['stages']
    save(
        root / 'performance.json',
        dict(
            mode=mode, device=device, engine_sha256=engine_sha256, evaluation=eval_args, **summary
        ),
    )
    lines = [
        '# 单帧性能复测',
        '',
        f'{device} · {mode} · {eval_args["split"]} 集',
        '',
        f'引擎 SHA256 `{engine_sha256}`',
        '',
        f'预热 {eval_args["warmup"]} 轮，测量 {eval_args["repeats"]} 轮，共 {summary["samples"]} 次。',
        '',
        '| 阶段 | 均值 ms | P50 ms | P95 ms | P99 ms |',
        '|---|---:|---:|---:|---:|',
    ]
    for label, key in zip(NAMES, STAGES + TOTALS):
        lines.append(
            '| '
            + label
            + ' | {mean_ms:.3f} | {p50_ms:.3f} | {p95_ms:.3f} | {p99_ms:.3f} |'.format(
                **stages[key]
            )
        )
    lines.extend(
        [
            '',
            '每次都从图像文件读取到生成预测。完整帧按该次首尾时间计算，排除初始化、显存采样和结果落盘。H2D 后同步。传输与推理合计包含 H2D、执行和 D2H。重复帧可能命中文件缓存。',
            '',
            '实测设备空闲显存最大下降 {device_delta_mib:.2f} MiB，I/O 缓冲区最大容量 {io_capacity_mib:.2f} MiB，TensorRT 上下文需求 {context_mib:.2f} MiB。'.format(
                **summary
            ),
            '',
            '设备空闲显存受其他进程影响。这三项口径不同，不可相加。',
        ]
    )
    (root / 'performance.md').write_text('\n'.join(lines) + '\n')
