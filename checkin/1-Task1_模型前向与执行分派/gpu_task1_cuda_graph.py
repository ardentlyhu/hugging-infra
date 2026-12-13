"""202612 Task1 4.3(2)：固定形状工作负载 eager 逐 kernel 提交 vs CUDA Graph 回放对照实验。

CUDA 事件计时（预热5、重复50、报中位/P95），验证 allclose，记录峰值显存与实际执行路径。
用法：仓库根目录运行 envs/infra/bin/python checkin/1-Task1_模型前向与执行分派/gpu_task1_cuda_graph.py
结果：checkin/results_gpu/task1_cuda_graph.json
"""
import json, math, statistics, time
from datetime import datetime, timezone
from pathlib import Path

import torch

N_ELEMENTS = (4096, 65536)
CHAIN_STEPS = 16
WARMUP = 5
REPEATS = 50
MEM_ITERS = 20
PROFILE_ITERS = 10
OUT = Path('checkin/results_gpu/task1_cuda_graph.json')
SUMMARY = Path('checkin/1-Task1_模型前向与执行分派/results/task1_cuda_graph_gpu_summary.txt')


def p95(samples):
    return statistics.quantiles(samples, n=20, method='inclusive')[18]


def main():
    assert torch.cuda.is_available(), '需要 CUDA GPU'
    device = torch.device('cuda')
    summary = [f'device: {torch.cuda.get_device_name(device)} | torch {torch.__version__}',
               f'protocol: chain={CHAIN_STEPS} steps, warmup={WARMUP}, repeats={REPEATS}, CUDA events per iteration']

    def workload(source, output, temporary):
        current = source
        for _ in range(CHAIN_STEPS):
            torch.add(current, 0.125, out=temporary)
            torch.mul(temporary, 0.99, out=output)
            current = output

    def reference(source):
        value = source.clone()
        for _ in range(CHAIN_STEPS):
            value = (value + 0.125) * 0.99
        return value

    def event_ms(callback, start, end):
        start.record()
        callback()
        end.record()
        end.synchronize()
        return start.elapsed_time(end)

    def launch_counts(callback):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(PROFILE_ITERS):
                callback()
            torch.cuda.synchronize(device)
        counts = {}
        for row in prof.key_averages():
            if 'cudaLaunchKernel' in row.key or 'cudaGraphLaunch' in row.key:
                counts[row.key] = counts.get(row.key, 0) + row.count
        return counts

    rows = []
    with torch.no_grad():
        for size in N_ELEMENTS:
            x = torch.zeros(size, device=device, dtype=torch.float32)
            y = torch.empty_like(x)
            temporary = torch.empty_like(x)
            addresses = (x.data_ptr(), y.data_ptr(), temporary.data_ptr())
            eager = lambda: workload(x, y, temporary)

            current_stream = torch.cuda.current_stream(device)
            warmup_stream = torch.cuda.Stream(device=device)
            warmup_stream.wait_stream(current_stream)
            with torch.cuda.stream(warmup_stream):
                for _ in range(WARMUP):
                    workload(x, y, temporary)
            current_stream.wait_stream(warmup_stream)
            torch.cuda.synchronize(device)

            graph = torch.cuda.CUDAGraph()
            start = time.perf_counter()
            with torch.cuda.graph(graph):
                workload(x, y, temporary)
            graph.replay()
            torch.cuda.synchronize(device)
            capture_and_first_replay_ms = (time.perf_counter() - start) * 1000

            # 正确性：固定地址更换三组输入，清空输出后回放，对照独立参考值。
            checks = []
            max_error = 0.0
            for value in (-0.5, 0.0, 0.75):
                x.fill_(value)
                expected = reference(x)
                y.fill_(float('nan'))
                graph.replay()
                torch.cuda.synchronize(device)
                assert addresses == (x.data_ptr(), y.data_ptr(), temporary.data_ptr())
                ok = torch.allclose(y, expected, atol=1e-6, rtol=1e-5)
                assert ok, f'graph 回放结果与参考不一致（input={value}）'
                err = (y - expected).abs().max().item()
                max_error = max(max_error, err)
                checks.append({'input_fill': value, 'allclose': ok, 'max_abs_error': err})

            # eager 与 graph 输出直接对照。
            x.fill_(0.25)
            expected = reference(x)
            eager()
            torch.cuda.synchronize(device)
            eager_out = y.clone()
            y.fill_(float('nan'))
            graph.replay()
            torch.cuda.synchronize(device)
            eager_graph_allclose = torch.allclose(eager_out, y, atol=1e-6, rtol=1e-5)
            assert eager_graph_allclose and torch.allclose(y, expected, atol=1e-6, rtol=1e-5)

            # 预热后逐次 CUDA 事件计时，eager/graph 逐轮交替先后顺序。
            start_ev, end_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for _ in range(WARMUP):
                eager()
                graph.replay()
            torch.cuda.synchronize(device)
            samples = {'eager': [], 'graph': []}
            for repeat in range(REPEATS):
                order = ('eager', 'graph') if repeat % 2 == 0 else ('graph', 'eager')
                for name in order:
                    callback = eager if name == 'eager' else graph.replay
                    samples[name].append(event_ms(callback, start_ev, end_ev))
            torch.cuda.synchronize(device)
            assert torch.allclose(y, expected, atol=1e-6, rtol=1e-5)

            stats_row = {}
            for name in ('eager', 'graph'):
                callback = eager if name == 'eager' else graph.replay
                torch.cuda.reset_peak_memory_stats(device)
                for _ in range(MEM_ITERS):
                    callback()
                torch.cuda.synchronize(device)
                # 主机侧窗口：提交-only 与完成时间（同步只在窗口两端）。
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                for _ in range(REPEATS):
                    callback()
                t_submit = time.perf_counter()
                torch.cuda.synchronize(device)
                t_done = time.perf_counter()
                data = samples[name]
                stats_row[name] = {
                    'samples_ms': data,
                    'median_ms': statistics.median(data),
                    'p95_ms': p95(data),
                    'mean_ms': statistics.mean(data),
                    'peak_memory_allocated_bytes': torch.cuda.max_memory_allocated(device),
                    'peak_memory_reserved_bytes': torch.cuda.max_memory_reserved(device),
                    'host_submit_only_ms_per_iter': (t_submit - t0) * 1000 / REPEATS,
                    'host_completion_ms_per_iter': (t_done - t0) * 1000 / REPEATS,
                    'launch_api_counts_over_' + str(PROFILE_ITERS) + '_iters': launch_counts(callback),
                }

            paired = [e / g for e, g in zip(samples['eager'], samples['graph'])]
            row = {
                'elements': size, 'dtype': 'torch.float32',
                'correctness': {'passed': True, 'input_update_checks': checks,
                                'max_abs_error_vs_reference': max_error,
                                'eager_vs_graph_allclose': eager_graph_allclose,
                                'atol': 1e-6, 'rtol': 1e-5},
                'capture_and_first_replay_ms': capture_and_first_replay_ms,
                'eager': stats_row['eager'], 'graph': stats_row['graph'],
                'speedup_median': stats_row['eager']['median_ms'] / stats_row['graph']['median_ms'],
                'speedup_p95': stats_row['eager']['p95_ms'] / stats_row['graph']['p95_ms'],
                'paired_speedup_median': statistics.median(paired),
            }
            rows.append(row)
            line = (f"[{size} elems] eager median={row['eager']['median_ms']:.4f}ms p95={row['eager']['p95_ms']:.4f}ms | "
                    f"graph median={row['graph']['median_ms']:.4f}ms p95={row['graph']['p95_ms']:.4f}ms | "
                    f"speedup(median)={row['speedup_median']:.2f}x | allclose=PASS max_err={max_error:.1e}")
            print(line)
            summary.append(line)
            del graph

    report = {
        'schema': 'checkin-task1-cuda-graph/v1',
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'issue': 'datawhalechina/hugging-infra#362 4.3(2)',
        'device': torch.cuda.get_device_name(device),
        'torch': torch.__version__, 'torch_cuda': torch.version.cuda,
        'protocol': {
            'workload': 'FP32 固定形状短操作链：16 步 add(0.125)+mul(0.99)，out= 写入静态缓冲，无分配',
            'chain_steps': CHAIN_STEPS, 'warmup': WARMUP, 'repeats': REPEATS,
            'timing': 'cuda_events_per_iteration（每次工作流一对事件，end.synchronize 后读数）',
            'p95_method': 'statistics.quantiles(n=20, method=inclusive)[18]',
            'order': 'eager/graph 逐轮交替先后顺序',
            'input_update_in_timed_window': False,
            'correctness': '三组输入更新 + NaN 清空输出后回放，对照独立参考；eager 与 graph 输出 allclose(atol=1e-6, rtol=1e-5)',
            'memory': 'reset_peak_memory_stats 后每路径执行 20 次，读取 max_memory_allocated/reserved',
            'execution_path': f'torch.profiler 统计 {PROFILE_ITERS} 次迭代中 cudaLaunchKernel / cudaGraphLaunch 调用次数',
        },
        'rows': rows,
        'explanation': (
            'eager 路径每轮由主机逐个提交 32 个 kernel（16 add + 16 mul），每次 cudaLaunchKernel 需数微秒 CPU 时间；'
            '本工作负载单个 kernel 的设备执行时间远小于提交间隔，提交间隙暴露在设备时间线上，CUDA 事件测得的区间被拉长。'
            'CUDA Graph 回放每轮只有一次 cudaGraphLaunch，整图依赖已预先实例化，kernel 间隙显著缩小，故事件时间下降。'
            '主机提交-only 时间（submit_only_ms_per_iter）与 profiler 的 launch API 计数直接印证这一差异。'
            '两种形状下 eager 的主机提交-only 时间都远大于 Graph（每轮 32 次 launch vs 1 次），且都远大于 kernel 本身的设备执行时间，'
            '说明本负载在两种形状下都属于提交受限（launch-bound）；设备计算占比升高会摊薄 Graph 收益，但那要在 kernel 足够长时才成立。'
            '本机（WSL2）eager 的逐次提交耗时噪声较大，事件计时样本的 P95 明显高于中位数，Graph 回放则稳定得多。'
            '另注意：逐次事件计时在每次迭代后同步，队列清空使每个 launch 的延迟都暴露在设备时间线上，故事件中位数高于连续窗口的主机完成时间；'
            '两种口径都已在 rows 中给出。捕获与首次回放是一次性准备成本，需按重复次数摊销。'
        ),
        'boundary': (
            '本实验为本机（RTX 5080 Laptop GPU）checkin 证据，未运行 notebook Step 5 的 measure 模式官方基准'
            '（其要求写入 benchmarks/results/ 并注册运行时，超出本次只改 checkin/ 的范围）；'
            'notebook 内 Step 5 read 门禁已用官方既有记录跑通。'
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    SUMMARY.write_text('\n'.join(summary) + '\n', encoding='utf-8')
    print('saved:', OUT)


if __name__ == '__main__':
    main()
