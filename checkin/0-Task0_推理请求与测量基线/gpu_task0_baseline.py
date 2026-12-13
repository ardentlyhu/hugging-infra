"""Task0 4.2(2) GPU 分支：单卡推理测量基线（66 同协议的教学模型版）。

在真实终端运行：conda activate infra && python 0-Task0_推理请求与测量基线/gpu_task0_baseline.py
记录 issue 要求的六项：TTFT、TPOT、E2E、输出吞吐、峰值显存、成功请求数。
协议与 0-前置任务 CPU 基线一致：固定 seed/prompt，64 入 32 出，单并发，
预热 3 + 测量 10，客户端 perf_counter + 每词元 cuda.synchronize；
每条请求输出与同权重 CPU 贪心逐词元比对，一致才计成功。
"""
import json, platform, statistics, subprocess, sys, time

import torch

sys.path.insert(0, '0-前置任务')
from minimal_cpu_experiment import CONFIG, TinyDecoder, percentile, run_request

OUT = 'results_gpu/task0_gpu_baseline.json'


class GPUDecoder(TinyDecoder):
    def forward(self, tokens, caches, start_pos, all_positions=False):
        batch, seq = tokens.shape
        positions = torch.arange(start_pos, start_pos + seq, device=tokens.device)
        hidden = self.embed(tokens) + self.pos(positions)
        new_caches = []
        for block, cache in zip(self.blocks, caches):
            hidden, new_cache = block(hidden, cache)
            new_caches.append(new_cache)
        logits = self.head(self.ln(hidden))
        return (logits if all_positions else logits[:, -1]), new_caches


def run_gpu_request(model, prompt, new_tokens):
    caches = [None] * len(model.blocks)
    torch.cuda.synchronize()
    submit = time.perf_counter_ns()
    logits, caches = model(prompt, caches, 0)
    first_token = int(logits.argmax(-1).item())
    torch.cuda.synchronize()
    token_times = [time.perf_counter_ns()]
    generated = [first_token]
    current = torch.tensor([[first_token]], device=prompt.device)
    for step in range(1, new_tokens):
        logits, caches = model(current, caches, prompt.shape[1] + step - 1)
        next_token = int(logits.argmax(-1).item())
        torch.cuda.synchronize()
        token_times.append(time.perf_counter_ns())
        generated.append(next_token)
        current = torch.tensor([[next_token]], device=prompt.device)
    completion = time.perf_counter_ns()
    to_ms = lambda ns: ns / 1e6
    return {
        'ttft_ms': to_ms(token_times[0] - submit),
        'tpot_ms': to_ms(token_times[-1] - token_times[0]) / (new_tokens - 1),
        'e2e_ms': to_ms(completion - submit),
        'output_tokens': len(generated),
        'output_token_ids': generated,
        'kv_positions_final': caches[0][0].shape[2],
        'finish_reason': 'length',
    }


def main():
    if not torch.cuda.is_available():
        raise SystemExit('CUDA 不可用：请在真实终端 conda activate infra 后运行本脚本。')
    cfg = CONFIG
    torch.manual_seed(cfg['seed'])
    torch.set_grad_enabled(False)
    cpu_model = TinyDecoder(cfg).eval()
    gpu_model = GPUDecoder(cfg).eval().to('cuda')
    gpu_model.load_state_dict(cpu_model.state_dict())
    generator = torch.Generator().manual_seed(cfg['seed'] + 1)
    prompt_cpu = torch.randint(0, cfg['vocab'], (1, cfg['prompt_len']), generator=generator)
    prompt_gpu = prompt_cpu.to('cuda')

    reference = run_request(cpu_model, prompt_cpu, cfg['new_tokens'])
    for _ in range(cfg['warmup_requests']):
        run_gpu_request(gpu_model, prompt_gpu, cfg['new_tokens'])

    torch.cuda.reset_peak_memory_stats()
    rows = []
    window_start = time.perf_counter_ns()
    for _ in range(cfg['measured_requests']):
        row = run_gpu_request(gpu_model, prompt_gpu, cfg['new_tokens'])
        row['matches_cpu_reference'] = row['output_token_ids'] == reference['output_token_ids']
        row['valid'] = (row['matches_cpu_reference']
                        and row['output_tokens'] == cfg['new_tokens']
                        and row['finish_reason'] == 'length')
        rows.append(row)
    window_ms = (time.perf_counter_ns() - window_start) / 1e6
    peak_bytes = torch.cuda.max_memory_allocated()

    successful = [row for row in rows if row['valid']]
    total_output = sum(row['output_tokens'] for row in successful)
    report = {
        'record_type': 'task0-gpu-baseline/v1',
        'identity': {
            'model': 'tiny-random-decoder 4L/d256（随机权重教学模型，非真实语言模型）',
            'workload': f"{cfg['prompt_len']} 入 / {cfg['new_tokens']} 出，单并发，greedy，"
                        f"预热 {cfg['warmup_requests']} + 测量 {cfg['measured_requests']}",
            'seed': cfg['seed'],
            'python': platform.python_version(),
            'torch': torch.__version__,
            'device': torch.cuda.get_device_name(0),
            'capability': list(torch.cuda.get_device_capability(0)),
            'timing_protocol': 'client-perf-counter-ns + per-token cuda.synchronize',
        },
        'ttft_ms': {'mean': statistics.mean(r['ttft_ms'] for r in rows),
                    'p50': percentile([r['ttft_ms'] for r in rows], 50),
                    'p95': percentile([r['ttft_ms'] for r in rows], 95)},
        'tpot_ms': {'mean': statistics.mean(r['tpot_ms'] for r in rows),
                    'p50': percentile([r['tpot_ms'] for r in rows], 50),
                    'p95': percentile([r['tpot_ms'] for r in rows], 95)},
        'e2e_ms': {'mean': statistics.mean(r['e2e_ms'] for r in rows),
                   'p50': percentile([r['e2e_ms'] for r in rows], 50),
                   'p95': percentile([r['e2e_ms'] for r in rows], 95)},
        'output_token_throughput_per_s': total_output / (window_ms / 1000),
        'measurement_window_ms': window_ms,
        'peak_memory_mib': peak_bytes / 1024 / 1024,
        'requests_total': len(rows),
        'requests_successful': len(successful),
        'all_outputs_match_cpu_reference': all(r['matches_cpu_reference'] for r in rows),
        'kv_positions_final': rows[0]['kv_positions_final'],
        'rows': [{key: value for key, value in row.items() if key != 'output_token_ids'}
                 for row in rows],
    }
    json.dump(report, open(OUT, 'w'), ensure_ascii=False, indent=1)
    summary = {key: report[key] for key in
               ('ttft_ms', 'tpot_ms', 'e2e_ms', 'output_token_throughput_per_s',
                'peak_memory_mib', 'requests_total', 'requests_successful',
                'all_outputs_match_cpu_reference')}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print('saved:', OUT)


if __name__ == '__main__':
    main()
