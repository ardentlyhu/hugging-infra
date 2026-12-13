"""输入长度扫描：同模型同卡仅输入长度不同，观察 TTFT / TPOT / E2E 变化。"""
import json, statistics, sys, time

import torch

from minimal_cpu_experiment import CONFIG, TinyDecoder, run_request, percentile

PROMPT_LENS = [32, 64, 128, 192]


def main():
    cfg = dict(CONFIG)
    torch.manual_seed(cfg['seed'])
    torch.set_num_threads(cfg['torch_threads'])
    torch.set_grad_enabled(False)
    model = TinyDecoder(cfg).eval()
    generator = torch.Generator().manual_seed(cfg['seed'] + 1)
    results = []
    for prompt_len in PROMPT_LENS:
        cfg_case = dict(cfg, prompt_len=prompt_len)
        prompt = torch.randint(0, cfg['vocab'], (1, prompt_len), generator=generator)
        for _ in range(cfg['warmup_requests']):
            run_request(model, prompt, cfg['new_tokens'])
        rows = []
        window_start = time.perf_counter_ns()
        for _ in range(cfg['measured_requests']):
            rows.append(run_request(model, prompt, cfg['new_tokens']))
        window_s = (time.perf_counter_ns() - window_start) / 1e9
        total_tokens = sum(row['output_tokens'] for row in rows)
        results.append({
            'prompt_len': prompt_len,
            'new_tokens': cfg['new_tokens'],
            'requests': len(rows),
            'ttft_ms_mean': statistics.mean(r['ttft_ms'] for r in rows),
            'ttft_ms_p95': percentile([r['ttft_ms'] for r in rows], 95),
            'tpot_ms_mean': statistics.mean(r['tpot_ms'] for r in rows),
            'e2e_ms_mean': statistics.mean(r['e2e_ms'] for r in rows),
            'kv_positions_final': rows[0]['kv_positions_final'],
            'output_token_throughput_per_s': total_tokens / window_s,
        })
    evidence = {
        'record_type': 'prereq-input-length-sweep/v1',
        'identity': {
            'config': cfg, 'torch_version': torch.__version__,
            'python_version': sys.version.split()[0],
            'quality_note': '随机权重教学模型，仅测量真实 CPU 执行时间',
            'protocol': '同一模型实例，仅输入长度不同；输出固定 32；预热 3 + 测量 10；单并发',
        },
        'cases': results,
    }
    out = '0-前置任务/results/input_length_sweep.json'
    json.dump(evidence, open(out, 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(results, ensure_ascii=False, indent=1))
    print('saved:', out)


if __name__ == '__main__':
    main()
