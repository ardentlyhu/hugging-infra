"""并发 1 vs 批处理 4：同一模型与长度，观察每请求延迟与整窗吞吐的变化。"""
import json, statistics, time
import torch
from minimal_cpu_experiment import CONFIG, TinyDecoder, run_request

def run_batched(model, prompts, new_tokens):
    batch = prompts.shape[0]
    caches = [None] * len(model.blocks)
    start = time.perf_counter_ns()
    logits, caches = model(prompts, caches, 0)
    first = logits.argmax(-1)
    first_ns = time.perf_counter_ns()
    current = first.unsqueeze(1)
    last_ns = first_ns
    for step in range(1, new_tokens):
        logits, caches = model(current, caches, prompts.shape[1] + step - 1)
        current = logits.argmax(-1).unsqueeze(1)
        last_ns = time.perf_counter_ns()
    end = time.perf_counter_ns()
    return {
        'batch_size': batch,
        'ttft_ms': (first_ns - start) / 1e6,
        'tpot_ms': (last_ns - first_ns) / 1e6 / (new_tokens - 1),
        'e2e_ms': (end - start) / 1e6,
        'window_s': (end - start) / 1e9,
        'output_tokens': batch * new_tokens,
        'throughput_tok_per_s': batch * new_tokens / ((end - start) / 1e9),
    }

def main():
    cfg = CONFIG
    torch.manual_seed(cfg['seed'])
    torch.set_num_threads(cfg['torch_threads'])
    torch.set_grad_enabled(False)
    model = TinyDecoder(cfg).eval()
    gen = torch.Generator().manual_seed(cfg['seed'] + 1)
    prompt = torch.randint(0, cfg['vocab'], (1, cfg['prompt_len']), generator=gen)
    prompts4 = prompt.repeat(4, 1)

    for _ in range(3):
        run_request(model, prompt, cfg['new_tokens'])
        run_batched(model, prompts4, cfg['new_tokens'])

    single = [run_request(model, prompt, cfg['new_tokens']) for _ in range(10)]
    single_window = sum(r['e2e_ms'] for r in single) / 1000
    batched = [run_batched(model, prompts4, cfg['new_tokens']) for _ in range(10)]
    result = {
        'note': '批处理4=同一轮同时执行4条相同请求（教学演示，非真实调度器）',
        'concurrency_1': {
            'ttft_ms_mean': statistics.mean(r['ttft_ms'] for r in single),
            'tpot_ms_mean': statistics.mean(r['tpot_ms'] for r in single),
            'e2e_ms_mean': statistics.mean(r['e2e_ms'] for r in single),
            'throughput_tok_per_s': 10 * cfg['new_tokens'] / single_window,
        },
        'batched_4': {
            'ttft_ms_mean': statistics.mean(r['ttft_ms'] for r in batched),
            'tpot_ms_mean': statistics.mean(r['tpot_ms'] for r in batched),
            'e2e_ms_mean': statistics.mean(r['e2e_ms'] for r in batched),
            'throughput_tok_per_s': statistics.mean(r['throughput_tok_per_s'] for r in batched),
        },
    }
    json.dump(result, open('0-前置任务/results/concurrency_demo.json', 'w'),
              ensure_ascii=False, indent=1)
    print(json.dumps(result, ensure_ascii=False, indent=1))

if __name__ == '__main__':
    main()
