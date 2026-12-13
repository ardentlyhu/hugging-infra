"""Task0 4.2(2) 升级：真实 vLLM 服务的客户端流式测量基线（66 同协议）。

前置：vllm serve Qwen/Qwen2.5-0.5B-Instruct 已在 127.0.0.1:8000 运行。
在真实终端运行：
  envs/llm_vllm_cu128/bin/python 0-Task0_推理请求与测量基线/vllm_client_baseline.py
协议：固定 30 条请求、单并发、最多输出 64 词元、贪心（temperature=0）、
预热 5 次 + 重复 3 轮；客户端 perf_counter_ns 记录流式首/末内容时间；
输出词元数取服务端 usage 精确值；峰值显存由 nvidia-smi 后台采样。
"""
import hashlib, importlib.metadata, json, statistics, subprocess, threading, time

import httpx

BASE_URL = 'http://127.0.0.1:8000'
MODEL_ID = 'Qwen/Qwen2.5-0.5B-Instruct'
MAX_TOKENS = 64
WARMUP = 5
ROUNDS = 3
OUT = 'results_gpu/task0_vllm_baseline.json'

PROMPTS = [
    '用一句话解释什么是 KV Cache。',
    '用一句话解释 TTFT 和 TPOT 的区别。',
    '写一个 Python 函数判断回文字符串。',
    '解释什么是连续批处理。',
    '用三点说明预填充和解码的差异。',
    'What is speculative decoding?',
    'Explain prefix caching in one sentence.',
    'Write a Python one-liner to reverse a list.',
    '用一句话说明量化为什么省显存。',
    '解释 PagedAttention 的核心思想。',
    '什么是分块预填充？',
    '用一句话解释吞吐和延迟的权衡。',
    'Explain what CUDA graphs do for decoding.',
    '写一个计算斐波那契数列的 Python 函数。',
    '用一句话解释 Top-p 采样。',
    '解释为什么长输入会拉高 TTFT。',
    'What does gpu-memory-utilization control?',
    '用一句话说明 FlashAttention 的收益来源。',
    '解释请求取消为什么不能把 TTFT 记 0。',
    '用一句话解释算子融合。',
    'Write a haiku about GPUs.',
    '用一句话解释 W8A16 量化。',
    '解释 KV 池利用率为什么不能超过 100%。',
    '什么是投机解码的接受率？',
    '用一句话解释 E2E 延迟的组成。',
    'Explain the role of the scheduler in vLLM.',
    '用一句话说明解码阶段为什么受显存带宽限制。',
    '解释预热请求为什么不计入统计。',
    '用一句话解释 bf16 和 fp16 的区别。',
    '总结建立测量基线时最重要的三件事。',
]


def percentile(values, pct):
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(pct / 100 * (len(ordered) - 1))))
    return ordered[index]


def stream_request(client, prompt, round_start_ns):
    payload = {'model': MODEL_ID, 'prompt': prompt, 'max_tokens': MAX_TOKENS,
               'temperature': 0.0, 'stream': True,
               'stream_options': {'include_usage': True}}
    submit = time.perf_counter_ns()
    first_content = last_content = completion = None
    pieces, finish_reason, usage_tokens, stream_done = [], None, None, False
    with client.stream('POST', f'{BASE_URL}/v1/completions', json=payload) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith('data:'):
                continue
            body = line[len('data:'):].strip()
            if body == '[DONE]':
                stream_done = True
                completion = time.perf_counter_ns()
                break
            chunk = json.loads(body)
            if chunk.get('usage'):
                usage_tokens = chunk['usage']['completion_tokens']
            for choice in chunk.get('choices', []):
                text = choice.get('text') or ''
                if text:
                    now = time.perf_counter_ns()
                    if first_content is None:
                        first_content = now
                    last_content = now
                    pieces.append(text)
                if choice.get('finish_reason'):
                    finish_reason = choice['finish_reason']
    to_ms = lambda ns: ns / 1e6
    row = {
        'ok': stream_done and first_content is not None and usage_tokens is not None,
        'submit_offset_ms': to_ms(submit - round_start_ns),
        'first_content_offset_ms': to_ms(first_content - round_start_ns) if first_content else None,
        'last_content_offset_ms': to_ms(last_content - round_start_ns) if last_content else None,
        'completion_offset_ms': to_ms(completion - round_start_ns) if completion else None,
        'ttft_ms': to_ms(first_content - submit) if first_content else None,
        'tpot_ms': to_ms(last_content - first_content) / (usage_tokens - 1)
                   if first_content and usage_tokens and usage_tokens > 1 else None,
        'e2e_ms': to_ms(completion - submit) if completion else None,
        'output_tokens': usage_tokens,
        'estimated_output_tokens': False,
        'finish_reason': finish_reason,
        'stream_done_received': stream_done,
        'output_text': ''.join(pieces),
    }
    failures = []
    if not row['ok']:
        failures.append('request_failed')
    if not row['output_text'].strip():
        failures.append('empty_output')
    if row['ok']:
        if not 0 <= row['submit_offset_ms'] <= row['first_content_offset_ms'] \
                <= row['last_content_offset_ms'] <= row['completion_offset_ms']:
            failures.append('time_order')
        if not 1 <= usage_tokens <= MAX_TOKENS:
            failures.append('token_count')
        if not (finish_reason == 'stop' or (finish_reason == 'length' and usage_tokens == MAX_TOKENS)):
            failures.append('stop_reason')
    row['valid'] = not failures
    row['failures'] = failures
    return row


class MemorySampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.peak_mib = None
        self.stopped = threading.Event()

    def run(self):
        while not self.stopped.is_set():
            try:
                out = subprocess.run(
                    ['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                    capture_output=True, text=True, timeout=5)
                value = float(out.stdout.strip().splitlines()[0])
                self.peak_mib = value if self.peak_mib is None else max(self.peak_mib, value)
            except Exception:
                pass
            self.stopped.wait(0.2)


def summarize(rows, window_ms):
    successful = [row for row in rows if row['valid']]
    ttft = [row['ttft_ms'] for row in successful]
    tpot = [row['tpot_ms'] for row in successful if row['tpot_ms'] is not None]
    e2e = [row['e2e_ms'] for row in successful]
    total_output = sum(row['output_tokens'] for row in successful)
    return {
        'requests_total': len(rows),
        'requests_successful': len(successful),
        'ttft_ms': {'mean': statistics.mean(ttft), 'p50': percentile(ttft, 50),
                    'p95': percentile(ttft, 95)},
        'tpot_ms': {'mean': statistics.mean(tpot), 'p50': percentile(tpot, 50),
                    'p95': percentile(tpot, 95)},
        'e2e_ms': {'mean': statistics.mean(e2e), 'p50': percentile(e2e, 50),
                   'p95': percentile(e2e, 95)},
        'output_tokens_total': total_output,
        'measurement_window_ms': window_ms,
        'output_token_throughput_per_s': total_output / (window_ms / 1000),
    }


def main():
    workload_sha256 = hashlib.sha256(json.dumps(
        {'prompts': PROMPTS, 'max_tokens': MAX_TOKENS, 'temperature': 0.0,
         'rounds': ROUNDS, 'concurrency': 1}, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    sampler = MemorySampler()
    sampler.start()
    rounds = []
    with httpx.Client(timeout=httpx.Timeout(180.0, connect=10.0)) as client:
        models = client.get(f'{BASE_URL}/v1/models').json()['data'][0]
        warmup_start = time.perf_counter_ns()
        for index in range(WARMUP):
            stream_request(client, PROMPTS[index % len(PROMPTS)], warmup_start)
        for round_index in range(ROUNDS):
            round_start = time.perf_counter_ns()
            rows = [stream_request(client, prompt, round_start) for prompt in PROMPTS]
            window_ms = (time.perf_counter_ns() - round_start) / 1e6
            entry = summarize(rows, window_ms)
            entry['round'] = round_index + 1
            entry['rows'] = rows
            rounds.append(entry)
            print(f"round {round_index + 1}: {entry['requests_successful']}/{entry['requests_total']} 成功, "
                  f"TTFT mean {entry['ttft_ms']['mean']:.1f}ms, "
                  f"TPOT mean {entry['tpot_ms']['mean']:.2f}ms, "
                  f"吞吐 {entry['output_token_throughput_per_s']:.1f} tok/s")
    sampler.stopped.set()
    sampler.join(timeout=2)
    all_rows = [row for entry in rounds for row in entry['rows']]
    overall = summarize(all_rows, sum(entry['measurement_window_ms'] for entry in rounds))
    report = {
        'record_type': 'task0-vllm-client-baseline/v1',
        'identity': {
            'model_id': MODEL_ID,
            'model_root': models.get('root'),
            'max_model_len': models.get('max_model_len'),
            'workload_sha256': workload_sha256,
            'protocol': f'固定 {len(PROMPTS)} 请求/轮 × {ROUNDS} 轮，单并发，max_tokens={MAX_TOKENS}，'
                        f'temperature=0，预热 {WARMUP}；词元数取服务端 usage 精确值',
            'timing_protocol': 'client-perf-counter-ns（SSE 流式首/末内容时间）',
            'backend': 'vLLM OpenAI /v1/completions (stream)',
            'vllm': importlib.metadata.version('vllm'),
            'torch': importlib.metadata.version('torch'),
            'weights_source': 'ModelScope 镜像下载，本地目录 serving（--served-model-name 保持 HF ID）',
        },
        'overall': overall,
        'peak_gpu_memory_mib_nvidia_smi': sampler.peak_mib,
        'rounds': [{key: value for key, value in entry.items() if key != 'rows'} for entry in rounds],
        'rows': all_rows,
    }
    json.dump(report, open(OUT, 'w'), ensure_ascii=False, indent=1)
    print(json.dumps({'overall': overall,
                      'peak_gpu_memory_mib_nvidia_smi': sampler.peak_mib}, ensure_ascii=False, indent=1))
    print('saved:', OUT)


if __name__ == '__main__':
    main()
