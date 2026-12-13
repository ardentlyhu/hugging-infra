"""前置任务最小实验：固定输入输出长度，单并发完整跑通一条生成请求。

随机权重的小型解码器（仅用于计时，不代表任何真实模型质量），
真实 CPU 计算：预填充建立 KV 缓存，逐词元解码读写缓存。
"""
import hashlib, json, platform, statistics, sys, time

import torch
import torch.nn as nn
import torch.nn.functional as F

CONFIG = {
    'model': 'tiny-random-decoder (教学用随机权重)',
    'layers': 4, 'd_model': 256, 'heads': 4, 'vocab': 512, 'max_seq': 256,
    'dtype': 'float32', 'device': 'cpu',
    'prompt_len': 64, 'new_tokens': 32, 'concurrency': 1,
    'warmup_requests': 3, 'measured_requests': 10,
    'seed': 20261213, 'torch_threads': 8,
    'sampling': 'greedy argmax', 'timing_protocol': 'client-perf-counter-ns',
}


class Block(nn.Module):
    def __init__(self, d_model, heads):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(),
                                nn.Linear(4 * d_model, d_model))

    def forward(self, x, cache):
        batch, seq, dim = x.shape
        head_dim = dim // self.heads
        qkv = self.qkv(self.ln1(x)).view(batch, seq, 3, self.heads, head_dim)
        query, key, value = qkv.unbind(2)
        query, key, value = (t.transpose(1, 2) for t in (query, key, value))
        if cache is not None:
            past_key, past_value = cache
            key = torch.cat([past_key, key], dim=2)
            value = torch.cat([past_value, value], dim=2)
        new_cache = (key, value)
        past_len = cache[0].shape[2] if cache is not None else 0
        if seq > 1 and past_len == 0:
            attn = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        elif seq > 1:
            query_pos = torch.arange(past_len, past_len + seq)
            key_pos = torch.arange(past_len + seq)
            mask = key_pos[None, :] <= query_pos[:, None]
            attn = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
        else:
            attn = F.scaled_dot_product_attention(query, key, value)
        attn = attn.transpose(1, 2).reshape(batch, seq, dim)
        x = x + self.proj(attn)
        x = x + self.ff(self.ln2(x))
        return x, new_cache


class TinyDecoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embed = nn.Embedding(cfg['vocab'], cfg['d_model'])
        self.pos = nn.Embedding(cfg['max_seq'], cfg['d_model'])
        self.blocks = nn.ModuleList(Block(cfg['d_model'], cfg['heads'])
                                    for _ in range(cfg['layers']))
        self.ln = nn.LayerNorm(cfg['d_model'])
        self.head = nn.Linear(cfg['d_model'], cfg['vocab'], bias=False)

    def forward(self, tokens, caches, start_pos, all_positions=False):
        batch, seq = tokens.shape
        positions = torch.arange(start_pos, start_pos + seq)
        x = self.embed(tokens) + self.pos(positions)
        new_caches = []
        for block, cache in zip(self.blocks, caches):
            x, new_cache = block(x, cache)
            new_caches.append(new_cache)
        logits = self.head(self.ln(x))
        return (logits if all_positions else logits[:, -1]), new_caches


def run_request(model, prompt, new_tokens):
    caches = [None] * len(model.blocks)
    submit = time.perf_counter_ns()
    logits, caches = model(prompt, caches, 0)
    first_token = int(logits.argmax(-1).item())
    first_token_ns = time.perf_counter_ns()
    token_times = [first_token_ns]
    generated = [first_token]
    current = torch.tensor([[first_token]])
    for step in range(1, new_tokens):
        logits, caches = model(current, caches, prompt.shape[1] + step - 1)
        next_token = int(logits.argmax(-1).item())
        token_times.append(time.perf_counter_ns())
        generated.append(next_token)
        current = torch.tensor([[next_token]])
    completion_ns = time.perf_counter_ns()
    to_ms = lambda ns: ns / 1e6
    ttft = to_ms(first_token_ns - submit)
    span = to_ms(token_times[-1] - token_times[0])
    return {
        'ok': True,
        'submit_offset_ms': 0.0,
        'ttft_ms': ttft,
        'tpot_ms': span / (new_tokens - 1),
        'token_span_ms': span,
        'e2e_ms': to_ms(completion_ns - submit),
        'stream_tail_ms': to_ms(completion_ns - token_times[-1]),
        'output_tokens': len(generated),
        'finish_reason': 'length',
        'output_token_ids': generated,
        'kv_positions_final': caches[0][0].shape[2],
    }


def percentile(values, pct):
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(pct / 100 * (len(ordered) - 1))))
    return ordered[idx]


def main():
    cfg = CONFIG
    torch.manual_seed(cfg['seed'])
    torch.set_num_threads(cfg['torch_threads'])
    torch.set_grad_enabled(False)
    model = TinyDecoder(cfg).eval()
    generator = torch.Generator().manual_seed(cfg['seed'] + 1)
    prompt = torch.randint(0, cfg['vocab'], (1, cfg['prompt_len']), generator=generator)
    workload_sha256 = hashlib.sha256(
        json.dumps({'prompt_ids': prompt.tolist(), 'config': cfg}, sort_keys=True).encode()
    ).hexdigest()

    for _ in range(cfg['warmup_requests']):
        run_request(model, prompt, cfg['new_tokens'])

    rows = []
    window_start = time.perf_counter_ns()
    for _ in range(cfg['measured_requests']):
        rows.append(run_request(model, prompt, cfg['new_tokens']))
    window_s = (time.perf_counter_ns() - window_start) / 1e9

    total_tokens = sum(row['output_tokens'] for row in rows)
    summary = {
        'requests': len(rows),
        'successful_requests': len(rows),
        'failed_requests': 0,
        'output_tokens': total_tokens,
        'duration_s': window_s,
        'output_token_throughput_per_s': total_tokens / window_s,
        'ttft_ms_mean': statistics.mean(r['ttft_ms'] for r in rows),
        'ttft_ms_p95': percentile([r['ttft_ms'] for r in rows], 95),
        'tpot_ms_mean': statistics.mean(r['tpot_ms'] for r in rows),
        'tpot_ms_p95': percentile([r['tpot_ms'] for r in rows], 95),
        'e2e_ms_mean': statistics.mean(r['e2e_ms'] for r in rows),
        'e2e_ms_p95': percentile([r['e2e_ms'] for r in rows], 95),
    }
    evidence = {
        'record_type': 'prereq-minimal-baseline/v1',
        'identity': {
            'config': cfg, 'workload_sha256': workload_sha256,
            'torch_version': torch.__version__, 'python_version': sys.version.split()[0],
            'platform': platform.platform(),
            'actual_threads': torch.get_num_threads(),
            'model_revision': 'random-seed-20261213 (无真实权重，教学计时)',
            'quality_note': '随机权重，输出内容无意义，仅测量真实 CPU 执行时间',
        },
        'summary': summary,
        'requests': rows,
    }
    out = '0-前置任务/results/minimal_cpu_baseline.json'
    json.dump(evidence, open(out, 'w'), ensure_ascii=False, indent=1)
    print(json.dumps({'identity': evidence['identity'], 'summary': summary},
                     ensure_ascii=False, indent=1))
    print('saved:', out)


if __name__ == '__main__':
    main()
