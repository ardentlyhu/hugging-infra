"""Task1 GPU 机制实验：单层手算前向 / Attention 对照 / eager-compile 候选卡 / GPU 基线。

在真实终端运行：conda activate infra && python 1-Task1_模型前向与执行分派/gpu_task1_experiments.py
结果写入 results_gpu/task1_gpu_experiments.json。
"""
import json, math, os, statistics, sys, time

import torch
import torch.nn.functional as F

sys.path.insert(0, '0-前置任务')
from minimal_cpu_experiment import CONFIG, TinyDecoder

OUT = 'results_gpu/task1_gpu_experiments.json'
SEED = 20261213
DEV = 'cuda'


class GPUDecoder(TinyDecoder):
    def forward(self, tokens, caches, start_pos, all_positions=False):
        batch, seq = tokens.shape
        positions = torch.arange(start_pos, start_pos + seq, device=tokens.device)
        x = self.embed(tokens) + self.pos(positions)
        new_caches = []
        for block, cache in zip(self.blocks, caches):
            x, new_cache = block(x, cache)
            new_caches.append(new_cache)
        logits = self.head(self.ln(x))
        return (logits if all_positions else logits[:, -1]), new_caches


def cuda_time(fn, warmup=5, repeats=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    ordered = sorted(samples)
    return {'median_ms': statistics.median(samples),
            'p95_ms': ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))],
            'repeats': repeats}


def part_a_single_layer():
    torch.manual_seed(SEED)
    batch, seq, dim, heads = 1, 8, 64, 4
    head_dim = dim // heads
    x = torch.randn(batch, seq, dim, device=DEV)
    ln1_w = torch.randn(dim, device=DEV); ln1_b = torch.randn(dim, device=DEV)
    qkv_w = torch.randn(3 * dim, dim, device=DEV); qkv_b = torch.randn(3 * dim, device=DEV)
    proj_w = torch.randn(dim, dim, device=DEV); proj_b = torch.randn(dim, device=DEV)
    ln2_w = torch.randn(dim, device=DEV); ln2_b = torch.randn(dim, device=DEV)
    ff1_w = torch.randn(4 * dim, dim, device=DEV); ff1_b = torch.randn(4 * dim, device=DEV)
    ff2_w = torch.randn(dim, 4 * dim, device=DEV); ff2_b = torch.randn(dim, device=DEV)
    trace = []

    def record(name, tensor):
        trace.append({'step': name, 'shape': list(tensor.shape),
                      'dtype': str(tensor.dtype), 'device': str(tensor.device)})
        return tensor

    normed = record('ln1', F.layer_norm(x, (dim,), ln1_w, ln1_b))
    qkv = record('qkv_projection', F.linear(normed, qkv_w, qkv_b))
    qkv = qkv.view(batch, seq, 3, heads, head_dim)
    query, key, value = (t.transpose(1, 2) for t in qkv.unbind(2))
    record('q_k_v_split', query)
    scores = record('qk_scores', query @ key.transpose(-2, -1) / math.sqrt(head_dim))
    mask = torch.triu(torch.ones(seq, seq, device=DEV, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float('-inf'))
    attn = record('softmax_attn', F.softmax(scores, dim=-1) @ value)
    merged = record('merge_heads', attn.transpose(1, 2).reshape(batch, seq, dim))
    projected = record('out_projection', F.linear(merged, proj_w, proj_b))
    resid1 = record('residual_1', x + projected)
    normed2 = record('ln2', F.layer_norm(resid1, (dim,), ln2_w, ln2_b))
    hidden = record('ffn_expand_gelu', F.gelu(F.linear(normed2, ff1_w, ff1_b)))
    ff_out = record('ffn_contract', F.linear(hidden, ff2_w, ff2_b))
    output = record('residual_2_output', resid1 + ff_out)

    qkv_ref = F.linear(normed, qkv_w, qkv_b).view(batch, seq, 3, heads, head_dim)
    qr, kr, vr = (t.transpose(1, 2) for t in qkv_ref.unbind(2))
    sdpa = F.scaled_dot_product_attention(qr, kr, vr, is_causal=True)
    sdpa_out = sdpa.transpose(1, 2).reshape(batch, seq, dim)
    max_diff = (attn.transpose(1, 2).reshape(batch, seq, dim) - sdpa_out).abs().max().item()
    return {'config': {'batch': batch, 'seq': seq, 'dim': dim, 'heads': heads, 'dtype': 'float32'},
            'trace': trace, 'explicit_vs_sdpa_max_abs_diff': max_diff,
            'consistent': max_diff < 1e-4}


def part_b_attention():
    torch.manual_seed(SEED)
    cases = []
    for batch, heads, seq, head_dim in ((1, 4, 256, 64), (1, 8, 512, 64),
                                        (1, 8, 1024, 128), (1, 16, 2048, 64)):
        query = torch.randn(batch, heads, seq, head_dim, device=DEV, dtype=torch.float16)
        key = torch.randn_like(query); value = torch.randn_like(query)

        def explicit():
            scores = query @ key.transpose(-2, -1) / math.sqrt(head_dim)
            mask = torch.triu(torch.ones(seq, seq, device=DEV, dtype=torch.bool), diagonal=1)
            return F.softmax(scores.masked_fill(mask, float('-inf')), dim=-1) @ value

        def sdpa():
            return F.scaled_dot_product_attention(query, key, value, is_causal=True)

        ref, got = explicit(), sdpa()
        max_diff = (ref - got).abs().max().item()
        torch.cuda.reset_peak_memory_stats()
        explicit_time = cuda_time(explicit)
        explicit_peak = torch.cuda.max_memory_allocated() // 1024
        torch.cuda.reset_peak_memory_stats()
        sdpa_time = cuda_time(sdpa)
        sdpa_peak = torch.cuda.max_memory_allocated() // 1024
        flash_status = 'ok'
        try:
            from torch.nn.attention import SDPBackend, sdpa_kernel
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
                flash_out = F.scaled_dot_product_attention(query, key, value, is_causal=True)
            flash_diff = (flash_out - got).abs().max().item()
        except Exception as exc:
            flash_status = f'fallback: {type(exc).__name__}: {exc}'
            flash_diff = None
        cases.append({'shape': [batch, heads, seq, head_dim], 'dtype': 'float16',
                      'max_abs_diff': max_diff, 'consistent': max_diff < 2e-2,
                      'explicit': explicit_time, 'explicit_peak_kib': explicit_peak,
                      'sdpa': sdpa_time, 'sdpa_peak_kib': sdpa_peak,
                      'speedup_median': explicit_time['median_ms'] / sdpa_time['median_ms'],
                      'flash_backend': flash_status, 'flash_vs_default_diff': flash_diff})
    return cases


def part_c_compile():
    torch.manual_seed(SEED)
    torch.set_grad_enabled(False)
    model = GPUDecoder(CONFIG).eval().to(DEV)
    prompt = torch.randint(0, CONFIG['vocab'], (1, 128), device=DEV)
    single = torch.randint(0, CONFIG['vocab'], (1, 1), device=DEV)
    caches = [None] * len(model.blocks)

    def eager_prefill():
        return model(prompt, [None] * len(model.blocks), 0)

    def eager_decode():
        return model(single, caches, 128)

    eager_prefill_time = cuda_time(eager_prefill)
    eager_decode_time = cuda_time(eager_decode)
    torch.cuda.reset_peak_memory_stats()
    eager_prefill()
    eager_peak = torch.cuda.max_memory_allocated() // 1024
    eager_out, _ = eager_prefill()

    card = {'workload': 'TinyDecoder 4L/d256 prefill seq=128 与 decode seq=1（带 KV，位置 128）',
            'warmup': 5, 'repeats': 20,
            'eager_prefill': eager_prefill_time, 'eager_decode': eager_decode_time,
            'eager_peak_kib': eager_peak}
    try:
        torch._dynamo.reset()
        compiled = torch.compile(model)
        torch.cuda.synchronize()
        compile_start = time.perf_counter()
        compiled_out, _ = compiled(prompt, [None] * len(model.blocks), 0)
        torch.cuda.synchronize()
        first_call_s = time.perf_counter() - compile_start
        diff = (compiled_out - eager_out).abs().max().item()

        def compiled_prefill():
            return compiled(prompt, [None] * len(model.blocks), 0)

        compiled_time = cuda_time(compiled_prefill)
        torch.cuda.reset_peak_memory_stats()
        compiled_prefill()
        compiled_peak = torch.cuda.max_memory_allocated() // 1024
        card.update({'compiled_ok': True, 'first_call_incl_compile_s': first_call_s,
                     'output_max_abs_diff': diff, 'consistent': diff < 1e-3,
                     'compiled_prefill': compiled_time, 'compiled_peak_kib': compiled_peak,
                     'steady_speedup': eager_prefill_time['median_ms'] / compiled_time['median_ms'],
                     'oneshot_eager_ms': eager_prefill_time['median_ms'],
                     'oneshot_compile_ms': first_call_s * 1000,
                     'actual_path': 'torch.compile (inductor)', 'fallback_reason': None})
    except Exception as exc:
        card.update({'compiled_ok': False, 'actual_path': 'eager',
                     'fallback_reason': f'{type(exc).__name__}: {exc}'})
    return card


def part_d_gpu_baseline():
    torch.manual_seed(SEED)
    torch.set_grad_enabled(False)
    model = GPUDecoder(CONFIG).eval().to(DEV)
    generator = torch.Generator(device=DEV).manual_seed(SEED + 1)

    def run_request(prompt, new_tokens):
        caches = [None] * len(model.blocks)
        torch.cuda.synchronize()
        submit = time.perf_counter_ns()
        logits, caches = model(prompt, caches, 0)
        token = int(logits.argmax(-1).item())
        torch.cuda.synchronize()
        first_ns = time.perf_counter_ns()
        times = [first_ns]
        current = torch.tensor([[token]], device=DEV)
        for step in range(1, new_tokens):
            logits, caches = model(current, caches, prompt.shape[1] + step - 1)
            token = int(logits.argmax(-1).item())
            torch.cuda.synchronize()
            times.append(time.perf_counter_ns())
            current = torch.tensor([[token]], device=DEV)
        end_ns = time.perf_counter_ns()
        return {'ttft_ms': (first_ns - submit) / 1e6,
                'tpot_ms': (times[-1] - times[0]) / 1e6 / (new_tokens - 1),
                'e2e_ms': (end_ns - submit) / 1e6,
                'kv_positions_final': caches[0][0].shape[2]}

    cases = []
    for prompt_len in (32, 64, 128, 192):
        prompt = torch.randint(0, CONFIG['vocab'], (1, prompt_len),
                               generator=generator, device=DEV)
        for _ in range(3):
            run_request(prompt, 32)
        rows = []
        window_start = time.perf_counter_ns()
        for _ in range(10):
            rows.append(run_request(prompt, 32))
        window_s = (time.perf_counter_ns() - window_start) / 1e9
        cases.append({'prompt_len': prompt_len, 'new_tokens': 32, 'requests': 10,
                      'ttft_ms_mean': statistics.mean(r['ttft_ms'] for r in rows),
                      'tpot_ms_mean': statistics.mean(r['tpot_ms'] for r in rows),
                      'e2e_ms_mean': statistics.mean(r['e2e_ms'] for r in rows),
                      'kv_positions_final': rows[0]['kv_positions_final'],
                      'output_token_throughput_per_s': 320 / window_s})
    return {'model': 'tiny-random-decoder（随机权重，真实 GPU 计算）',
            'device': torch.cuda.get_device_name(0), 'dtype': 'float32',
            'protocol': '单并发，预热 3 + 测量 10，perf_counter + cuda.synchronize',
            'cases': cases}


def main():
    if not torch.cuda.is_available():
        raise SystemExit('CUDA 不可用，请在真实终端的 CUDA 环境中运行')
    report = {'identity': {'torch': torch.__version__, 'device': torch.cuda.get_device_name(0),
                           'capability': torch.cuda.get_device_capability(0), 'seed': SEED}}
    report['part_a_single_layer'] = part_a_single_layer()
    print('Part A 单层手算前向完成')
    report['part_b_attention'] = part_b_attention()
    print('Part B Attention 对照完成')
    report['part_c_compile'] = part_c_compile()
    print('Part C eager/compile 候选卡完成')
    report['part_d_gpu_baseline'] = part_d_gpu_baseline()
    print('Part D GPU 基线与输入扫描完成')
    os.makedirs('results_gpu', exist_ok=True)
    json.dump(report, open(OUT, 'w'), ensure_ascii=False, indent=1)
    print('saved:', OUT)


if __name__ == '__main__':
    main()
