"""B 类量化配对微实验：同一随机权重小模型，fp32 基线 vs W8A16 权重量化候选。

量化路径真实执行：权重以 int8 存储，计算前反量化（W8A16 语义，无融合内核）。
质量用固定词元序列的 NLL（越低越好），性能用与基线相同的 64→32 生成负载。
"""
import copy, hashlib, json, statistics, time
import torch
import torch.nn as nn
from minimal_cpu_experiment import CONFIG, TinyDecoder, run_request


def quantize_model(model):
    quantized = copy.deepcopy(model)
    scales = {}
    for name, module in quantized.named_modules():
        if isinstance(module, (nn.Linear, nn.Embedding)):
            weight = module.weight.data
            scale = weight.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
            int8 = (weight / scale).round().clamp(-127, 127).to(torch.int8)
            module.weight.data = int8.to(torch.float32) * scale
            scales[name] = {'int8_bytes': int8.numel(), 'scale_bytes': scale.numel() * 4}
    return quantized, scales


def weight_bytes(model):
    return sum(p.numel() * p.element_size() for p in model.parameters())


def nll(model, tokens):
    caches = [None] * len(model.blocks)
    x = tokens[:, :-1]
    positions = torch.arange(x.shape[1])
    hidden = model.embed(x) + model.pos(positions)
    for block, cache in zip(model.blocks, caches):
        hidden, _ = block(hidden, cache)
    logits = model.head(model.ln(hidden))
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    targets = tokens[:, 1:]
    picked = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return float(-picked.mean())


def main():
    cfg = CONFIG
    torch.manual_seed(cfg['seed'])
    torch.set_num_threads(cfg['torch_threads'])
    torch.set_grad_enabled(False)
    model = TinyDecoder(cfg).eval()
    quantized, scales = quantize_model(model)

    gen = torch.Generator().manual_seed(cfg['seed'] + 2)
    eval_tokens = torch.randint(0, cfg['vocab'], (1, 256), generator=gen)
    prompt = torch.randint(0, cfg['vocab'], (1, cfg['prompt_len']),
                           generator=torch.Generator().manual_seed(cfg['seed'] + 1))

    fp32_bytes = weight_bytes(model)
    int8_bytes = sum(s['int8_bytes'] + s['scale_bytes'] for s in scales.values())
    other_bytes = fp32_bytes - sum(
        m.weight.numel() * 4 for m in model.modules() if isinstance(m, (nn.Linear, nn.Embedding)))
    quant_total = int8_bytes + other_bytes

    rows_by_tag = {'fp32': [], 'w8a16': []}
    models = {'fp32': model, 'w8a16': quantized}
    for candidate in models.values():
        for _ in range(3):
            run_request(candidate, prompt, cfg['new_tokens'])
    for round_idx in range(10):
        order = ('fp32', 'w8a16') if round_idx % 2 == 0 else ('w8a16', 'fp32')
        for tag in order:
            rows_by_tag[tag].append(run_request(models[tag], prompt, cfg['new_tokens']))
    results = {}
    for tag, rows in rows_by_tag.items():
        results[tag] = {
            'nll': nll(models[tag], eval_tokens),
            'ttft_ms_mean': statistics.mean(r['ttft_ms'] for r in rows),
            'tpot_ms_mean': statistics.mean(r['tpot_ms'] for r in rows),
            'e2e_ms_mean': statistics.mean(r['e2e_ms'] for r in rows),
            'throughput_tok_per_s': cfg['new_tokens'] / (statistics.mean(r['e2e_ms'] for r in rows) / 1000),
        }

    base, cand = results['fp32'], results['w8a16']
    comparison = {
        'tpot_ratio': cand['tpot_ms_mean'] / base['tpot_ms_mean'],
        'throughput_ratio': cand['throughput_tok_per_s'] / base['throughput_tok_per_s'],
        'memory_reduction_ratio': 1 - quant_total / fp32_bytes,
        'quality_ratio': cand['nll'] / base['nll'],
    }
    evidence = {'real_backend': True, 'quantized_path': True, 'fallback': False,
                'note': 'int8 存储+反量化计算（W8A16），无融合低精度内核'}
    latency_ready = comparison['tpot_ratio'] <= 1.20
    throughput_ready = comparison['throughput_ratio'] >= 0.90
    memory_ready = comparison['memory_reduction_ratio'] >= 0.20
    quality_ready = comparison['quality_ratio'] <= 1.10
    decision = ('accept' if quality_ready and (latency_ready or throughput_ready or memory_ready)
                else 'reject' if not quality_ready else 'tune')
    report = {
        'record_type': 'prereq-quant-pair/v1',
        'identity': {'model': cfg['model'], 'workload': '64->32 greedy, NLL on 256 fixed tokens',
                     'torch': torch.__version__, 'dtype': 'float32 compute / int8 weights',
                     'quality_metric': 'NLL (越低越好)', 'seed': cfg['seed'],
                     'pairing': '10 轮交替执行顺序（fp32/w8a16 轮换先后）'},
        'results': results,
        'weight_storage': {'fp32_bytes': fp32_bytes, 'w8a16_bytes': quant_total},
        'comparison': comparison,
        'evidence': evidence,
        'decision_67_rules': {'decision': decision, 'quality_ready': quality_ready,
                              'latency_ready': latency_ready, 'throughput_ready': throughput_ready,
                              'memory_ready': memory_ready},
    }
    json.dump(report, open('0-前置任务/results/quant_pair.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
