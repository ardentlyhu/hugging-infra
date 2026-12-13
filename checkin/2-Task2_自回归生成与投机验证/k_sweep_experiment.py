"""Task2 4.2(2) 微实验：草稿长度 K 扫描，检验“接受率高就选大 K”是否成立。

两部分证据：
1. 解析账本：按 issue 成本模型（草稿 2ms/词元、目标验证 15ms、修正 3ms），
   在逐词元接受率 alpha=0.9 下计算不同 K 的期望每词元时间。
2. 真实 CPU 微实验：随机权重教学模型（目标 4L/d256，草稿 1L 共享首层），
   64->32 贪心，K ∈ {1,2,4,8,12,20}，记录接受长度/目标调用/端到端时间，
   并校验投机输出与目标纯贪心逐词元一致。
"""
import json, statistics, sys, time
import torch

sys.path.insert(0, '0-前置任务')
from minimal_cpu_experiment import CONFIG, TinyDecoder
from speculative_experiment import plain_greedy, speculative_greedy

OUT_PATH = '2-Task2_自回归生成与投机验证/results/k_sweep.json'
K_VALUES = [1, 2, 4, 8, 12, 20]
REPEATS = 8


def analytic_ledger(alpha=0.9, draft_ms=2.0, verify_ms=15.0, correction_ms=3.0, baseline_ms=15.0):
    rows = []
    for k in range(1, 21):
        expected_committed = sum(alpha ** power for power in range(k + 1))
        full_accept_prob = alpha ** k
        round_ms = k * draft_ms + verify_ms + correction_ms * (1.0 - full_accept_prob)
        rows.append({
            'k': k,
            'expected_committed_per_round': expected_committed,
            'expected_round_ms': round_ms,
            'expected_ms_per_token': round_ms / expected_committed,
            'speedup_vs_baseline': baseline_ms / (round_ms / expected_committed),
        })
    best = min(rows, key=lambda row: row['expected_ms_per_token'])
    return {'alpha': alpha, 'rows': rows, 'best_k': best['k'],
            'k20_row': rows[19], 'k4_row': rows[3]}


def build_models():
    cfg = CONFIG
    torch.manual_seed(cfg['seed'])
    target = TinyDecoder(cfg).eval()
    aligned_cfg = {**cfg, 'layers': 1}
    torch.manual_seed(cfg['seed'] + 7)
    aligned_draft = TinyDecoder(aligned_cfg).eval()
    aligned_draft.embed.load_state_dict(target.embed.state_dict())
    aligned_draft.pos.load_state_dict(target.pos.state_dict())
    aligned_draft.head.load_state_dict(target.head.state_dict())
    aligned_draft.ln.load_state_dict(target.ln.state_dict())
    aligned_draft.blocks[0].load_state_dict(target.blocks[0].state_dict())
    random_cfg = {**cfg, 'layers': 1, 'd_model': 128, 'heads': 4}
    torch.manual_seed(cfg['seed'] + 11)
    random_draft = TinyDecoder(random_cfg).eval()
    prompt = torch.randint(0, cfg['vocab'], (1, cfg['prompt_len']),
                           generator=torch.Generator().manual_seed(cfg['seed'] + 1))
    return target, aligned_draft, random_draft, prompt


def sweep(target, draft, prompt, label):
    cfg = CONFIG
    entries = []
    for k in K_VALUES:
        for _ in range(2):
            speculative_greedy(target, draft, prompt, cfg['new_tokens'], k)
        rows, mismatch = [], 0
        plain_tokens, _, _ = plain_greedy(target, prompt, cfg['new_tokens'])
        for _ in range(REPEATS):
            row = speculative_greedy(target, draft, prompt, cfg['new_tokens'], k)
            mismatch += int(row['generated'] != plain_tokens)
            rows.append(row)
        entry = {
            'k': k,
            'acceptance_rate_mean': statistics.mean(r['acceptance_rate'] for r in rows),
            'accepted_per_round_mean': statistics.mean(r['accepted'] / r['rounds'] for r in rows),
            'committed_per_round_mean': statistics.mean(cfg['new_tokens'] / r['rounds'] for r in rows),
            'target_calls_mean': statistics.mean(r['target_calls'] for r in rows),
            'draft_calls_mean': statistics.mean(r['draft_calls'] for r in rows),
            'e2e_ms_mean': statistics.mean(r['e2e_ms'] for r in rows),
            'outputs_match_baseline': mismatch == 0,
        }
        entries.append(entry)
    plain_rows = [plain_greedy(target, prompt, cfg['new_tokens'])[2] for _ in range(REPEATS)]
    plain_ms = statistics.mean(plain_rows)
    for entry in entries:
        entry['latency_ratio_vs_plain'] = entry['e2e_ms_mean'] / plain_ms
    best = min(entries, key=lambda item: item['e2e_ms_mean'])
    return {'draft': label, 'plain_e2e_ms_mean': plain_ms, 'rows': entries,
            'best_k_measured': best['k']}


def main():
    torch.set_num_threads(CONFIG['torch_threads'])
    torch.set_grad_enabled(False)
    target, aligned_draft, random_draft, prompt = build_models()
    report = {
        'record_type': 'task2-k-sweep/v1',
        'identity': {
            'target': 'tiny-random-decoder 4L/d256（随机权重教学模型）',
            'aligned_draft': '1L/d256 共享目标首层与嵌入/输出头',
            'random_draft': '1L/d128 独立随机权重',
            'workload': f"{CONFIG['prompt_len']}->{CONFIG['new_tokens']} greedy, CPU, repeats={REPEATS}",
            'torch': torch.__version__,
            'device': 'cpu',
        },
        'analytic_alpha_0.9': analytic_ledger(),
        'measured_aligned': sweep(target, aligned_draft, prompt, 'aligned_draft'),
        'measured_random': sweep(target, random_draft, prompt, 'random_draft'),
    }
    json.dump(report, open(OUT_PATH, 'w'), ensure_ascii=False, indent=1)
    analytic = report['analytic_alpha_0.9']
    print(f"解析账本 alpha=0.9：最优 K={analytic['best_k']}，"
          f"K=4 每词元 {analytic['k4_row']['expected_ms_per_token']:.2f}ms，"
          f"K=20 每词元 {analytic['k20_row']['expected_ms_per_token']:.2f}ms")
    for section in ('measured_aligned', 'measured_random'):
        data = report[section]
        print(f"[{data['draft']}] plain={data['plain_e2e_ms_mean']:.2f}ms best_k={data['best_k_measured']}")
        for row in data['rows']:
            print(f"  K={row['k']:>2} accept={row['acceptance_rate_mean']:.3f} "
                  f"accepted/round={row['accepted_per_round_mean']:.2f} "
                  f"target_calls={row['target_calls_mean']:.1f} "
                  f"e2e={row['e2e_ms_mean']:.2f}ms ratio={row['latency_ratio_vs_plain']:.2f} "
                  f"match={row['outputs_match_baseline']}")
    print('saved:', OUT_PATH)


if __name__ == '__main__':
    main()
