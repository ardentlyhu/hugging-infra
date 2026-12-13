"""B 类投机解码微实验：小草稿模型 + 目标模型贪心验证（连续接受前缀）。

目标/草稿均为随机权重教学模型；验证输出必须与目标模型纯贪心解码完全一致。
记录接受率、目标/草稿前向次数与端到端时间，诚实报告加速或回退。
"""
import json, statistics, time
import torch
from minimal_cpu_experiment import CONFIG, TinyDecoder


def truncate_caches(caches, length):
    return [(key[:, :, :length], value[:, :, :length]) if key is not None else None
            for key, value in caches]


def plain_greedy(model, prompt, new_tokens):
    caches = [None] * len(model.blocks)
    start = time.perf_counter_ns()
    logits, caches = model(prompt, caches, 0)
    token = int(logits.argmax(-1).item())
    generated = [token]
    target_calls = 1
    for step in range(1, new_tokens):
        logits, caches = model(torch.tensor([[token]]), caches, prompt.shape[1] + step - 1)
        token = int(logits.argmax(-1).item())
        generated.append(token)
        target_calls += 1
    return generated, target_calls, (time.perf_counter_ns() - start) / 1e6


def speculative_greedy(target, draft, prompt, new_tokens, k):
    target_caches = [None] * len(target.blocks)
    draft_caches = [None] * len(draft.blocks)
    start = time.perf_counter_ns()
    logits, target_caches = target(prompt, target_caches, 0)
    _, draft_caches = draft(prompt, draft_caches, 0)
    next_token = int(logits.argmax(-1).item())
    generated = [next_token]
    cache_len = prompt.shape[1]
    target_calls, draft_calls = 1, 1
    proposed_total, accepted_total, rounds = 0, 0, 0
    while len(generated) < new_tokens:
        remaining = new_tokens - len(generated)
        budget = min(k, remaining)
        draft_tokens = []
        current = torch.tensor([[next_token]])
        for index in range(budget):
            draft_logits, draft_caches = draft(current, draft_caches, cache_len + index)
            draft_calls += 1
            proposal = int(draft_logits.argmax(-1).item())
            draft_tokens.append(proposal)
            current = torch.tensor([[proposal]])
        verify_input = torch.tensor([[next_token] + draft_tokens])
        verify_logits, target_caches = target(verify_input, target_caches, cache_len, all_positions=True)
        target_calls += 1
        target_choices = verify_logits[0].argmax(-1).tolist()
        accepted = 0
        for index, proposal in enumerate(draft_tokens):
            if proposal == target_choices[index]:
                accepted += 1
            else:
                break
        commit_tokens = (draft_tokens[:accepted] + [target_choices[accepted]])[:remaining]
        generated.extend(commit_tokens)
        next_token = generated[-1]
        cache_len += len(commit_tokens)
        proposed_total += len(draft_tokens)
        accepted_total += accepted
        rounds += 1
        if len(generated) >= new_tokens:
            break
        target_caches = truncate_caches(target_caches, cache_len)
        draft_caches = truncate_caches(draft_caches, cache_len)
        if accepted == budget:
            catch_up = torch.tensor([[draft_tokens[-1]]])
            _, draft_caches = draft(catch_up, draft_caches, cache_len - 1)
            draft_calls += 1
    return {
        'generated': generated, 'target_calls': target_calls, 'draft_calls': draft_calls,
        'rounds': rounds, 'proposed': proposed_total, 'accepted': accepted_total,
        'acceptance_rate': accepted_total / proposed_total if proposed_total else None,
        'e2e_ms': (time.perf_counter_ns() - start) / 1e6,
    }


def main():
    cfg = CONFIG
    torch.manual_seed(cfg['seed'])
    torch.set_num_threads(cfg['torch_threads'])
    torch.set_grad_enabled(False)
    target = TinyDecoder(cfg).eval()
    draft_cfg = {**cfg, 'layers': 1, 'd_model': 128, 'heads': 4}
    torch.manual_seed(cfg['seed'] + 7)
    random_draft = TinyDecoder(draft_cfg).eval()
    aligned_cfg = {**cfg, 'layers': 1}
    aligned_draft = TinyDecoder(aligned_cfg).eval()
    aligned_draft.embed.load_state_dict(target.embed.state_dict())
    aligned_draft.pos.load_state_dict(target.pos.state_dict())
    aligned_draft.head.load_state_dict(target.head.state_dict())
    aligned_draft.ln.load_state_dict(target.ln.state_dict())
    aligned_draft.blocks[0].load_state_dict(target.blocks[0].state_dict())
    prompt = torch.randint(0, cfg['vocab'], (1, cfg['prompt_len']),
                           generator=torch.Generator().manual_seed(cfg['seed'] + 1))

    drafts = {'random_draft': random_draft, 'aligned_draft': aligned_draft}
    for _ in range(3):
        plain_greedy(target, prompt, cfg['new_tokens'])
        for draft in drafts.values():
            speculative_greedy(target, draft, prompt, cfg['new_tokens'], 4)

    plain_rows = []
    spec_rows_by_draft = {name: [] for name in drafts}
    mismatch = 0
    for _ in range(10):
        plain_tokens, plain_calls, plain_ms = plain_greedy(target, prompt, cfg['new_tokens'])
        plain_rows.append({'e2e_ms': plain_ms, 'target_calls': plain_calls})
        for name, draft in drafts.items():
            spec = speculative_greedy(target, draft, prompt, cfg['new_tokens'], 4)
            mismatch += int(spec['generated'] != plain_tokens)
            spec_rows_by_draft[name].append(spec)

    report = {
        'record_type': 'prereq-speculative/v1',
        'identity': {
            'target': 'tiny-random-decoder 4L/d256',
            'drafts': {'random_draft': '1L/d128 独立随机权重', 'aligned_draft': '1L/d256 共享目标首层与嵌入/输出头'},
            'workload': '64->32 greedy, k=4', 'torch': torch.__version__,
            'note': '随机权重教学模型；贪心验证保证与目标纯贪心输出一致',
        },
        'outputs_match_baseline': mismatch == 0,
        'mismatch_runs': mismatch,
        'plain': {
            'e2e_ms_mean': statistics.mean(r['e2e_ms'] for r in plain_rows),
            'target_calls_mean': statistics.mean(r['target_calls'] for r in plain_rows),
        },
        'speculative': {},
    }
    for name, spec_rows in spec_rows_by_draft.items():
        entry = {
            'e2e_ms_mean': statistics.mean(r['e2e_ms'] for r in spec_rows),
            'target_calls_mean': statistics.mean(r['target_calls'] for r in spec_rows),
            'draft_calls_mean': statistics.mean(r['draft_calls'] for r in spec_rows),
            'acceptance_rate_mean': statistics.mean(r['acceptance_rate'] for r in spec_rows),
            'tokens_per_target_call_mean': cfg['new_tokens'] / statistics.mean(r['target_calls'] for r in spec_rows),
        }
        entry['latency_ratio_vs_plain'] = entry['e2e_ms_mean'] / report['plain']['e2e_ms_mean']
        report['speculative'][name] = entry
    json.dump(report, open('0-前置任务/results/speculative.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
