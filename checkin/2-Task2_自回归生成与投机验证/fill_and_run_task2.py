"""补全 21 解码策略与 23 投机解码的 Step4 TODO，执行 CPU 测试并写回输出。

同时重跑已补全的 INF-PROPOSAL（动态候选预算）测试 cell，刷新执行输出。
"""
import contextlib, io, json, traceback

ROOT = 'hugging-infra/02_PyTorch_Algorithms/'
LOG_PATH = '2-Task2_自回归生成与投机验证/results/notebook_tests.txt'
LOG_LINES = []

DECODING_PATCHES = [
    (
        "    # temperature_is_valid = ???  # temperature 是有限正数时为 True。\n"
        "    # scaled_logits = ???  # 保持形状、数据类型、设备和排序的缩放结果。\n"
        '    raise NotImplementedError("TODO 1：请校验温度并缩放")',
        "    temperature_is_valid = torch.isfinite(torch.tensor(temperature)).item() and temperature > 0\n"
        "    scaled_logits = logits / temperature",
    ),
    (
        "    # kth_values = ???  # 每个样本的第 K 大阈值，保留最后一维。\n"
        "    # filtered_logits = ???  # 小于阈值的位置设为负无穷。\n"
        '    raise NotImplementedError("TODO 2：请实现 Top-K 过滤")',
        '    kth_values = torch.topk(logits, top_k, dim=-1).values[..., -1:]\n'
        '    filtered_logits = torch.where(logits < kth_values, torch.full_like(logits, float("-inf")), logits)',
    ),
    (
        "    # shifted_mask = ???  # remove_mask 右移一位后的边界保留掩码。\n"
        "    # restored_logits = ???  # 屏蔽候选后恢复到原词表顺序的结果。\n"
        '    raise NotImplementedError("TODO 3：请实现 Top-p 边界过滤")\n'
        "    remove_mask[..., 1:] = shifted_mask\n"
        "    remove_mask[..., 0] = False\n"
        '    sorted_logits[remove_mask] = float("-inf")\n'
        "    return restored_logits",
        "    shifted_mask = remove_mask[..., :-1].clone()\n"
        "    remove_mask[..., 1:] = shifted_mask\n"
        "    remove_mask[..., 0] = False\n"
        '    sorted_logits[remove_mask] = float("-inf")\n'
        "    restored_logits = torch.zeros_like(logits).scatter_(-1, sorted_indices, sorted_logits)\n"
        "    return restored_logits",
    ),
]

SPEC_PATCHES = [
    (
        "    # alpha = ???  # 当前候选的接受概率\n"
        "    # ==========================================\n"
        "    raise NotImplementedError('TODO 1：请计算接受概率')",
        "    # ==========================================\n"
        "    target_value, draft_value = float(target_prob), float(draft_prob)\n"
        "    if draft_value == 0.0:\n"
        "        alpha = 1.0 if target_value > 0.0 else 0.0\n"
        "    else:\n"
        "        alpha = min(1.0, target_value / draft_value)\n"
        "    return alpha",
    ),
    (
        "    # residual = ???  # 未归一化的正概率差\n"
        "    # residual_mass = ???  # residual 的总概率质量\n"
        "    # ==========================================\n"
        "    raise NotImplementedError('TODO 2：请构造 residual 分布')",
        "    # ==========================================\n"
        "    residual = torch.clamp(target_row - draft_row, min=0)\n"
        "    residual_mass = residual.sum()\n"
        "    if residual_mass <= 0:\n"
        "        raise ValueError('residual 概率质量必须大于 0')\n"
        "    return residual / residual_mass",
    ),
    (
        "        # accepted = ???  # 当前候选的布尔接受状态\n"
        "        # ==========================================\n"
        "        raise NotImplementedError('TODO 3：请判断当前候选是否接受')",
        "        # ==========================================\n"
        "        accepted = random_draw < alpha",
    ),
    (
        "    # bonus = ???  # 追加 token 的整数 ID\n"
        "    # ==========================================\n"
        "    raise NotImplementedError('TODO 4：请采样全部接受后的追加 token')",
        "    # ==========================================\n"
        "    bonus = torch.multinomial(target_probs[K], 1, generator=generator).item()",
    ),
]


def run_notebook(path, skeleton_idx, test_idx, patches):
    nb = json.load(open(path))
    src = ''.join(nb['cells'][skeleton_idx]['source'])
    for old, new in patches:
        if old in src:
            src = src.replace(old, new)
        elif new not in src:
            raise SystemExit(f'未找到待替换片段：{old[:60]}...')
    nb['cells'][skeleton_idx]['source'] = src.splitlines(keepends=True)
    ns = {'__name__': '__main__'}
    name = path.split('/')[-1]
    LOG_LINES.append(f'===== {name} =====')
    for idx, cell in enumerate(nb['cells']):
        if cell['cell_type'] != 'code' or idx > test_idx:
            continue
        code = ''.join(cell['source'])
        buf = io.StringIO()
        cell['outputs'] = []
        cell['execution_count'] = idx
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(code, f'{path}#cell{idx}', 'exec'), ns)
            out = buf.getvalue()
            if out:
                cell['outputs'].append({'output_type': 'stream', 'name': 'stdout',
                                       'text': out.splitlines(keepends=True)})
            line = f'[{name}] cell {idx} OK' + (f' :: {out.strip()}' if out.strip() else '')
            print(line)
            LOG_LINES.append(line)
        except Exception:
            err = traceback.format_exc()
            cell['outputs'].append({'output_type': 'error', 'ename': 'Error',
                                    'evalue': err, 'traceback': err.splitlines()})
            json.dump(nb, open(path, 'w'), ensure_ascii=False, indent=1)
            raise SystemExit(f'cell {idx} 执行失败：\n{err}')
    json.dump(nb, open(path, 'w'), ensure_ascii=False, indent=1)
    print(f'已写回 {path}')


run_notebook(ROOT + '21_Decoding_Strategies.ipynb', 7, 9, DECODING_PATCHES)
run_notebook(ROOT + '23_Speculative_Decoding.ipynb', 7, 9, SPEC_PATCHES)
run_notebook(ROOT + 'INF-PROPOSAL_Dynamic_Proposal_and_Verification_Budget.ipynb', 7, 9, [])

with open(LOG_PATH, 'w') as log_file:
    log_file.write('\n'.join(LOG_LINES) + '\n')
print('saved:', LOG_PATH)
