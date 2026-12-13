"""补全 20 与 INF-EXECUTION-DISPATCH 的 Step4 TODO，执行 CPU 测试并写回输出。"""
import contextlib, io, json, traceback

ROOT = 'hugging-infra/02_PyTorch_Algorithms/'

FLASH_PATCHES = [
    (
        "    # m = ???  # 每行最大值基准；形状 [seq_len, 1]，初始值为负无穷。\n"
        "    # l = ???  # 每行指数和；形状 [seq_len, 1]，初始值为零。\n"
        '    raise NotImplementedError("TODO 1：请初始化 m 与 l")',
        "    m = torch.full((seq_len, 1), -float('inf'), device=q.device, dtype=q.dtype)\n"
        "    l = torch.zeros((seq_len, 1), device=q.device, dtype=q.dtype)",
    ),
    (
        "            # scores = ???  # 当前 Q/K 分块的局部分数；形状 [Q 分块长度, K 分块长度]。\n"
        "            if causal:\n"
        "                query_pos = torch.arange(i, i + q_block.shape[0], device=q.device)[:, None]\n"
        "                key_pos = torch.arange(j, j + k_block.shape[0], device=q.device)[None, :]\n"
        "                # future_mask = ???  # K 的全局位置晚于 Q 时为真。\n"
        "                scores = scores.masked_fill(future_mask, -float('inf'))\n"
        '            raise NotImplementedError("TODO 2：请计算 scores 与 future_mask")',
        "            scores = q_block @ k_block.transpose(-2, -1)\n"
        "            if causal:\n"
        "                query_pos = torch.arange(i, i + q_block.shape[0], device=q.device)[:, None]\n"
        "                key_pos = torch.arange(j, j + k_block.shape[0], device=q.device)[None, :]\n"
        "                future_mask = key_pos > query_pos\n"
        "                scores = scores.masked_fill(future_mask, -float('inf'))",
    ),
    (
        "            # tile_max = ???  # 当前分块逐行最大值；保留列维。\n"
        "            # new_max = ???  # 历史与当前分块共享的新最大值基准。\n"
        "            # history_scale = ???  # 历史状态迁移到新基准的缩放因子。\n"
        "            # tile_weights = ???  # 当前分块相对新基准的指数权重。\n"
        '            raise NotImplementedError("TODO 3：请完成最大值基准与指数权重的重标定")',
        "            tile_max = scores.max(dim=-1, keepdim=True).values\n"
        "            new_max = torch.maximum(m_i, tile_max)\n"
        "            safe_max = torch.where(new_max == -float('inf'), torch.zeros_like(new_max), new_max)\n"
        "            history_scale = torch.exp(m_i - safe_max)\n"
        "            tile_weights = torch.exp(scores - safe_max)",
    ),
    (
        "            # new_l = ???  # 同一最大值基准下的历史与当前指数和。\n"
        "            # out_i = ???  # 使用同一归一化比例合并历史与当前输出。\n"
        '            raise NotImplementedError("TODO 4：请更新指数和与归一化输出")',
        "            new_l = l_i * history_scale + tile_weights.sum(dim=-1, keepdim=True)\n"
        "            out_i = (out_i * l_i * history_scale + tile_weights @ v_block) / new_l",
    ),
]

DISPATCH_PATCHES = [
    (
        "    # ordered_patterns = ???  # 按模式长度降序排列的 (ops, name) 列表。\n"
        '    raise NotImplementedError("请完成 TODO 1：ordered_patterns")',
        "    ordered_patterns = sorted(FUSION_PATTERNS.items(), key=lambda item: len(item[0]), reverse=True)",
    ),
    (
        "    # pattern_supported = ???  # 候选模式是否在后端支持集合中。\n"
        "    # dtype_supported = ???  # 工作负载 dtype 是否受支持。\n"
        "    # device_supported = ???  # 工作负载设备是否受支持。\n"
        "    # sequence_supported = ???  # 序列长度是否未超过后端上限。\n"
        "    # dynamic_shape_supported = ???  # 静态 shape 始终通过；动态 shape 需后端显式支持。\n"
        "\n"
        '    raise NotImplementedError("请完成 TODO 2：五类能力判断")',
        "    pattern_supported = candidate['pattern'] in backend.get('patterns', [])\n"
        "    dtype_supported = workload.get('dtype') in backend.get('dtypes', [])\n"
        "    device_supported = workload.get('device') in backend.get('devices', [])\n"
        "    sequence_supported = workload.get('seq_len', 0) <= backend.get('max_seq_len', 0)\n"
        "    dynamic_shape_supported = (not workload.get('dynamic_shape', False)\n"
        "                               or backend.get('supports_dynamic_shape', False))",
    ),
    (
        "    # selected = ???  # 能力报告中第一个 supported 项；不存在时为 None。\n"
        '    raise NotImplementedError("请完成 TODO 3：selected")',
        "    selected = next((report for report in capability_reports if report['supported']), None)",
    ),
]


def run_notebook(path, skeleton_idx, test_idx, patches):
    nb = json.load(open(path))
    src = ''.join(nb['cells'][skeleton_idx]['source'])
    for old, new in patches:
        if old not in src:
            raise SystemExit(f'未找到待替换片段：{old[:60]}...')
        src = src.replace(old, new)
    nb['cells'][skeleton_idx]['source'] = src.splitlines(keepends=True)
    ns = {'__name__': '__main__'}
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
            print(f'[{path.split("/")[-1]}] cell {idx} OK' + (f' :: {out.strip()}' if out.strip() else ''))
        except Exception:
            err = traceback.format_exc()
            cell['outputs'].append({'output_type': 'error', 'ename': 'Error',
                                    'evalue': err, 'traceback': err.splitlines()})
            json.dump(nb, open(path, 'w'), ensure_ascii=False, indent=1)
            raise SystemExit(f'cell {idx} 执行失败：\n{err}')
    json.dump(nb, open(path, 'w'), ensure_ascii=False, indent=1)
    print(f'已写回 {path}')


run_notebook(ROOT + '20_FlashAttention_Sim.ipynb', 7, 9, FLASH_PATCHES)
run_notebook(ROOT + 'INF-EXECUTION-DISPATCH_Inference_Fusion_and_Backend_Dispatch.ipynb',
             7, 9, DISPATCH_PATCHES)
