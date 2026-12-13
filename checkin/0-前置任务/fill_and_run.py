"""补全两个 CPU 主线 notebook 的 TODO，执行代码单元格并写回输出。"""
import contextlib, io, json, sys, traceback

ROOT = 'hugging-infra/02_PyTorch_Algorithms/'

LIFECYCLE_PATCHES = [
    (
        "            # next_state = ???  # 当前状态接收当前事件后的唯一下一状态；非法组合保持为 None。\n"
        "            raise NotImplementedError('TODO 1: 请推进合法请求状态')",
        "            next_state = TRANSITIONS.get(state, {}).get(event)",
    ),
    (
        "    # token_gaps = ???  # 相邻输出词元的时间差列表；单位与输入时间戳一致。\n"
        "    # tpot = ???  # 间隔均值；没有有效间隔时保持 None。\n"
        "    raise NotImplementedError('TODO 2: 请计算相邻词元间隔')",
        "    token_gaps = [later - earlier for earlier, later in zip(token_times, token_times[1:])]\n"
        "    tpot = mean(token_gaps) if token_gaps else None",
    ),
    (
        "    # explained_ms = ???  # 可解释阶段的总时长；必须为正。\n"
        "    # phase_shares = ???  # 阶段名到占比的映射；占比总和应为 1。\n"
        "    # dominant_stage = ???  # 占比最大的阶段名。\n"
        "    # dominant_share = ???  # 主导阶段对应的占比，用于和阈值比较。\n"
        "    raise NotImplementedError('TODO 3: 请按阶段占比归因请求')",
        "    explained_ms = sum(available.values())\n"
        "    if explained_ms <= 0:\n"
        "        raise ValueError('可解释阶段总时长必须为正')\n"
        "    phase_shares = {name: value / explained_ms for name, value in available.items()}\n"
        "    dominant_stage = max(phase_shares, key=phase_shares.get)\n"
        "    dominant_share = phase_shares[dominant_stage]",
    ),
    (
        "    # completed_count = ???  # 正常完成的请求数。\n"
        "    # ttft_values = ???  # 所有非空 TTFT；不得用 0 代替缺失值。\n"
        "    raise NotImplementedError('TODO 4: 请固定工作负载统计分母')",
        "    completed_count = sum(1 for report, _ in request_results if report['status'] == 'completed')\n"
        "    ttft_values = [metrics['ttft'] for _, metrics in request_results if metrics['ttft'] is not None]",
    ),
]

BASELINE_PATCHES = [
    (
        "    # identity_ok = ???  # 身份是否同时满足完整性和一致性；布尔值。\n"
        '    raise NotImplementedError("请完成 TODO 1")',
        "    identity_ok = not missing and not mismatches",
    ),
    (
        "    # time_order_ok = ???  # 四个客户端时刻是否按发生顺序排列；布尔值。\n"
        "    # token_count_ok = ???  # 输出词元数是否为允许范围内的整数；布尔值。\n"
        "    # stop_ok = ???  # 自然停止或达到声明长度上限是否成立；布尔值。\n"
        '    raise NotImplementedError("请完成 TODO 2")',
        "    time_order_ok = 0 <= submitted <= first <= last <= completed\n"
        "    token_count_ok = integer_count and 1 <= tokens <= max_tokens\n"
        '    stop_ok = reason == "stop" or (reason == "length" and tokens == max_tokens)',
    ),
    (
        "    # counts_ok = ???  # 实际请求数及成功、失败计数是否与本轮声明一致；布尔值。\n"
        "    # tokens_ok = ???  # 实际成功输出词元总数是否与汇总一致；布尔值。\n"
        "    # throughput_ok = ???  # 窗口覆盖请求且声明吞吐符合已给定舍入容差；布尔值。\n"
        '    raise NotImplementedError("请完成 TODO 3")',
        "    counts_ok = (len(rows) == expected_requests\n"
        '                 and metrics.get("successful_requests") == len(successful)\n'
        '                 and metrics.get("failed_requests") == failed_count)\n'
        '    tokens_ok = total_tokens is not None and metrics.get("output_tokens") == total_tokens\n'
        "    throughput_ok = (finite_rate and window_covers_records and expected_rate is not None\n"
        "                     and math.isclose(throughput, expected_rate,\n"
        "                                      rel_tol=relative_tolerance, abs_tol=absolute_tolerance))",
    ),
    (
        "    # must_reject = ???  # 当前证据是否存在必须优先拒绝的硬失败；布尔值。\n"
        "    # can_reference = ???  # 当前证据是否已排除硬失败并补齐缺失；布尔值。\n"
        '    raise NotImplementedError("请完成 TODO 4")',
        "    must_reject = bool(failures)\n"
        "    can_reference = not failures and not missing",
    ),
]


def patch_cell(cell, patches):
    src = ''.join(cell['source'])
    for old, new in patches:
        if old not in src:
            raise SystemExit(f'未找到待替换片段：{old[:60]}...')
        src = src.replace(old, new)
    cell['source'] = src.splitlines(keepends=True)


def run_notebook(path, skeleton_idx, test_idx, patches):
    nb = json.load(open(path))
    patch_cell(nb['cells'][skeleton_idx], patches)
    ns = {'__name__': '__main__'}
    executed = []
    for idx, cell in enumerate(nb['cells']):
        if cell['cell_type'] != 'code' or idx > test_idx:
            continue
        src = ''.join(cell['source'])
        buf = io.StringIO()
        cell['outputs'] = []
        cell['execution_count'] = idx
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(src, f'{path}#cell{idx}', 'exec'), ns)
            out = buf.getvalue()
            if out:
                cell['outputs'].append({'output_type': 'stream', 'name': 'stdout', 'text': out.splitlines(keepends=True)})
            print(f'[{path.split("/")[-1]}] cell {idx} OK' + (f' :: {out.strip()}' if out.strip() else ''))
        except Exception:
            err = traceback.format_exc()
            cell['outputs'].append({'output_type': 'error', 'ename': 'Error', 'evalue': err, 'traceback': err.splitlines()})
            json.dump(nb, open(path, 'w'), ensure_ascii=False, indent=1)
            raise SystemExit(f'cell {idx} 执行失败：\n{err}')
        executed.append(idx)
    json.dump(nb, open(path, 'w'), ensure_ascii=False, indent=1)
    print(f'已写回 {path}，执行单元格 {executed}')


run_notebook(ROOT + 'INF-REQUEST-LIFECYCLE_Inference_Request_Lifecycle.ipynb', 7, 9, LIFECYCLE_PATCHES)
run_notebook(ROOT + '66_Inference_Performance_Comparison.ipynb', 7, 9, BASELINE_PATCHES)
