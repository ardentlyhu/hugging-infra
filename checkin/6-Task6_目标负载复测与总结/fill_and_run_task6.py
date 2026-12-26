"""Task6：补全 2 个 CPU 机制 notebook 的 TODO 并逐 cell 执行；26 决策框架无 TODO，只真实执行留证。

用法：/home/hu/infra/codex_infra/envs/infra/bin/python checkin/6-Task6_目标负载复测与总结/fill_and_run_task6.py
只改骨架 cell 的 TODO 空缺（??? 注释与 raise NotImplementedError 换成实现）；
参考实现 cell、测试 cell、markdown 一律不动；26 的 source 完全不动。
任一 cell 报错立即停止，保留 traceback 并写回当前状态。
Step5：PAR-REPLICA 只执行默认 dry_run 的 CPU 安全段（cell16/18/21）；
81 的 Step5（cell18-26）默认关闭、需多卡与真实 backend，全部不执行。
"""
import ast, contextlib, io, json, os, sys, traceback

REPO = '/home/hu/infra/codex_infra/hugging-infra'
TASK = REPO + '/checkin/6-Task6_目标负载复测与总结/'
RESULTS = TASK + 'results/'

# ---- PAR-REPLICA：局部性门槛、时间线推进、服务指标 ----
PAR_REPLICA_PATCHES = [
    (
        '    # TODO 1（局部性门槛）：保留等待不超过最短队列 + slack 的候选，并按 session、prefix 顺序选择。\n'
        '    # eligible_candidates = ???\n'
        '    # selected_replica, route_reason = ???\n'
        '    raise NotImplementedError',
        '    eligible_candidates = [\n'
        '        (index, reason) for index, reason in locality_candidates\n'
        '        if waits[index] <= waits[queue_choice] + locality_slack_ms\n'
        '    ]\n'
        '    if eligible_candidates:\n'
        '        selected_replica, route_reason = eligible_candidates[0]\n'
        '        return selected_replica, route_reason\n'
        '    return queue_choice, \'queue_fallback\'',
    ),
    (
        '        # TODO 2（时间线推进）：计算开始时间、缓存命中和有效服务时间。\n'
        '        # start_ms = ???\n'
        '        # cache_hit = ???\n'
        '        # effective_service_ms = ???\n',
        '        start_ms = max(arrival_ms, replica[\'available_at_ms\'])\n'
        '        prefix_key = request.get(\'prefix_key\')\n'
        '        cache_hit = prefix_key is not None and prefix_key in replica[\'cached_prefixes\']\n'
        '        effective_service_ms = float(request[\'service_ms\']) * (1.0 - cache_hit_speedup if cache_hit else 1.0)\n',
    ),
    (
        '    # TODO 3（服务指标）：计算 P95、吞吐与副本负载偏斜。\n'
        '    # p95_queue_wait_ms = ???\n'
        '    # throughput_requests_per_s = ???\n'
        '    # load_skew_ratio = ???\n',
        '    p95_queue_wait_ms = nearest_rank(0.95)\n'
        '    throughput_requests_per_s = len(records) * 1000.0 / window_ms\n'
        '    load_skew_ratio = (max(counts) - min(counts)) / mean_count\n',
    ),
]

# ---- 81：阶段成本估算、least-loaded 路由模拟、迁移决策 ----
DISTRIBUTED_PATCHES = [
    (
        '    # TODO 1：分开计算预填充、逐 Token 生成、模型内部通信与可选 KV 交接代价。\n'
        '    raise NotImplementedError("请先完成 TODO 代码！")',
        '    prompt_tokens = int(request[\'prompt_tokens\'])\n'
        '    generate_tokens = int(request[\'generate_tokens\'])\n'
        '    prefill_ms = prompt_tokens * config[\'prefill_ms_per_token\']\n'
        '    decode_ms = generate_tokens * config[\'decode_ms_per_token\']\n'
        '    tp_degree = int(config.get(\'tp_degree\', 1))\n'
        '    pp_stages = int(config.get(\'pp_stages\', 1))\n'
        '    # 题目假设：comm_ms_per_token 是输入每 128 词元、生成每 64 词元的归一化成本项；\n'
        '    # 模型内部通信只在 TP>1 时出现，按 (tp_degree-1) 线性放大。\n'
        '    comm_ms = config[\'comm_ms_per_token\'] * (prompt_tokens / 128.0 + generate_tokens / 64.0) * max(0, tp_degree - 1)\n'
        '    pipeline_ms = config.get(\'pipeline_penalty_ms\', 0.0) * max(0, pp_stages - 1)\n'
        '    serving_mode = config.get(\'serving_mode\', \'replicated\')\n'
        '    if serving_mode == \'pd_disaggregated\':\n'
        '        handoff_bytes = prompt_tokens * int(config.get(\'kv_bytes_per_token\', 0))\n'
        '        handoff_ms = config.get(\'handoff_base_ms\', 0.0) + handoff_bytes / config[\'handoff_bytes_per_ms\']\n'
        '    else:\n'
        '        handoff_bytes = 0\n'
        '        handoff_ms = 0.0\n'
        '    total_ms = prefill_ms + decode_ms + comm_ms + pipeline_ms + handoff_ms\n'
        '    return {\n'
        '        \'prefill_ms\': prefill_ms, \'decode_ms\': decode_ms, \'comm_ms\': comm_ms,\n'
        '        \'pipeline_ms\': pipeline_ms, \'handoff_bytes\': handoff_bytes, \'handoff_ms\': handoff_ms,\n'
        '        \'total_ms\': total_ms,\n'
        '    }',
    ),
    (
        '    # TODO 2：按最低当前负载分配请求，并保留分配、队列、通信、交接和完成时间证据。\n'
        '    raise NotImplementedError("请先完成 TODO 代码！")',
        '    costs = [estimate_request_cost(request, config) for request in requests]\n'
        '    loads = [0.0] * num_replicas\n'
        '    assignments, queue_waits, finish_times = [], [], []\n'
        '    for cost in costs:\n'
        '        replica_id = min(range(num_replicas), key=lambda index: (loads[index], index))\n'
        '        assignments.append(replica_id)\n'
        '        queue_waits.append(loads[replica_id])\n'
        '        loads[replica_id] += cost[\'total_ms\']\n'
        '        finish_times.append(loads[replica_id])\n'
        '    single_replica_time_ms = sum(cost[\'total_ms\'] for cost in costs)\n'
        '    makespan_ms = max(loads)\n'
        '    mean_load = sum(loads) / num_replicas\n'
        '    return {\n'
        '        \'routing_strategy\': \'least_loaded\',\n'
        '        \'serving_mode\': config.get(\'serving_mode\', \'replicated\'),\n'
        '        \'assignments\': assignments,\n'
        '        \'replica_loads_ms\': loads,\n'
        '        \'queue_wait_ms\': queue_waits,\n'
        '        \'finish_times_ms\': finish_times,\n'
        '        \'single_replica_time_ms\': single_replica_time_ms,\n'
        '        \'makespan_ms\': makespan_ms,\n'
        '        \'throughput_req_per_ms\': len(requests) / makespan_ms if makespan_ms > 0 else 0.0,\n'
        '        \'imbalance_ratio\': (max(loads) - min(loads)) / mean_load if mean_load > 0 else 0.0,\n'
        '        \'comm_cost_ms\': sum(cost[\'comm_ms\'] for cost in costs),\n'
        '        \'handoff_total_bytes\': sum(cost[\'handoff_bytes\'] for cost in costs),\n'
        '        \'handoff_total_ms\': sum(cost[\'handoff_ms\'] for cost in costs),\n'
        '    }',
    ),
    (
        '    # TODO 3：候选只有在完成时间改善且负载、通信风险可控时，才能进入真实多卡复测。\n'
        '    raise NotImplementedError("请先完成 TODO 代码！")',
        '    baseline_ms = baseline[\'single_replica_time_ms\']\n'
        '    makespan_ms = candidate[\'makespan_ms\']\n'
        '    speedup = baseline_ms / makespan_ms if makespan_ms > 0 else float(\'inf\')\n'
        '    comm_ratio = candidate.get(\'comm_cost_ms\', 0.0) / makespan_ms if makespan_ms > 0 else float(\'inf\')\n'
        '    imbalance_ratio = candidate.get(\'imbalance_ratio\', 0.0)\n'
        '    reasons = []\n'
        '    if imbalance_ratio > max_imbalance_ratio:\n'
        '        reasons.append(f\'imbalance_ratio {imbalance_ratio:.4f} exceeds limit {max_imbalance_ratio}\')\n'
        '    if comm_ratio > max_comm_ratio:\n'
        '        reasons.append(f\'comm_ratio {comm_ratio:.4f} exceeds limit {max_comm_ratio}\')\n'
        '    if makespan_ms >= baseline_ms:\n'
        '        reasons.insert(0, \'no makespan improvement over single replica\')\n'
        '        decision, next_action = \'reject\', \'keep_single_replica_baseline\'\n'
        '    elif reasons:\n'
        '        decision, next_action = \'tune\', \'tune_routing_or_parallelism_then_recheck\'\n'
        '    else:\n'
        '        decision, next_action = \'ready_for_gpu\', \'promote_to_real_cluster_check\'\n'
        '    return {\n'
        '        \'decision\': decision, \'next_action\': next_action,\n'
        '        \'speedup_vs_single_replica\': speedup, \'comm_ratio\': comm_ratio,\n'
        '        \'imbalance_ratio\': imbalance_ratio, \'reasons\': reasons,\n'
        '    }',
    ),
]

NOTEBOOKS = [
    dict(filename='02_PyTorch_Algorithms/PAR-REPLICA_Serving_Replica_Routing.ipynb',
         skeleton=8, test=10, patches=PAR_REPLICA_PATCHES,
         log='task6_par_replica_tests.txt', extra=(16, 18, 21),
         boundary='[边界] cell13 参考实现区未执行未改动；Step5 按默认 dry_run 执行 cell16/18/21：cell16 仅打印配置，cell18 走 dry_run 分支未启动 torchrun/GPU，cell21 只读检查结果 JSON（不存在则打印提示）；RUN_MODE 保持 dry_run，real_gpu 段未执行，未向仓库写任何 JSON，未下载模型。'),
    dict(filename='02_PyTorch_Algorithms/81_Distributed_Inference_Project.ipynb',
         skeleton=10, test=12, patches=DISTRIBUTED_PATCHES,
         log='task6_distributed_tests.txt', extra=(),
         boundary='[边界] cell15 参考实现区未执行未改动；Step5（cell18-26）全部保持默认不执行：RUN_GPU_EXPERIMENT=False、G0/G1/G2 命令为空，需多卡环境与真实 vLLM/SGLang backend；未启动服务、未下载模型、未向仓库写任何 JSON。'),
    dict(filename='01_Hardware_Math_and_Systems/26_Parallel_Strategy_Decision_Framework.ipynb',
         skeleton=None, test=13, patches=[],
         log='task6_decision_framework_tests.txt', extra=(),
         boundary='[边界] 本 notebook 无 TODO：cell4/7/10/13 为已实现的练习函数与断言，source 逐字未改，仅逐 cell CPU 真实执行并写回输出，全部断言通过；无 GPU、无下载、不写 JSON。'),
]


def exec_cell(code, name, ns):
    """执行一个 cell；若末尾是表达式，返回其值（模拟 Jupyter 的 execute_result）。"""
    tree = ast.parse(code)
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        body = ast.Module(body=tree.body[:-1], type_ignores=[])
        exec(compile(body, name, 'exec'), ns)
        tail = ast.Expression(body=tree.body[-1].value)
        return eval(compile(tail, name, 'eval'), ns)
    exec(compile(tree, name, 'exec'), ns)
    return None


def apply_patches(src, patches, filename):
    for old, new in patches:
        count = src.count(old)
        if count == 1:
            src = src.replace(old, new)
        elif count == 0 and new in src:
            pass  # 已补全，幂等重跑
        else:
            raise SystemExit(f'{filename}: 待替换片段匹配 {count} 次（应为 1）：{old[:60]}...')
    return src


def check_only():
    for spec in NOTEBOOKS:
        nb = json.load(open(REPO + '/' + spec['filename'], encoding='utf-8'))
        if spec['skeleton'] is None:
            print('[OK]', spec['filename'], '无 TODO，source 将保持原样')
            continue
        src = ''.join(nb['cells'][spec['skeleton']]['source'])
        apply_patches(src, spec['patches'], spec['filename'])
        print('[OK]', spec['filename'], '全部片段唯一匹配或已补全')
    print('补丁预检通过。')


def run_notebook(spec):
    import torch
    filename = spec['filename']
    path = REPO + '/' + filename
    nb = json.load(open(path, encoding='utf-8'))
    if spec['skeleton'] is not None:
        src = ''.join(nb['cells'][spec['skeleton']]['source'])
        src = apply_patches(src, spec['patches'], filename)
        nb['cells'][spec['skeleton']]['source'] = src.splitlines(keepends=True)
    log = [
        f'===== {filename} =====',
        f'Python {sys.version.split()[0]} · torch {torch.__version__} · CPU 机制测试（不依赖 GPU）',
        '$ python checkin/6-Task6_目标负载复测与总结/fill_and_run_task6.py',
    ]
    exec_indices = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code' and i <= spec['test']]
    exec_indices += [i for i in spec['extra'] if i > spec['test']]
    ns = {'__name__': '__main__'}
    counter = 0
    for idx in exec_indices:
        cell = nb['cells'][idx]
        code = ''.join(cell['source'])
        counter += 1
        cell['outputs'] = []
        cell['execution_count'] = counter
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                result = exec_cell(code, f'{filename}#cell{idx}', ns)
            out = buf.getvalue()
            if out:
                cell['outputs'].append({'output_type': 'stream', 'name': 'stdout',
                                       'text': out.splitlines(keepends=True)})
            if result is not None:
                cell['outputs'].append({'output_type': 'execute_result', 'execution_count': counter,
                                       'data': {'text/plain': repr(result).splitlines(keepends=True)},
                                       'metadata': {}})
            if idx == spec['skeleton']:
                note = '（TODO 已补全）'
            elif idx in spec['extra']:
                note = '（Step5 dry_run CPU 安全段）'
            elif spec['skeleton'] is None:
                note = '（无 TODO，原样执行）'
            else:
                note = ''
            log.append(f'[cell {idx}] OK{note}')
            if out.strip():
                log.extend(out.rstrip('\n').split('\n'))
            if result is not None:
                log.append(f'[cell {idx} result] {result!r}')
        except Exception:
            err = traceback.format_exc()
            cell['outputs'].append({'output_type': 'error', 'ename': 'Error',
                                    'evalue': err, 'traceback': err.splitlines()})
            with open(path, 'w', encoding='utf-8') as handle:
                handle.write(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
            raise SystemExit(f'{filename} cell {idx} 执行失败：\n{err}')
    log.append(spec['boundary'])
    with open(path, 'w', encoding='utf-8') as handle:
        handle.write(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
    log.append(f'已写回 {path}')
    text = '\n'.join(log) + '\n'
    open(RESULTS + spec['log'], 'w', encoding='utf-8').write(text)
    print(text)


if __name__ == '__main__':
    if '--check' in sys.argv:
        check_only()
        raise SystemExit(0)
    os.makedirs(RESULTS, exist_ok=True)
    os.chdir(REPO)
    sys.path.insert(0, REPO)
    for spec in NOTEBOOKS:
        run_notebook(spec)
    print('Task6 三个 notebook 全部执行通过（2 本补全 TODO，1 本无 TODO 原样执行留证）。')
