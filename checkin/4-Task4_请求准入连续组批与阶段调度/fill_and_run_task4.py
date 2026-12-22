"""Task4：补全 5 个 CPU 机制 notebook 的 TODO，逐 cell 执行并把输出写回。

用法：/home/hu/infra/codex_infra/envs/infra/bin/python checkin/4-Task4_请求准入连续组批与阶段调度/fill_and_run_task4.py
只改骨架 cell 的 TODO 空缺；参考实现 cell、测试 cell、markdown 一律不动。
任一 cell 报错立即停止，保留 traceback 并写回当前状态。
"""
import ast, contextlib, io, json, os, sys, traceback

REPO = '/home/hu/infra/codex_infra/hugging-infra'
ROOT = REPO + '/02_PyTorch_Algorithms/'
TASK = REPO + '/checkin/4-Task4_请求准入连续组批与阶段调度/'
RESULTS = TASK + 'results/'

IB_PATCHES = [
    (
        '    raise NotImplementedError("请完成 TODO 1：memory_bytes、memory_ms、compute_ms 与 dominant")\n'
        '    # memory_bytes = ???  # 权重读取、历史 KV 读取与新增 KV 写入的总字节数。\n'
        '    # memory_ms = ???  # 按有效显存带宽换算的毫秒数。\n'
        '    # compute_ms = ???  # 按有效计算吞吐换算的毫秒数。\n'
        '    # dominant = ???  # memory_ms 与 compute_ms 中较大的资源侧。',
        "    memory_bytes = weight_bytes + kv_read_bytes + kv_write_bytes\n"
        "    memory_ms = memory_bytes / (effective_bandwidth_gbps * 1e6)\n"
        "    compute_ms = total_flops / (effective_compute_tflops * 1e9)\n"
        "    dominant = 'memory' if memory_ms >= compute_ms else 'compute'",
    ),
    (
        '    raise NotImplementedError("请完成 TODO 2：limits、final_limit 与 binding_constraints")\n'
        '    # limits = ???  # 包含 slot、kv、token、slo、backend 五个非负整数上界。\n'
        '    # final_limit = ???  # 所有上界的最小值。\n'
        '    # binding_constraints = ???  # 等于 final_limit 的全部约束名。',
        "    limits = {\n"
        "        'slot': max_num_seqs,\n"
        "        'kv': available_kv_bytes // kv_per_request,\n"
        "        'token': max_num_batched_tokens // scheduled_tokens_per_request,\n"
        "        'slo': slo_batch_limit,\n"
        "        'backend': backend_batch_limit,\n"
        "    }\n"
        "    final_limit = min(limits.values())\n"
        "    binding_constraints = [name for name, bound in limits.items() if bound == final_limit]",
    ),
    (
        '            raise NotImplementedError("请完成 TODO 3：relative_gain 与 throughput_saturated")\n'
        '            # relative_gain = ???  # 相对 previous throughput 的增益比例。\n'
        '            # throughput_saturated = ???  # 增益严格低于给定阈值时为真。',
        "            relative_gain = (record['throughput'] - previous['throughput']) / previous['throughput']\n"
        "            throughput_saturated = relative_gain < min_relative_throughput_gain",
    ),
]

DECODE_PATCHES = [
    (
        '        raise NotImplementedError("请完成 TODO 1：request")\n'
        '        # request = ???',
        '        request = RequestState(\n'
        '            request_id, prompt_len, max_new_tokens,\n'
        '            priority=priority, cache_hit=cache_hit, required_blocks=required_blocks,\n'
        '            deadline_step=deadline_step, preemptible=preemptible,\n'
        '        )',
    ),
    (
        '        raise NotImplementedError("请完成 TODO 2：deadline_slack")\n'
        '        # deadline_slack = ???',
        "        if self.policy == 'deadline' and req.deadline_step is not None:\n"
        '            deadline_slack = req.deadline_step - self.clock - self._remaining_steps(req)\n'
        '        else:\n'
        '            deadline_slack = 1_000_000_000',
    ),
    (
        '        # TODO 3（准入与抢占）：返回被抢占的 request_id；无需抢占时返回 None。\n'
        '        # 约束：只有 challenger 更紧急时才可抢占，且 victim 的阶段与 generated_len 不得重置。\n'
        '        raise NotImplementedError\n',
        '        # TODO 3（准入与抢占）：返回被抢占的 request_id；无需抢占时返回 None。\n'
        '        # 约束：只有 challenger 更紧急时才可抢占，且 victim 的阶段与 generated_len 不得重置。\n'
        "        if challenger.admitted:\n"
        "            challenger.status = 'running'\n"
        '            return None\n'
        '        if self.free_kv_blocks >= challenger.required_blocks:\n'
        '            self.free_kv_blocks -= challenger.required_blocks\n'
        '            challenger.admitted = True\n'
        "            challenger.status = 'running'\n"
        '            return None\n'
        '        shortfall = challenger.required_blocks - self.free_kv_blocks\n'
        '        challenger_priority = self._effective_priority(challenger)\n'
        '        eligible_victims = [\n'
        '            req for req in self.queue\n'
        '            if req.admitted and not req.done and req.preemptible\n'
        '            and self._effective_priority(req) < challenger_priority\n'
        '            and req.required_blocks >= shortfall\n'
        '        ]\n'
        '        if not eligible_victims:\n'
        '            return None\n'
        '        victim = min(eligible_victims, key=lambda req: (self._effective_priority(req), -req.required_blocks, req.request_id))\n'
        '        victim.admitted = False\n'
        "        victim.status = 'preempted'\n"
        '        victim.preemptions += 1\n'
        '        self.free_kv_blocks += victim.required_blocks - challenger.required_blocks\n'
        '        challenger.admitted = True\n'
        "        challenger.status = 'running'\n"
        '        return victim.request_id\n',
    ),
    (
        '        raise NotImplementedError("请完成 TODO 4：chosen 与 preempted_request_id")\n'
        '        # chosen = ???\n'
        '        # preempted_request_id = ???',
        '        chosen = None\n'
        '        preempted_request_id = None\n'
        '        for candidate in sorted(candidates, key=self._schedule_key):\n'
        '            victim_id = self._ensure_capacity(candidate)\n'
        '            if candidate.admitted:\n'
        '                chosen = candidate\n'
        '                preempted_request_id = victim_id\n'
        '                break\n'
        '        if chosen is None:\n'
        '            return None',
    ),
]

CB_PATCHES = [
    (
        '    raise NotImplementedError("请完成 TODO 1：prefill_demand 与 decode_demand")\n'
        '    # prefill_demand = ???  # 不超过剩余 Prefill token 和 chunk 上限。\n'
        '    # decode_demand = ???  # 仍有 Decode 工作时为 1，否则为 0。',
        "    prefill_demand = min(request['remaining_prefill_tokens'], prefill_chunk_size)\n"
        "    decode_demand = 1 if request['remaining_decode_tokens'] > 0 else 0",
    ),
    (
        '        raise NotImplementedError("请完成 TODO 2：is_terminal")\n'
        '        # is_terminal = ???  # 仅 completed/cancelled/timed_out/failed 为真。',
        "        is_terminal = request['status'] in TERMINAL_STATES",
    ),
    (
        '        raise NotImplementedError("请完成 TODO 3：block_reason")\n'
        '        # block_reason = ???  # 可准入时为 None，否则为 slot/kv_blocks/token_budget。',
        "        if free_slots <= 0:\n"
        "            block_reason = 'slot'\n"
        "        elif available_blocks < request['kv_blocks']:\n"
        "            block_reason = 'kv_blocks'\n"
        '        elif free_tokens < demand:\n'
        "            block_reason = 'token_budget'\n"
        '        else:\n'
        '            block_reason = None',
    ),
    (
        '        raise NotImplementedError("请完成 TODO 4：remaining_tokens")\n'
        '        # remaining_tokens = ???  # 当前阶段执行后的剩余 token，不能为负。',
        "        remaining_key = 'remaining_prefill_tokens' if request['phase'] == 'prefill' else 'remaining_decode_tokens'\n"
        '        remaining_tokens = request[remaining_key] - amount',
    ),
]

PD_PATCHES = [
    (
        '    # TODO 1：chunks 保持输入顺序，每块至多 chunk_size 个词元。\n'
        '    # chunks = ???\n'
        "    raise NotImplementedError('请完成 TODO 1：chunks')",
        '    # TODO 1：chunks 保持输入顺序，每块至多 chunk_size 个词元。\n'
        '    chunks = [suffix[start:start + chunk_size] for start in range(0, len(suffix), chunk_size)]',
    ),
    (
        '    # TODO 2：phase_order 保存各策略的阶段执行次序，balanced 需要两次解码机会。\n'
        '    # first_decode_limit 为第一次解码的名额；None 表示使用全部剩余额度。\n'
        '    # phase_order = ???\n'
        '    # first_decode_limit = ???\n'
        "    raise NotImplementedError('请完成 TODO 2：phase_order 与 first_decode_limit')",
        '    # TODO 2：phase_order 保存各策略的阶段执行次序，balanced 需要两次解码机会。\n'
        '    # first_decode_limit 为第一次解码的名额；None 表示使用全部剩余额度。\n'
        "    if policy == 'decode_first':\n"
        "        phase_order = ('decode', 'prefill')\n"
        '        first_decode_limit = None\n'
        "    elif policy == 'prefill_first':\n"
        "        phase_order = ('prefill', 'decode')\n"
        '        first_decode_limit = None\n'
        '    else:\n'
        "        phase_order = ('decode', 'prefill', 'decode')\n"
        '        first_decode_limit = decode_reserve_tokens',
    ),
]

BENCH_PATCHES = [
    (
        '    # TODO 1：固定条件一致且调度策略确实变化，才允许解释策略收益。\n'
        '    # fixed_ok：固定字段没有差异。\n'
        '    # changed_once：两侧策略非空且不同。\n'
        "    raise NotImplementedError('TODO 1：请核对调度对照契约')",
        '    # TODO 1：固定条件一致且调度策略确实变化，才允许解释策略收益。\n'
        '    # fixed_ok：固定字段没有差异。\n'
        '    # changed_once：两侧策略非空且不同。\n'
        '    fixed_ok = not mismatches\n'
        "    base_policy = baseline.get('scheduler_policy')\n"
        "    cand_policy = candidate.get('scheduler_policy')\n"
        '    changed_once = bool(base_policy) and bool(cand_policy) and base_policy != cand_policy\n'
        "    issues = list(mismatches) + ([] if changed_once else ['scheduler_policy'])\n"
        "    return {'contract_ok': fixed_ok and changed_once, 'issues': issues}",
    ),
    (
        '    # TODO 2：契约错配、重复或已知丢失为硬失败；未采集轨迹和指标为缺证。\n'
        '    # trace_complete：已采集非空请求与完成清单；分别检查两侧完成唯一性及同请求流。\n'
        "    raise NotImplementedError('TODO 2：请建立调度轨迹证据')",
        '    # TODO 2：契约错配、重复或已知丢失为硬失败；未采集轨迹和指标为缺证。\n'
        '    # trace_complete：已采集非空请求与完成清单；分别检查两侧完成唯一性及同请求流。\n'
        '    trace_complete = bool(request_ids) and bool(completed_ids)\n'
        "    hard_failures = list(contract['issues'])\n"
        "    for name, record in (('baseline', baseline), ('candidate', candidate)):\n"
        "        if record.get('failure'):\n"
        '            hard_failures.append(name)\n'
        "        expected = list(record.get('request_ids', []))\n"
        "        actual = list(record.get('completed_ids', []))\n"
        '        if expected and len(expected) != len(set(expected)):\n'
        "            hard_failures.append(f'{name}.duplicate_request_ids')\n"
        '        if actual and (len(actual) != len(set(actual)) or (expected and set(actual) != set(expected))):\n'
        "            hard_failures.append(f'{name}.invalid_completed_ids')\n"
        '        if not expected or not actual:\n'
        "            missing.append(f'{name}.request_trace')\n"
        "    if list(baseline.get('request_ids', [])) != request_ids:\n"
        "        hard_failures.append('request_ids')\n"
        "    if candidate.get('throughput_tps') is not None and baseline.get('throughput_tps') is not None:\n"
        "        throughput_gain = candidate['throughput_tps'] - baseline['throughput_tps']\n"
        '    else:\n'
        '        throughput_gain = None\n'
        "    missing_evidence = list(missing) + ([] if trace_complete else ['request_trace'])\n"
        "    return {'hard_failures': hard_failures, 'missing_evidence': missing_evidence,\n"
        "            'ttft_p95_ms': candidate.get('ttft_p95_ms'), 'tpot_p95_ms': candidate.get('tpot_p95_ms'),\n"
        "            'throughput_gain': throughput_gain,\n"
        "            'completion_rate': candidate.get('completion_rate'), 'fairness': candidate.get('fairness')}",
    ),
    (
        '    # TODO 3：硬失败 reject；缺证或部分门槛未过 tune；全部通过 accept。\n'
        '    # latency_ok：TTFT 与 TPOT 的 P95 均不越界。\n'
        '    # service_ok：吞吐增益、完成率和公平性均达标；先处理硬失败与缺证，再比较数值。\n'
        "    raise NotImplementedError('TODO 3：请形成调度候选状态')",
        '    # TODO 3：硬失败 reject；缺证或部分门槛未过 tune；全部通过 accept。\n'
        '    # latency_ok：TTFT 与 TPOT 的 P95 均不越界。\n'
        '    # service_ok：吞吐增益、完成率和公平性均达标；先处理硬失败与缺证，再比较数值。\n'
        "    if evidence['hard_failures']:\n"
        "        return {'decision': 'reject', 'next_action': 'repair_contract_or_backend'}\n"
        "    if evidence['missing_evidence']:\n"
        "        return {'decision': 'tune', 'next_action': 'collect_request_trace'}\n"
        "    latency_ok = evidence['ttft_p95_ms'] <= max_ttft_p95_ms and evidence['tpot_p95_ms'] <= max_tpot_p95_ms\n"
        "    service_ok = (evidence['throughput_gain'] >= min_throughput_gain\n"
        "                  and evidence['completion_rate'] >= min_completion_rate\n"
        "                  and evidence['fairness'] >= min_fairness)\n"
        '    if latency_ok and service_ok:\n'
        "        return {'decision': 'accept', 'next_action': 'promote_to_deployment_comparison'}\n"
        "    return {'decision': 'tune', 'next_action': 'adjust_queue_or_batch_policy'}",
    ),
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


def run_notebook(filename, skeleton_idx, test_idx, patches, log_name, extra_cells=(), boundary=''):
    import torch
    path = ROOT + filename
    nb = json.load(open(path, encoding='utf-8'))
    src = ''.join(nb['cells'][skeleton_idx]['source'])
    for old, new in patches:
        count = src.count(old)
        if count == 1:
            src = src.replace(old, new)
        elif count == 0 and new in src:
            pass  # 已补全，幂等重跑
        else:
            raise SystemExit(f'{filename}: 待替换片段匹配 {count} 次（应为 1）：{old[:60]}...')
    nb['cells'][skeleton_idx]['source'] = src.splitlines(keepends=True)
    log = [
        f'===== {filename} =====',
        f'Python {sys.version.split()[0]} · torch {torch.__version__} · CPU 机制测试（不依赖 GPU）',
        '$ python checkin/4-Task4_请求准入连续组批与阶段调度/fill_and_run_task4.py',
    ]
    exec_indices = [i for i, c in enumerate(nb['cells']) if c['cell_type'] == 'code' and i <= test_idx]
    exec_indices += [i for i in extra_cells if i > test_idx]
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
            if idx == skeleton_idx:
                note = '（TODO 已补全）'
            elif idx in extra_cells:
                note = '（Step5 默认 dry/只读段）'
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
            json.dump(nb, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
            raise SystemExit(f'{filename} cell {idx} 执行失败：\n{err}')
    if boundary:
        log.append(boundary)
    json.dump(nb, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    log.append(f'已写回 {path}')
    text = '\n'.join(log) + '\n'
    open(RESULTS + log_name, 'w', encoding='utf-8').write(text)
    print(text)


os.chdir(REPO)
sys.path.insert(0, REPO)

run_notebook(
    'INF-ITERATION-BUDGET_Serving_Iteration_Cost_and_Batch_Bounds.ipynb',
    7, 9, IB_PATCHES, 'task4_iteration_budget_tests.txt', extra_cells=(15, 17, 19),
    boundary='[边界] cell12 参考实现区未执行未改动；Step5 保持 RUN_MODE=dry_run（cell17 返回 skipped，未触碰 CUDA、未写结果 JSON）；未改 real_gpu。')
run_notebook(
    '36_Decode_Scheduling.ipynb',
    4, 6, DECODE_PATCHES, 'task4_decode_scheduling_tests.txt',
    boundary='[边界] cell9 参考实现区未执行未改动；本 notebook 无 Step5 代码段。')
run_notebook(
    'INF-CONTINUOUS-BATCHING_Continuous_Batching.ipynb',
    7, 9, CB_PATCHES, 'task4_continuous_batching_tests.txt',
    boundary='[边界] cell12 参考实现区未执行未改动；Step5（cell15/17/19）未执行：dry_run 也会向仓库写结果 JSON，real_backend 需已启动 vLLM 服务，保持原样。')
run_notebook(
    '38_Prefill_Decode_Scheduling.ipynb',
    4, 6, PD_PATCHES, 'task4_prefill_decode_tests.txt',
    boundary='[边界] cell9 参考实现区未执行未改动；Step5（cell12/14/16）未执行：dry_run 也会向仓库写阶段/配对 JSON，real_backend 需已启动 vLLM 服务，保持原样。')
run_notebook(
    '70_Serving_Scheduler_Benchmark.ipynb',
    8, 10, BENCH_PATCHES, 'task4_scheduler_benchmark_tests.txt', extra_cells=(18, 20, 22),
    boundary='[边界] cell13 参考实现区未执行未改动；Step5 仅执行 CPU 安全只读段：cell18 配置（RUN_REAL_BACKEND=False）、cell20 只读预检、cell22 配对检查；cell24/26/28/29 需启动 vLLM 服务及其结果 JSON，保持默认不执行、不伪造输出。')
print('Task4 五个 notebook 全部补全并通过测试。')