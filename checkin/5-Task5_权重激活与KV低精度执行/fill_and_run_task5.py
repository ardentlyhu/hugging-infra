"""Task5：补全 7 个 CPU 机制 notebook 的 TODO，逐 cell 执行并把输出写回。

用法：/home/hu/infra/codex_infra/envs/infra/bin/python checkin/5-Task5_权重激活与KV低精度执行/fill_and_run_task5.py
只改骨架 cell 的 TODO 空缺（??? 注释与 raise NotImplementedError 换成实现）；
参考实现 cell、测试 cell、markdown 一律不动。
任一 cell 报错立即停止，保留 traceback 并写回当前状态。
Step5 只执行 CPU 安全、只读、不向仓库写结果/阶段/配对 JSON、不下载模型、不需要 GPU 或已启动服务的段。
"""
import ast, contextlib, io, json, os, sys, traceback

REPO = '/home/hu/infra/codex_infra/hugging-infra'
ROOT = REPO + '/02_PyTorch_Algorithms/'
TASK = REPO + '/checkin/5-Task5_权重激活与KV低精度执行/'
RESULTS = TASK + 'results/'

# ---- 25 W8A16：对称/非对称 qparams、分组数、反量化前向 ----
W8A16_PATCHES = [
    (
        '        # absmax = ???      # 浮点权重的绝对最大值。\n'
        '        # scale = ???       # 有限且为正的缩放因子。\n'
        '        # zero_point = ???  # 与缩放因子同设备的零值 Tensor。\n'
        '        raise NotImplementedError("TODO 1: calculate symmetric qparams")',
        '        absmax = values.detach().abs().max()\n'
        '        scale = torch.clamp(absmax / qmax, min=eps)\n'
        '        zero_point = torch.zeros_like(scale)\n'
        '        return scale, zero_point, qmin, qmax',
    ),
    (
        '    # minimum = ???     # 把 0 纳入范围后的最小值。\n'
        '    # maximum = ???     # 把 0 纳入范围后的最大值。\n'
        '    # scale = ???       # 覆盖完整整数区间的正缩放因子。\n'
        '    # zero_point = ???  # 裁剪到 [qmin, qmax] 的整数零点。\n'
        '    raise NotImplementedError("TODO 2: calculate asymmetric qparams")',
        '    minimum = torch.clamp(values.detach().min(), max=0.0)\n'
        '    maximum = torch.clamp(values.detach().max(), min=0.0)\n'
        '    scale = torch.clamp((maximum - minimum) / (qmax - qmin), min=eps)\n'
        '    zero_point = torch.clamp(torch.round(qmin - minimum / scale), qmin, qmax).to(torch.int64)\n'
        '    return scale, zero_point, qmin, qmax',
    ),
    (
        '    # n_groups = ???  # 沿 in_features 向上取整后的分组数。\n'
        '    raise NotImplementedError("TODO 3: count groups without dropping the tail")',
        '    n_groups = (in_features + effective_group_size - 1) // effective_group_size',
    ),
    (
        '        # weight = ???  # 与输入数据类型一致的恢复权重。\n'
        '        # output = ???  # 使用恢复权重和同数据类型 bias 的线性层输出。\n'
        '        raise NotImplementedError("TODO 4: dequantize weights and run linear")',
        '        weight = dequantize_weight(state, x.dtype)\n'
        '        output = F.linear(x, weight, self.bias.to(x.dtype))\n'
        '        return output',
    ),
]

# ---- 40 GPTQ/AWQ：校准统计、AWQ 显著通道 mask、分组缩放因子 ----
GPTQ_AWQ_PATCHES = [
    (
        '        # hessian_diag = ???  # 形状为 [in_features] 的 mean(X²)。\n'
        '        # activation_rms = ???  # 形状为 [in_features] 的 RMS。\n'
        '        raise NotImplementedError("TODO 1: collect activation RMS and Hessian diagonal proxy")',
        '        hessian_diag = flat.square().mean(dim=0)\n'
        '        activation_rms = hessian_diag.sqrt()\n'
        '        return activation_rms, hessian_diag',
    ),
    (
        '        # mask[topk] = ???\n'
        '        raise NotImplementedError("请完成 TODO 2：mask[topk]")',
        '        mask[topk] = True',
    ),
    (
        '                # scale = ???\n'
        '                raise NotImplementedError("请完成 TODO 3：scale")',
        '                scale = torch.clamp(quantized_source.abs().max() / self.qmax, min=self.eps)',
    ),
]

# ---- 53 SmoothQuant：通道范围、等价迁移、alpha 校准选择 ----
SMOOTHQUANT_PATCHES = [
    (
        '        # act_max = ???     # 每个输入通道的激活绝对最大值。\n'
        '        # weight_max = ???  # 每个输入通道的权重绝对最大值。\n'
        '        # scale = ???       # 与输入通道一一对应的平滑因子。\n'
        '        raise NotImplementedError("TODO 1: compute channel ranges and smoothing scale")',
        '        act_max = activations.detach().float().abs().reshape(-1, activations.shape[-1]).amax(dim=0).clamp_min(self.eps)\n'
        '        weight_max = weight.detach().float().abs().amax(dim=0).clamp_min(self.eps)\n'
        '        scale = act_max.pow(alpha) / weight_max.pow(1.0 - alpha)\n'
        '        return scale',
    ),
    (
        '        # smooth_activations = ???\n'
        '        # smooth_weight = ???\n'
        '        raise NotImplementedError("TODO 2: smooth_activations, smooth_weight")',
        '        smooth_activations = activations.float() / scale\n'
        '        smooth_weight = weight.float() * scale.unsqueeze(0)',
    ),
    (
        '        # best = ???  # `quantized_mse` 最小的完整候选记录。\n'
        '        raise NotImplementedError("TODO 3: select the record with the lowest quantized_mse")',
        "        best = min(records, key=lambda record: record['quantized_mse'])",
    ),
]

# ---- 41 FP8：动态缩放、格式舍入网格、运行时准入 ----
FP8_PATCHES = [
    (
        '        # absmax = ???  # 当前张量的绝对最大值。\n'
        '        # scale = ???   # 恢复尺度，必须与正文公式一致。\n'
        '        raise NotImplementedError("请完成 TODO 1：absmax、scale")',
        '        absmax = x.detach().float().abs().max()\n'
        '        scale = torch.clamp(absmax / fp8_max, min=self.eps)',
    ),
    (
        '        # step = ???            # 正规数局部步长；次正规区间使用固定最小步长。\n'
        '        # rounded_scaled = ???  # 舍入后裁剪到有限范围。\n'
        '        # restored = ???        # 乘恢复尺度。\n'
        '        raise NotImplementedError("请完成 TODO 2：step、rounded_scaled、restored")',
        '        step = torch.pow(2.0, exponent - spec["mantissa_bits"])\n'
        '        rounded_scaled = torch.clamp(torch.round(scaled / step) * step, -spec["max_value"], spec["max_value"])\n'
        '        restored = rounded_scaled * scale',
    ),
    (
        '        # path = ???  # 根据设备、dtype 可用性和实际内核观测选择状态。\n'
        '        raise NotImplementedError("请完成 TODO 3：path")',
        "        if device_type == 'cuda' and dtype_available and native_kernel:\n"
        "            path = 'native_fp8_kernel'\n"
        "        elif device_type == 'cuda' and dtype_available:\n"
        "            path = 'dtype_preflight'\n"
        '        else:\n'
        "            path = 'cpu_simulation'",
    ),
]

# ---- 54 KV Cache：K 沿 token 维、V 沿 head_dim 维、窗口转存计数 ----
KV_PATCHES = [
    (
        '        # key_absmax = ???  # 沿 token 维聚合并保留维度。\n'
        '        # key_scale = ???   # absmax/qmax 并设置正下限；恢复时乘此尺度。\n'
        '        # key_q = ???       # INT8 Key 量化码。\n'
        '        raise NotImplementedError("TODO 1: quantize Key per channel")',
        '        key_absmax = key.detach().float().abs().amax(dim=-2, keepdim=True)\n'
        '        key_scale = (key_absmax / self.qmax).clamp_min(self.eps)\n'
        '        key_q = self._quantize(key, key_scale)\n'
        '        return key_q, key_scale',
    ),
    (
        '        # value_absmax = ???  # 沿 head_dim 聚合并保留维度。\n'
        '        # value_scale = ???   # 每个 token 的 absmax/qmax，并设置正下限。\n'
        '        # value_q = ???       # INT8 V 量化码。\n'
        '        raise NotImplementedError("TODO 2: quantize Value per token")',
        '        value_absmax = value.detach().float().abs().amax(dim=-1, keepdim=True)\n'
        '        value_scale = (value_absmax / self.qmax).clamp_min(self.eps)\n'
        '        value_q = self._quantize(value, value_scale)\n'
        '        return value_q, value_scale',
    ),
    (
        '        # flush_tokens = ???  # 未溢出时为 0；不要把已量化分段重新计入。\n'
        '        raise NotImplementedError("TODO 3: compute newly flushed token count")',
        '        flush_tokens = max(0, key_residual_all.shape[-2] - residual_length)',
    ),
]

# ---- 82 量化产物评估：静态契约合取、方向化质量证据、加载与预算组合 ----
ARTIFACT_PATCHES = [
    (
        '    # contract_ready = ???  # 三类声明都满足，不能互相替代。\n'
        "    raise NotImplementedError('请完成 TODO 1：contract_ready')",
        '    contract_ready = identity_ready and quantization_ready and files_ready',
    ),
    (
        '    # quality_ready = ???   # 声明通过、数值有效，且比率满足所声明方向的门槛。\n'
        '    # evidence_ready = ???  # 登记划分、样本摘要与质量判断同时成立。\n'
        "    raise NotImplementedError('请完成 TODO 2：quality_ready、evidence_ready')",
        "    quality_ready = bool(facts['quality_inputs_ready'] and (\n"
        "        (direction == 'lower_is_better' and ratio <= limit)\n"
        "        or (direction == 'higher_is_better' and ratio >= limit)\n"
        '    ))\n'
        '    evidence_ready = split_isolated and sample_hashes_distinct and quality_ready',
    ),
    (
        '    # loader_ready = ???  # 加载完成，且全部固定提示都返回非空生成。\n'
        '    # memory_ready = ???  # 预算合法，且未启用上限或有效记录没有超预算。\n'
        "    raise NotImplementedError('请完成 TODO 3：loader_ready、memory_ready')",
        "    loader_ready = facts['load_complete'] and facts['roundtrip_complete']\n"
        "    memory_ready = facts['budget_valid'] and (max_memory_mb == 0 or facts['memory_within_budget'])",
    ),
]

# ---- 83 服务 Profile：部署血缘合取、Profile 契约、方向化候选排序 ----
# 骨架用 locals() 守卫检查是否已补全；补全后守卫与 ??? 一并移除。
SERVING_PATCHES = [
    (
        '    # lineage_ready = ???  # 接受状态、产物身份和 82 血缘必须同时成立。\n'
        '    if "lineage_ready" not in locals():\n'
        '        raise NotImplementedError("TODO 1：请完成部署血缘合取规则")',
        '    lineage_ready = accepted and artifact_ready and gate_lineage_ready',
    ),
    (
        '    # workload_ready = ???  # workload ID 存在，且四项规模参数均为正。\n'
        '    # slo_ready = ???  # SLO 非空，且每项规则都通过方向与阈值检查。\n'
        '    # primary_ready = ???  # 主指标必须出现在当前 Profile 的 SLO 中。\n'
        '    if not all(name in locals() for name in ("workload_ready", "slo_ready", "primary_ready")):\n'
        '        raise NotImplementedError("TODO 2：请完成三个 Profile 契约判断")',
        "    workload_ready = bool(workload.get('id')) and _positive_workload(workload)\n"
        '    slo_ready = bool(slo) and _valid_slo_rules(slo)\n'
        "    primary_ready = profile.get('primary_metric') in slo",
    ),
    (
        '        # candidate_is_better = ???\n'
        '        if "candidate_is_better" not in locals():\n'
        '            raise NotImplementedError("TODO 3：请完成方向化比较规则")',
        '        candidate_is_better = (\n'
        "            (candidate_value < best_value if direction == 'max' else candidate_value > best_value)\n"
        '            or (candidate_value == best_value\n'
        "                and _slo_headroom(candidate['metrics'], slo) > _slo_headroom(best['metrics'], slo))\n"
        '        )',
    ),
]

NOTEBOOKS = [
    dict(filename='25_Quantization_W8A16.ipynb', skeleton=8, test=10, patches=W8A16_PATCHES,
         log='task5_w8a16_tests.txt', extra=(18,),
         boundary='[边界] cell13 参考实现区未执行未改动；cell16 框架一致性核对未执行；Step5 仅执行 cell18 纯配置（RUN_MODE=dry_run）；cell20/22 未执行：dry_run 也会向仓库写结果 JSON，real_gpu 需 Q-CUDA-MECHANISM 预检与 CUDA，保持默认不执行、不伪造输出。'),
    dict(filename='40_GPTQ_and_AWQ_Weight_Quantization.ipynb', skeleton=8, test=10, patches=GPTQ_AWQ_PATCHES,
         log='task5_gptq_awq_tests.txt', extra=(17,),
         boundary='[边界] cell12 参考实现区未执行未改动；cell15 框架核对未执行；Step5 仅执行 cell17 纯配置（RUN_MODE=dry_run，不下载模型）；cell19/21 未执行：dry_run 也会向仓库写结果 JSON 与产物目录，real_gpu 需 Q-CUDA-MECHANISM 预检、LLM Compressor 与模型/数据下载，保持默认不执行、不伪造输出。'),
    dict(filename='53_Activation_Quantization_and_SmoothQuant.ipynb', skeleton=8, test=10, patches=SMOOTHQUANT_PATCHES,
         log='task5_smoothquant_tests.txt', extra=(17,),
         boundary='[边界] cell12 参考实现区未执行未改动；cell15 框架核对未执行；Step5 仅执行 cell17 纯配置（RUN_MODE=dry_run，不下载模型）；cell19/21 未执行：dry_run 也会向仓库写结果 JSON 与产物目录，real_gpu 需 Q-CUDA-MECHANISM 预检、LLM Compressor 与模型/数据下载，保持默认不执行、不伪造输出。'),
    dict(filename='41_FP8_Runtime_Low_Precision_Paths.ipynb', skeleton=8, test=9, patches=FP8_PATCHES,
         log='task5_fp8_runtime_tests.txt', extra=(15,),
         boundary='[边界] cell12 参考实现区未执行未改动；Step5 仅执行 cell15 纯配置（RUN_MODE=dry_run）；cell17/19 未执行：dry_run 也会向仓库写结果 JSON，real_gpu 需 Q-CUDA-MECHANISM 预检与 CUDA，保持默认不执行、不伪造输出。'),
    dict(filename='54_KV_Cache_Quantization_Strategies.ipynb', skeleton=8, test=10, patches=KV_PATCHES,
         log='task5_kv_cache_tests.txt', extra=(18,),
         boundary='[边界] cell13 参考实现区未执行未改动；cell16 框架核对未执行；Step5 仅执行 cell18 纯配置（RUN_MODE=dry_run，不下载模型）；cell20/22 未执行：dry_run 也会向仓库写结果 JSON，real_gpu 需 Q-CUDA-MECHANISM 预检、Transformers 真实缓存与模型下载，保持默认不执行、不伪造输出。'),
    dict(filename='82_Quantization_Artifact_Evaluation_Project.ipynb', skeleton=8, test=10, patches=ARTIFACT_PATCHES,
         log='task5_artifact_eval_tests.txt', extra=(15, 17, 19, 21, 23, 25),
         boundary='[边界] cell12 参考实现区未执行未改动；Step5 执行 cell15/17/19/21/23/25：RUN_STAGE=prepare 只读预检，上游 40 节 real_gpu 结果缺失使 prepared.ready=False，5.3 走 pending 分支、5.4/5.6 输出 skipped、5.5 输出 blocked；未执行真实加载、未调用 GPU 预检、未向仓库写任何 JSON。measure/close 阶段保持默认不执行。'),
    dict(filename='83_Quantized_Serving_Profile_Benchmark.ipynb', skeleton=8, test=10, patches=SERVING_PATCHES,
         log='task5_serving_profile_tests.txt', extra=(15, 17, 19, 21, 23, 25),
         boundary='[边界] cell12 参考实现区未执行未改动；Step5 执行 cell15/17/19/21/23/25：RUN_STAGE=prepare 只读预检，上游 67 节部署参考缺失使 prepared.ready=False，5.4/5.6 输出 skipped、5.5 输出 blocked；未启动 vLLM、未调用 GPU 预检、未向仓库写任何 JSON。measure/close 阶段保持默认不执行。'),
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
        nb = json.load(open(ROOT + spec['filename'], encoding='utf-8'))
        src = ''.join(nb['cells'][spec['skeleton']]['source'])
        apply_patches(src, spec['patches'], spec['filename'])
        print('[OK]', spec['filename'], '全部片段唯一匹配或已补全')
    print('补丁预检通过。')


def run_notebook(spec):
    import torch
    filename = spec['filename']
    path = ROOT + filename
    nb = json.load(open(path, encoding='utf-8'))
    src = ''.join(nb['cells'][spec['skeleton']]['source'])
    src = apply_patches(src, spec['patches'], filename)
    nb['cells'][spec['skeleton']]['source'] = src.splitlines(keepends=True)
    log = [
        f'===== {filename} =====',
        f'Python {sys.version.split()[0]} · torch {torch.__version__} · CPU 机制测试（不依赖 GPU）',
        '$ python checkin/5-Task5_权重激活与KV低精度执行/fill_and_run_task5.py',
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
                note = '（Step5 CPU 安全段）'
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
    print('Task5 七个 notebook 全部补全并通过测试。')