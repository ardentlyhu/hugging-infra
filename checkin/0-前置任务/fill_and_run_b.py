"""B 类：补全 67 量化部署与 INF-PROPOSAL 投机预算的 TODO 并执行测试。"""
import contextlib, io, json, os, sys, traceback

os.chdir('hugging-infra')
sys.path.insert(0, '.')
ROOT = '02_PyTorch_Algorithms/'

QUANT_PATCHES = [
    (
        "    # lineage_ready = ???  # 82 已接受，且产物 ID、模型 revision 与 G1 一致。\n"
        "    # fixed_fields_ready = ???  # G0/G1 的固定字段不能发生漂移。",
        "    lineage_ready = gate_ready and artifact_matches and model_revision_matches\n"
        "    fixed_fields_ready = not fixed_mismatches",
    ),
    (
        "    # tpot_ratio = ???  # candidate tpot / baseline tpot。\n"
        "    # throughput_ratio = ???  # candidate throughput / baseline throughput。\n"
        "    # memory_reduction_ratio = ???  # 显存缺失时保留 None。\n"
        "    # quality_ratio = ???  # candidate quality / baseline quality。",
        '    tpot_ratio = _positive_ratio(candidate["tpot_ms"], baseline["tpot_ms"])\n'
        '    throughput_ratio = _positive_ratio(candidate["throughput_tps"], baseline["throughput_tps"])\n'
        '    if _finite_number(candidate.get("peak_memory_mb"), positive=True) and _finite_number(baseline.get("peak_memory_mb"), positive=True):\n'
        '        memory_reduction_ratio = 1.0 - _positive_ratio(candidate["peak_memory_mb"], baseline["peak_memory_mb"])\n'
        "    else:\n"
        "        memory_reduction_ratio = None\n"
        '    quality_ratio = _positive_ratio(candidate["quality"], baseline["quality"])',
    ),
    (
        "    # evidence_ready = ???  # 后端、量化路径和无回退证据必须同时成立。\n"
        "    # quality_ready = ???  # 质量比值不能超过当前预算。\n"
        "    # resource_ready = ???  # 延迟、吞吐、显存三个目标至少达到一个。",
        "    evidence_ready = backend_observed and quantized_path_observed and no_fallback\n"
        '    quality_ready = comparison["quality_ratio"] <= max_quality_ratio\n'
        "    resource_ready = latency_ready or throughput_ready or memory_ready",
    ),
]

PROPOSAL_PATCHES = [
    (
        "    # adjustment = ???  # 根据 high/low 区间取 +1、-1 或 0。\n"
        '    raise NotImplementedError("请完成 TODO 1：adjustment")',
        "    adjustment = 1 if rate >= high else (-1 if rate <= low else 0)",
    ),
    (
        "    # rejected_at = ???  # 首个不匹配索引；可比较前缀完全一致时为 None。\n"
        '    raise NotImplementedError("请完成 TODO 2：rejected_at")',
        "    rejected_at = next((index for index, (draft, target) in enumerate(zip(draft_tokens, target_tokens))\n"
        "                        if draft != target), None)",
    ),
    (
        "    # saved_ms = ???  # 已接受 token 按基线逐 token 执行可节省的时间。\n"
        "    # extra_cost_ms = ???  # 全部草稿、一次验证和必要修正的成本。\n"
        '    raise NotImplementedError("请完成 TODO 3：saved_ms、extra_cost_ms")',
        "    saved_ms = accepted * baseline_token_ms\n"
        "    extra_cost_ms = proposed * draft_token_ms + verify_ms + (correction_ms if accepted < proposed else 0.0)",
    ),
]


GUARD_REMOVALS = [
    '    if not all(name in locals() for name in ("lineage_ready", "fixed_fields_ready")):\n        raise NotImplementedError("TODO 1：请完成血缘门禁与固定条件判断")\n',
    '    if not all(name in locals() for name in ("tpot_ratio", "throughput_ratio", "memory_reduction_ratio", "quality_ratio")):\n        raise NotImplementedError("TODO 2：请完成四项配对指标")\n',
    '    if not all(name in locals() for name in ("evidence_ready", "quality_ready", "resource_ready")):\n        raise NotImplementedError("TODO 3：请完成三个部署状态判断")\n',
]


def patch_cell(cell, patches):
    src = ''.join(cell['source'])
    for old, new in patches:
        if old in src:
            src = src.replace(old, new)
        elif new not in src:
            raise SystemExit(f'未找到待替换片段：{old[:60]}...')
    for guard in GUARD_REMOVALS:
        src = src.replace(guard, '')
    cell['source'] = src.splitlines(keepends=True)


def run_notebook(path, skeleton_idx, test_idx, patches):
    nb = json.load(open(path))
    patch_cell(nb['cells'][skeleton_idx], patches)
    ns = {'__name__': '__main__'}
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
    json.dump(nb, open(path, 'w'), ensure_ascii=False, indent=1)
    print(f'已写回 {path}')


run_notebook(ROOT + '67_Quantized_Inference_and_Deployment.ipynb', 8, 10, QUANT_PATCHES)
run_notebook(ROOT + 'INF-PROPOSAL_Dynamic_Proposal_and_Verification_Budget.ipynb', 7, 9, PROPOSAL_PATCHES)
