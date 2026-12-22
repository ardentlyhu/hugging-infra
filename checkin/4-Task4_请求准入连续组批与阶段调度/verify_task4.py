"""Task4 验证：对比 git HEAD，确认改动只落在骨架 cell 的 TODO 空缺与执行元数据。"""
import difflib, json, subprocess

REPO = '/home/hu/infra/codex_infra/hugging-infra'
ROOT = '02_PyTorch_Algorithms/'
# filename: (skeleton_idx, reference_idx, executed_cells)
NBS = {
    'INF-ITERATION-BUDGET_Serving_Iteration_Cost_and_Batch_Bounds.ipynb': (7, 12, {6, 7, 9, 15, 17, 19}),
    '36_Decode_Scheduling.ipynb': (4, 9, {3, 4, 6}),
    'INF-CONTINUOUS-BATCHING_Continuous_Batching.ipynb': (7, 12, {6, 7, 9}),
    '38_Prefill_Decode_Scheduling.ipynb': (4, 9, {3, 4, 6}),
    '70_Serving_Scheduler_Benchmark.ipynb': (8, 13, {7, 8, 10, 18, 20, 22}),
}

ok = True
for name, (skel, ref, executed) in NBS.items():
    head = json.loads(subprocess.check_output(['git', 'show', f'HEAD:{ROOT}{name}'], cwd=REPO).decode('utf-8'))
    cur = json.load(open(REPO + '/' + ROOT + name, encoding='utf-8'))
    problems = []
    if len(head['cells']) != len(cur['cells']):
        problems.append('cell 数量变化')
    removed, added = [], []
    for i, (hc, cc) in enumerate(zip(head['cells'], cur['cells'])):
        if hc['cell_type'] != cc['cell_type']:
            problems.append(f'cell{i} 类型变化')
        if hc.get('id') != cc.get('id'):
            problems.append(f'cell{i} id 变化')
        if hc.get('metadata') != cc.get('metadata'):
            problems.append(f'cell{i} metadata 变化')
        hs, cs = ''.join(hc['source']), ''.join(cc['source'])
        if i == skel:
            if hs == cs:
                problems.append(f'cell{i} 骨架未补全')
            if '???' in cs or 'NotImplementedError' in cs:
                problems.append(f'cell{i} 仍残留 TODO/NotImplementedError')
            matcher = difflib.SequenceMatcher(a=hs.splitlines(), b=cs.splitlines(), autojunk=False)
            for tag, a1, a2, b1, b2 in matcher.get_opcodes():
                if tag in ('replace', 'delete'):
                    for line in hs.splitlines()[a1:a2]:
                        if '???' not in line and 'raise NotImplementedError' not in line:
                            problems.append(f'cell{i} 删除了非 TODO 行: {line[:50]}')
                        removed.append(line)
                if tag in ('replace', 'insert'):
                    added.extend(cs.splitlines()[b1:b2])
        elif hs != cs:
            problems.append(f'cell{i} source 被改动（非骨架 cell）')
        if i in executed:
            if cc.get('execution_count') is None:
                problems.append(f'cell{i} 已执行但无 execution_count')
        else:
            if hc.get('outputs') != cc.get('outputs') or hc.get('execution_count') != cc.get('execution_count'):
                problems.append(f'cell{i} 未执行却改了 outputs/execution_count')
    ref_same = ''.join(head['cells'][ref]['source']) == ''.join(cur['cells'][ref]['source'])
    status = 'OK' if not problems else 'FAIL'
    if problems:
        ok = False
    print(f'[{status}] {name}: 骨架 cell{skel} 删除 {len(removed)} 行 TODO/raise，新增 {len(added)} 行实现；参考 cell{ref} source 逐字不变={ref_same}')
    for p in problems:
        print('   -', p)
print('全部验证通过' if ok else '存在问题，需要修复')
raise SystemExit(0 if ok else 1)