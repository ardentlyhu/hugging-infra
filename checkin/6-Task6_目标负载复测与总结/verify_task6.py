"""Task6 验证：对比 git HEAD，确认改动只落在骨架 cell 的 TODO 空缺与执行元数据；26 的 source 完全不变。"""
import difflib, json, subprocess

REPO = '/home/hu/infra/codex_infra/hugging-infra'
# filename: (skeleton_idx, reference_idx, executed_cells)；skeleton=None 表示无 TODO、source 必须逐字不变
NBS = {
    '02_PyTorch_Algorithms/PAR-REPLICA_Serving_Replica_Routing.ipynb': (8, 13, {7, 8, 10, 16, 18, 21}),
    '02_PyTorch_Algorithms/81_Distributed_Inference_Project.ipynb': (10, 15, {9, 10, 12}),
    '01_Hardware_Math_and_Systems/26_Parallel_Strategy_Decision_Framework.ipynb': (None, None, {4, 7, 10, 13}),
}


def is_todo_scaffold(line):
    """TODO 空缺行：??? 注释、TODO 提示注释、raise NotImplementedError。"""
    return '???' in line or 'raise NotImplementedError' in line or '# TODO' in line


ok = True
for name, (skel, ref, executed) in NBS.items():
    head = json.loads(subprocess.check_output(['git', 'show', f'HEAD:{name}'], cwd=REPO).decode('utf-8'))
    cur = json.load(open(REPO + '/' + name, encoding='utf-8'))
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
        if skel is not None and i == skel:
            if hs == cs:
                problems.append(f'cell{i} 骨架未补全')
            if '???' in cs or 'NotImplementedError' in cs:
                problems.append(f'cell{i} 仍残留 TODO/NotImplementedError')
            matcher = difflib.SequenceMatcher(a=hs.splitlines(), b=cs.splitlines(), autojunk=False)
            for tag, a1, a2, b1, b2 in matcher.get_opcodes():
                if tag in ('replace', 'delete'):
                    for line in hs.splitlines()[a1:a2]:
                        if not is_todo_scaffold(line):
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
    if ref is not None:
        ref_same = ''.join(head['cells'][ref]['source']) == ''.join(cur['cells'][ref]['source'])
        if not ref_same:
            problems.append(f'参考 cell{ref} source 被改动')
        ref_note = f'参考 cell{ref} source 逐字不变={ref_same}'
    else:
        ref_note = '无 TODO notebook，全部 source 逐字不变=' + str(not any('source 被改动' in p or '骨架' in p for p in problems))
    status = 'OK' if not problems else 'FAIL'
    if problems:
        ok = False
    if skel is not None:
        print(f'[{status}] {name}: 骨架 cell{skel} 删除 {len(removed)} 行 TODO/raise，新增 {len(added)} 行实现；{ref_note}')
    else:
        print(f'[{status}] {name}: {ref_note}；执行 cell{sorted(executed)} 仅写回 outputs/execution_count')
    for p in problems:
        print('   -', p)

print('\n改动文件清单（git status --porcelain）：')
status = subprocess.check_output(['git', 'status', '--porcelain'], cwd=REPO).decode('utf-8')
print(status.rstrip() or '（无改动）')
print('全部验证通过' if ok else '存在问题，需要修复')
raise SystemExit(0 if ok else 1)

