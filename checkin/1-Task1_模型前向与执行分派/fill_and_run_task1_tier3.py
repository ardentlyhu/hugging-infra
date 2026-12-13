"""202612 Task1 第3档：补全 05_LLaMA3_Block 与 11_CUDA_Graph 的 TODO，执行 CPU 测试并写回输出。

用法：在仓库根目录运行 envs/infra/bin/python checkin/1-Task1_模型前向与执行分派/fill_and_run_task1_tier3.py
"""
import contextlib, io, json, os, sys, traceback

sys.path.insert(0, os.getcwd())
CHECKIN = 'checkin/1-Task1_模型前向与执行分派'

LLAMA_PATCHES = [
    (
        "        # attention_delta = ???  # 归一化后产生的同形状上下文更新\n"
        "        # hidden_states = ???     # 原主状态加上上下文更新\n"
        '        raise NotImplementedError("请先完成 TODO 1：Attention 残差更新。")',
        "        attention_delta = self.attention_update(self.norm_1(hidden_states))\n"
        "        hidden_states = hidden_states + attention_delta",
    ),
    (
        "        # mlp_delta = ???       # 基于第一次更新后的状态产生通道更新\n"
        "        # hidden_states = ???   # 当前主状态加上通道更新\n"
        "        # return ???",
        "        mlp_delta = self.mlp(self.norm_2(hidden_states))\n"
        "        hidden_states = hidden_states + mlp_delta\n"
        "        return hidden_states",
    ),
    (
        "        # for layer in ???:\n"
        "        #     hidden_states = ???  # 当前层读取上一层输出\n"
        "        # return hidden_states\n"
        '        raise NotImplementedError("请先完成 TODO 3：Decoder Block 顺序堆叠。")',
        "        for layer in self.layers:\n"
        "            hidden_states = layer(hidden_states)\n"
        "        return hidden_states",
    ),
]

GRAPH_PATCHES = [
    (
        "    valid_inputs = None\n",
        "    valid_inputs = (\n"
        "        all(\n"
        "            isinstance(value, (int, float)) and not isinstance(value, bool)\n"
        "            and math.isfinite(value) and value >= 0\n"
        "            for value in (cpu_submit_ms, gpu_work_ms)\n"
        "        )\n"
        "        and math.isfinite(cpu_submit_ms + gpu_work_ms)\n"
        "        and cpu_submit_ms + gpu_work_ms > 0\n"
        "        and isinstance(minimum_submission_share, (int, float))\n"
        "        and not isinstance(minimum_submission_share, bool)\n"
        "        and math.isfinite(minimum_submission_share)\n"
        "        and 0 <= minimum_submission_share <= 1\n"
        "    )\n",
    ),
    (
        "    share = None\n",
        "    share = cpu_submit_ms / (cpu_submit_ms + gpu_work_ms)\n",
    ),
    (
        "    recommend_graph = None\n",
        "    recommend_graph = repeated and stable_io and share >= minimum_submission_share\n",
    ),
]


def run_notebook(path, skeleton_idx, patches, run_indices, log_lines):
    nb = json.load(open(path))
    src = ''.join(nb['cells'][skeleton_idx]['source'])
    for old, new in patches:
        if old not in src:
            raise SystemExit(f'未找到待替换片段：{old[:60]}...')
        src = src.replace(old, new)
    nb['cells'][skeleton_idx]['source'] = src.splitlines(keepends=True)
    ns = {'__name__': '__main__'}
    name = path.split('/')[-1]
    log_lines.append(f'===== {name} =====')
    for idx in run_indices:
        cell = nb['cells'][idx]
        if cell['cell_type'] != 'code':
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
            line = f'[cell {idx}] OK'
            print(f'[{name}] {line}')
            log_lines.append(line)
            for out_line in out.rstrip('\n').split('\n'):
                if out_line.strip():
                    log_lines.append('  ' + out_line)
        except Exception:
            err = traceback.format_exc()
            cell['outputs'].append({'output_type': 'error', 'ename': 'Error',
                                    'evalue': err, 'traceback': err.splitlines()})
            json.dump(nb, open(path, 'w'), ensure_ascii=False, indent=1)
            raise SystemExit(f'cell {idx} 执行失败：\n{err}')
    json.dump(nb, open(path, 'w'), ensure_ascii=False, indent=1)
    print(f'已写回 {path}')


llama_log = []
run_notebook('02_PyTorch_Algorithms/05_LLaMA3_Block_Tutorial.ipynb', 7,
             LLAMA_PATCHES, [6, 7, 9], llama_log)
open(f'{CHECKIN}/results/task1_llama3_block_tests.txt', 'w').write('\n'.join(llama_log) + '\n')

graph_log = []
# Step 1–3（CPU 候选筛查）：imports、TODO 补全与测试；另跑 Step 5 的 read 门禁（只读官方记录，不做设备测量）。
run_notebook('04_CUDA_and_System_Optimization/11_CUDA_Graph_and_JIT_Compile.ipynb', 8,
             GRAPH_PATCHES, [7, 8, 10, 17, 19, 20, 22], graph_log)
open(f'{CHECKIN}/results/task1_cuda_graph_cpu_tests.txt', 'w').write('\n'.join(graph_log) + '\n')
print('全部测试通过。')
