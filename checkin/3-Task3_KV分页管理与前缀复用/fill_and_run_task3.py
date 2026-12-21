"""Task3：补全 22 / 37 / 24 三个 CPU 机制 notebook 的 TODO，逐 cell 执行并把输出写回。"""
import contextlib, io, json, sys, traceback

REPO = '/home/hu/infra/codex_infra/hugging-infra'
ROOT = REPO + '/02_PyTorch_Algorithms/'
RESULTS = REPO + '/checkin/3-Task3_KV分页管理与前缀复用/results/'

PAGED_PATCHES = [
    (
        "    # kv_bytes_per_token = ???\n"
        "    # kv_bytes_per_block = ???\n"
        "    # total_cache_bytes = ???\n"
        "    raise NotImplementedError('TODO 1：请完成 KV Cache 容量账本')",
        "    kv_bytes_per_token = 2 * num_layers * num_kv_heads * head_dim * dtype_bytes\n"
        "    kv_bytes_per_block = kv_bytes_per_token * block_size\n"
        "    total_cache_bytes = kv_bytes_per_block * num_blocks",
    ),
    (
        "        # needed_blocks = ???\n"
        "        # allocated_blocks = ???\n"
        "        raise NotImplementedError('TODO 2：请完成 Prefill 原子分配')",
        "        needed_blocks = (req.seq_len + self.block_size - 1) // self.block_size\n"
        "        allocated_blocks = self.free_blocks[:needed_blocks]",
    ),
    (
        "        # new_seq_len = ???\n"
        "        # is_new_block_needed = ???\n"
        "        raise NotImplementedError('TODO 3：请判断 Decode 是否跨越 Block 边界')",
        "        new_seq_len = req.seq_len + 1\n"
        "        is_new_block_needed = (new_seq_len + self.block_size - 1) // self.block_size > len(req.block_table)",
    ),
    (
        "        # blocks = ???\n"
        "        # cat_blocks = ???\n"
        "        raise NotImplementedError('TODO 4：请恢复逻辑连续的 KV Cache')",
        "        blocks = [self.physical_kv_cache[block_id] for block_id in req.block_table]\n"
        "        cat_blocks = torch.cat(blocks, dim=0)",
    ),
]

LIFECYCLE_PATCHES = [
    (
        "        # block_count = ???\n"
        '        raise NotImplementedError("请完成 TODO 1：block_count")',
        "        block_count = (token_count + self.block_size_tokens - 1) // self.block_size_tokens",
    ),
    (
        "            # record.ref_count = ???\n"
        "            # record.hits = ???\n"
        "            # record.last_used = ???\n"
        '            raise NotImplementedError("请完成 TODO 2：引用、命中与访问时间")',
        "            record.ref_count += 1\n"
        "            record.hits += 1\n"
        "            record.last_used = self.time",
    ),
    (
        "        # added_blocks = ???\n"
        "        # self._ensure_capacity(???)\n"
        "        # record.used_tokens = ???\n"
        "        # record.block_count = ???\n"
        '        raise NotImplementedError("请完成 TODO 3：追加容量与状态")',
        "        added_blocks = target_blocks - record.block_count\n"
        "        self._ensure_capacity(added_blocks)\n"
        "        record.used_tokens = target_tokens\n"
        "        record.block_count = target_blocks",
    ),
    (
        "        # record.ref_count = ???\n"
        "        # if ???:\n"
        "        #     self.records.pop(prefix)\n"
        "        #     self.log.append(...)\n"
        "        # else:\n"
        "        #     record.last_used = self.time\n"
        "        #     self.log.append(...)\n"
        '        raise NotImplementedError("请完成 TODO 4：释放引用与回收")',
        "        record.ref_count -= 1\n"
        "        if record.ref_count == 0 and not keep_reusable:\n"
        "            self.records.pop(prefix)\n"
        "            self.log.append(f'reclaim:{prefix}:{record.block_count}')\n"
        "        else:\n"
        "            record.last_used = self.time\n"
        "            self.log.append(f'release:{prefix}:{record.ref_count}')",
    ),
]

PREFIX_PATCHES = [
    (
        "        # normalized = ???  # 按原顺序排列的词元列表。\n"
        '        raise NotImplementedError("请完成 TODO 1：normalized")',
        "        normalized = list(tokens)",
    ),
    (
        "        # prefix = ???  # 规范化后的词元元组，保持输入顺序。\n"
        '        raise NotImplementedError("请完成 TODO 2：prefix")',
        "        prefix = tuple(self._normalize(prefix_tokens))",
    ),
    (
        "            # is_match = ???  # 当前完整对象与等长请求开头一致时为 True。\n"
        '            raise NotImplementedError("请完成 TODO 3：is_match")',
        "            is_match = tuple(prompt[:len(cached_prefix)]) == cached_prefix",
    ),
    (
        "        # reusable_prefix = ???  # 命中范围覆盖的请求开头。\n"
        "        # suffix = ???  # 命中边界之后的全部剩余词元。\n"
        '        raise NotImplementedError("请完成 TODO 4：reusable_prefix、suffix")',
        "        reusable_prefix = prompt[:hit_len]\n"
        "        suffix = prompt[hit_len:]",
    ),
    (
        "        # hit_tokens = ???  # 完整对象提供的最长命中词元数。\n"
        "        # uncached_tokens = ???  # 仍需处理的输入词元数。\n"
        "        # reuse_ratio = ???  # 命中数占输入数的比例；空输入为 0.0。\n"
        '        raise NotImplementedError("请完成 TODO 5：词元复用账本")',
        "        hit_tokens = self.match_prefix(prompt)\n"
        "        uncached_tokens = len(prompt) - hit_tokens\n"
        "        reuse_ratio = hit_tokens / len(prompt) if prompt else 0.0",
    ),
]


def run_notebook(filename, skeleton_idx, test_idx, patches, log_name):
    import torch
    path = ROOT + filename
    nb = json.load(open(path, encoding='utf-8'))
    src = ''.join(nb['cells'][skeleton_idx]['source'])
    for old, new in patches:
        if old in src:
            src = src.replace(old, new)
        elif new in src:
            pass  # 已补全，幂等重跑
        else:
            raise SystemExit(f'{filename}: 未找到待替换片段：{old[:60]}...')
    nb['cells'][skeleton_idx]['source'] = src.splitlines(keepends=True)
    log = [
        f'===== {filename} =====',
        f'Python {sys.version.split()[0]} · torch {torch.__version__} · CPU 机制测试（不依赖 GPU）',
        '$ python checkin/3-Task3_KV分页管理与前缀复用/fill_and_run_task3.py',
    ]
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
                exec(compile(code, f'{filename}#cell{idx}', 'exec'), ns)
            out = buf.getvalue()
            if out:
                cell['outputs'].append({'output_type': 'stream', 'name': 'stdout',
                                       'text': out.splitlines(keepends=True)})
            note = '（TODO 已补全）' if idx == skeleton_idx else ''
            log.append(f'[cell {idx}] OK{note}')
            if out.strip():
                log.extend(out.rstrip('\n').split('\n'))
        except Exception:
            err = traceback.format_exc()
            cell['outputs'].append({'output_type': 'error', 'ename': 'Error',
                                    'evalue': err, 'traceback': err.splitlines()})
            json.dump(nb, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
            raise SystemExit(f'{filename} cell {idx} 执行失败：\n{err}')
    json.dump(nb, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    log.append(f'已写回 {path}')
    text = '\n'.join(log) + '\n'
    open(RESULTS + log_name, 'w', encoding='utf-8').write(text)
    print(text)


run_notebook('22_vLLM_PagedAttention.ipynb', 7, 9, PAGED_PATCHES, 'task3_pagedattention_tests.txt')
run_notebook('37_KV_Cache_Lifecycle_and_Capacity_Control.ipynb', 4, 6, LIFECYCLE_PATCHES, 'task3_kv_lifecycle_tests.txt')
run_notebook('24_Prefix_Cache_Matching_and_Reuse.ipynb', 4, 6, PREFIX_PATCHES, 'task3_prefix_cache_tests.txt')
print('Task3 三个 notebook 全部补全并通过测试。')
