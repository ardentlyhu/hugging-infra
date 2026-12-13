"""重跑 Task0 两个 CPU notebook 的代码单元格，核验测试通过并保存输出。"""
import contextlib, io, json, sys, traceback

ROOT = 'hugging-infra/02_PyTorch_Algorithms/'
NOTEBOOKS = [
    ('INF-REQUEST-LIFECYCLE_Inference_Request_Lifecycle.ipynb', 9),
    ('66_Inference_Performance_Comparison.ipynb', 9),
]


def run_notebook(path, test_idx):
    nb = json.load(open(path))
    ns = {'__name__': '__main__'}
    logs = []
    for idx, cell in enumerate(nb['cells']):
        if cell['cell_type'] != 'code' or idx > test_idx:
            continue
        src = ''.join(cell['source'])
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(src, f'{path}#cell{idx}', 'exec'), ns)
        except Exception:
            logs.append(f'[cell {idx}] FAILED\n{traceback.format_exc()}')
            return False, logs
        out = buf.getvalue().strip()
        logs.append(f'[cell {idx}] OK' + (f'\n{out}' if out else ''))
    return True, logs


def main():
    all_ok = True
    report = []
    for name, test_idx in NOTEBOOKS:
        ok, logs = run_notebook(ROOT + name, test_idx)
        all_ok = all_ok and ok
        report.append(f'===== {name} =====')
        report.extend(logs)
        report.append('')
    text = '\n'.join(report)
    out = '0-Task0_推理请求与测量基线/results/notebook_tests.txt'
    open(out, 'w').write(text + '\n')
    print(text)
    print('saved:', out)
    sys.exit(0 if all_ok else 1)


if __name__ == '__main__':
    main()
