"""GPU 环境探针：在真实终端运行，自检 GPU/torch 并做最小算力 sanity，结果存 JSON。

用法：conda activate <env> && python gpu_probe.py
"""
import json, os, platform, subprocess, sys, time

subprocess._USE_VFORK = False

OUT = 'results_gpu/gpu_probe.json'


def main():
    report = {'python': sys.version.split()[0], 'platform': platform.platform()}
    try:
        smi = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version',
                              '--format=csv,noheader'], capture_output=True, text=True, timeout=30)
        report['nvidia_smi'] = smi.stdout.strip() or smi.stderr.strip()
    except Exception as exc:
        report['nvidia_smi'] = f'error: {exc}'
    import torch
    report['torch_version'] = torch.__version__
    report['cuda_available'] = torch.cuda.is_available()
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        report['device'] = {
            'name': props.name, 'capability': f'{props.major}.{props.minor}',
            'total_memory_mib': props.total_memory // 1024 // 1024,
            'multi_processor_count': props.multi_processor_count,
        }
        torch.cuda.init()
        size = 4096
        left = torch.randn(size, size, device='cuda', dtype=torch.float16)
        right = torch.randn(size, size, device='cuda', dtype=torch.float16)
        for _ in range(5):
            torch.mm(left, right)
        torch.cuda.synchronize()
        start = time.perf_counter()
        rounds = 50
        for _ in range(rounds):
            torch.mm(left, right)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        flops = 2 * size ** 3 * rounds
        report['matmul_fp16_4096'] = {
            'rounds': rounds, 'elapsed_s': elapsed,
            'tflops': flops / elapsed / 1e12,
        }
        report['peak_memory_mib'] = torch.cuda.max_memory_allocated() // 1024 // 1024
    os.makedirs('results_gpu', exist_ok=True)
    json.dump(report, open(OUT, 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    print('saved:', OUT)
    if not report['cuda_available']:
        print('提示：torch 为 CPU 构建或 CUDA 不可用。安装 CUDA 构建：'
              'pip install torch --index-url https://download.pytorch.org/whl/cu128')


if __name__ == '__main__':
    main()
