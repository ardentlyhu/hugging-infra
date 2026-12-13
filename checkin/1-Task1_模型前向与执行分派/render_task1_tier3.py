"""把 Task1 第3档真实测试输出渲染成终端风格 PNG（沿用 Task0 render_screenshot.py 的做法）。"""
from PIL import Image, ImageDraw, ImageFont

FONT = '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc'
BASE = 'checkin/1-Task1_模型前向与执行分派/results/'
PY = '/home/hu/infra/codex_infra/envs/infra/bin/python'


def render(text_paths, out, header):
    lines = [header]
    for path in text_paths:
        for line in open(path, encoding='utf-8').read().rstrip('\n').split('\n'):
            lines.append(line.replace('✅ ', '[PASS] '))
    font = ImageFont.truetype(FONT, 17)
    pad, line_h = 24, 26
    def line_w(line):
        return font.getlength(line) if hasattr(font, 'getlength') else font.getsize(line)[0]
    width = max(int(line_w(line)) for line in lines) + pad * 2
    height = line_h * len(lines) + pad * 2 + 36
    img = Image.new('RGB', (width, height), '#1e1e2e')
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, width, 36], fill='#313244')
    for pos, color in ((14, '#f38ba8'), (34, '#f9e2af'), (54, '#a6e3a1')):
        draw.ellipse([pos, 12, pos + 12, 24], fill=color)
    draw.text((80, 8), 'WSL Ubuntu-20.04 · Python 3.12 · torch 2.11.0+cu128 · RTX 5080 Laptop', font=font, fill='#bac2de')
    for row, line in enumerate(lines):
        color = '#a6e3a1' if ('OK' in line or '通过' in line or 'PASS' in line or 'allclose' in line) else '#cdd6f4'
        if line.startswith('=====') or line.startswith('device:') or line.startswith('protocol:'):
            color = '#89b4fa'
        draw.text((pad, 36 + pad + row * line_h), line, font=font, fill=color)
    img.save(out)
    print('saved:', out, img.size)


render([BASE + 'task1_llama3_block_tests.txt'],
       BASE + 'task1_llama3_block_tests.png',
       '(infra) hu@MSI:~/infra/codex_infra/hugging-infra$ python checkin/1-Task1_模型前向与执行分派/fill_and_run_task1_tier3.py  [05_LLaMA3_Block]')
render([BASE + 'task1_cuda_graph_cpu_tests.txt', BASE + 'task1_cuda_graph_gpu_summary.txt'],
       BASE + 'task1_cuda_graph_tests.png',
       '(infra) hu@MSI:~/infra/codex_infra/hugging-infra$ python fill_and_run_task1_tier3.py && python gpu_task1_cuda_graph.py  [11_CUDA_Graph]')
