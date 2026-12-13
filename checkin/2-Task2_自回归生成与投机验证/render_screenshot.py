"""把真实测试输出渲染成终端风格 PNG，供 Task2 打卡截图上传。"""
from PIL import Image, ImageDraw, ImageFont

FONT = '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc'
JOBS = [
    ('2-Task2_自回归生成与投机验证/results/notebook_tests.txt',
     '2-Task2_自回归生成与投机验证/results/task2_notebook_tests.png',
     '(infra) root@MSI:~/infra/codex_infra$ python 2-Task2_自回归生成与投机验证/fill_and_run_task2.py'),
    ('2-Task2_自回归生成与投机验证/results/k_sweep_run.txt',
     '2-Task2_自回归生成与投机验证/results/task2_k_sweep.png',
     '(infra) root@MSI:~/infra/codex_infra$ python 2-Task2_自回归生成与投机验证/k_sweep_experiment.py'),
]


def render(text_path, out_path, header):
    lines = [line.replace('✅ ', '[PASS] ') for line in open(text_path).read().rstrip('\n').split('\n')]
    lines = [header] + lines
    font = ImageFont.truetype(FONT, 17)
    pad, line_h = 24, 26
    width = max(int(font.getlength(line)) for line in lines) + pad * 2
    height = line_h * len(lines) + pad * 2 + 36
    img = Image.new('RGB', (width, height), '#1e1e2e')
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, width, 36], fill='#313244')
    for pos, color in ((14, '#f38ba8'), (34, '#f9e2af'), (54, '#a6e3a1')):
        draw.ellipse([pos, 12, pos + 12, 24], fill=color)
    draw.text((80, 8), 'conda infra · Python 3.12.12 · torch 2.11.0+cu128（本组测试跑在 CPU）', font=font, fill='#bac2de')
    for row, line in enumerate(lines):
        color = '#a6e3a1' if ('OK' in line or '通过' in line or 'match=True' in line) else '#cdd6f4'
        if line.startswith('=====') or line.startswith('['):
            color = '#89b4fa'
        draw.text((pad, 36 + pad + row * line_h), line, font=font, fill=color)
    img.save(out_path)
    print('saved:', out_path, img.size)


for text_path, out_path, header in JOBS:
    render(text_path, out_path, header)
