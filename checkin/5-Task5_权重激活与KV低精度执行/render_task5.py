"""把 Task5 七个 notebook 的真实测试输出渲染成终端风格 PNG，供打卡截图上传。"""
from PIL import Image, ImageDraw, ImageFont

RESULTS = '/home/hu/infra/codex_infra/hugging-infra/checkin/5-Task5_权重激活与KV低精度执行/results/'
FONT = '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc'
JOBS = [
    ('task5_w8a16_tests.txt', 'task5_w8a16_tests.png'),
    ('task5_gptq_awq_tests.txt', 'task5_gptq_awq_tests.png'),
    ('task5_smoothquant_tests.txt', 'task5_smoothquant_tests.png'),
    ('task5_fp8_runtime_tests.txt', 'task5_fp8_runtime_tests.png'),
    ('task5_kv_cache_tests.txt', 'task5_kv_cache_tests.png'),
    ('task5_artifact_eval_tests.txt', 'task5_artifact_eval_tests.png'),
    ('task5_serving_profile_tests.txt', 'task5_serving_profile_tests.png'),
]
WRAP = 100


def wrap_line(line):
    if len(line) <= WRAP:
        return [line]
    return [line[i:i + WRAP] for i in range(0, len(line), WRAP)]


def render(txt_name, png_name):
    raw = open(RESULTS + txt_name, encoding='utf-8').read().rstrip('\n').split('\n')
    title = raw[1]
    command = '(infra) hu@MSI:~/infra/codex_infra/hugging-infra$ ' + raw[2].lstrip('$ ')
    body = [raw[0]] + raw[3:]
    lines = []
    for line in [command] + [line.replace('✅ ', '[PASS] ') for line in body]:
        lines.extend(wrap_line(line))
    font = ImageFont.truetype(FONT, 17)
    pad, line_h = 24, 26
    width = max(int(font.getlength(line)) for line in lines) + pad * 2
    height = line_h * len(lines) + pad * 2 + 36
    img = Image.new('RGB', (width, height), '#1e1e2e')
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, width, 36], fill='#313244')
    for pos, color in ((14, '#f38ba8'), (34, '#f9e2af'), (54, '#a6e3a1')):
        draw.ellipse([pos, 12, pos + 12, 24], fill=color)
    draw.text((80, 8), title, font=font, fill='#bac2de')
    for row, line in enumerate(lines):
        color = '#a6e3a1' if ('OK' in line or '通过' in line or 'PASSED' in line) else '#cdd6f4'
        if line.startswith('====='):
            color = '#89b4fa'
        draw.text((pad, 36 + pad + row * line_h), line, font=font, fill=color)
    img.save(RESULTS + png_name)
    print('saved:', RESULTS + png_name, img.size)


for txt_name, png_name in JOBS:
    render(txt_name, png_name)