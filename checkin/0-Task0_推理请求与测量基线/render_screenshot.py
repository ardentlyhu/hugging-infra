"""把真实测试输出渲染成终端风格 PNG，供打卡截图上传。"""
from PIL import Image, ImageDraw, ImageFont

TEXT = '0-Task0_推理请求与测量基线/results/notebook_tests.txt'
OUT = '0-Task0_推理请求与测量基线/results/task0_notebook_tests.png'
FONT = '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc'


def main():
    lines = [line.replace('✅ ', '[PASS] ') for line in open(TEXT).read().rstrip('\n').split('\n')]
    header = '(infra) root@MSI:~/infra/codex_infra$ python 0-Task0_推理请求与测量基线/verify_notebooks.py'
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
    draw.text((80, 8), 'conda infra · Python 3.12.12 · torch 2.11.0+cpu', font=font, fill='#bac2de')
    for row, line in enumerate(lines):
        color = '#a6e3a1' if ('OK' in line or '通过' in line or 'PASSED' in line) else '#cdd6f4'
        if line.startswith('====='):
            color = '#89b4fa'
        draw.text((pad, 36 + pad + row * line_h), line, font=font, fill=color)
    img.save(OUT)
    print('saved:', OUT, img.size)


if __name__ == '__main__':
    main()
