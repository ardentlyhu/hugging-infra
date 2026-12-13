"""绘制请求生命周期图 PNG（时间边界 / KV 读写 / 异常分支），供打卡上传。"""
from PIL import Image, ImageDraw, ImageFont

OUT = '0-Task0_推理请求与测量基线/results/task0_request_lifecycle.png'
FONT = '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc'
BG, FG, BOX, EDGE = '#ffffff', '#1f2937', '#eef2ff', '#4f46e5'
GREEN, RED, AMBER = '#059669', '#dc2626', '#d97706'


def main():
    font = ImageFont.truetype(FONT, 18)
    small = ImageFont.truetype(FONT, 15)
    title = ImageFont.truetype(FONT, 22)
    img = Image.new('RGB', (1240, 640), BG)
    draw = ImageDraw.Draw(img)
    draw.text((30, 18), '请求生命周期：时间边界 · KV 读写 · 异常分支', font=title, fill=FG)

    boxes = [
        ('到达', 't=0 提交', 30),
        ('排队 queued', '等待准入', 200),
        ('输入准备', 'tokenize 等', 390),
        ('预填充 prefill', '并行写入 KV 0..P-1', 580),
        ('解码 decode', '读历史 KV+追加新位', 810),
        ('已完成', '正常终止', 1040),
    ]
    top, height = 90, 74
    centers = []
    for name, note, left in boxes:
        width = 170 if left in (580, 810) else 150
        draw.rounded_rectangle([left, top, left + width, top + height], 10, fill=BOX, outline=EDGE, width=2)
        draw.text((left + 12, top + 10), name, font=font, fill=FG)
        draw.text((left + 12, top + 42), note, font=small, fill='#4b5563')
        centers.append((left, width))
    for (left, width), (nleft, _) in zip(centers, centers[1:]):
        draw.line([left + width, top + height // 2, nleft, top + height // 2], fill=EDGE, width=2)
        draw.polygon([(nleft, top + height // 2), (nleft - 10, top + height // 2 - 6),
                      (nleft - 10, top + height // 2 + 6)], fill=EDGE)
    draw.text((760, top - 24), '首个词元', font=small, fill=GREEN)
    loop_x = 810 + 85
    draw.arc([loop_x - 40, top + height, loop_x + 40, top + height + 46], 0, 180, fill=EDGE, width=2)
    draw.text((loop_x - 60, top + height + 48), '每步输出 1 词元（循环）', font=small, fill='#4b5563')

    bar_y = 250
    draw.text((30, bar_y - 62), '同一时钟下的三个口径（示意时间轴）', font=font, fill=FG)
    x0, x_first, x_last, x_end = 60, 420, 900, 1000
    draw.line([x0, bar_y + 20, x_end, bar_y + 20], fill='#9ca3af', width=2)
    for pos, label in ((x0, '到达'), (x_first, '首词元'), (x_last, '末词元'), (x_end, '终止')):
        draw.line([pos, bar_y + 10, pos, bar_y + 30], fill='#6b7280', width=2)
        draw.text((pos - 20, bar_y + 36), label, font=small, fill='#4b5563')
    for idx in range(1, 6):
        pos = x_first + idx * (x_last - x_first) // 6
        draw.line([pos, bar_y + 14, pos, bar_y + 26], fill=GREEN, width=2)
    draw.line([x0, bar_y - 6, x_first, bar_y - 6], fill=AMBER, width=4)
    draw.text((x0 + 60, bar_y - 30), 'TTFT = 到达→首词元（排队+准备+预填充）', font=small, fill=AMBER)
    draw.line([x_first, bar_y + 62, x_last, bar_y + 62], fill=GREEN, width=4)
    draw.text((x_first + 40, bar_y + 70), 'TPOT = 相邻词元间隔均值（n 词元只有 n−1 个间隔）', font=small, fill=GREEN)
    draw.line([x0, bar_y + 100, x_end, bar_y + 100], fill=EDGE, width=4)
    draw.text((x0 + 60, bar_y + 108), 'E2E = 到达→终止（含全部解码与结束尾部）', font=small, fill=EDGE)

    fail_left, fail_top = 390, 470
    draw.rounded_rectangle([fail_left, fail_top, fail_left + 460, fail_top + 96], 10,
                           fill='#fef2f2', outline=RED, width=2)
    draw.text((fail_left + 14, fail_top + 10), '异常终止：取消 / 超时 / 失败', font=font, fill=RED)
    draw.text((fail_left + 14, fail_top + 42), '保留发生阶段与已输出词元；', font=small, fill='#4b5563')
    draw.text((fail_left + 14, fail_top + 66), '缺失 TTFT/TPOT 记 None，不填 0；失败仍计入请求数', font=small, fill='#4b5563')
    for src_left in (275, 465, 665, 895):
        start = (src_left, top + height)
        end = (fail_left + 230, fail_top)
        steps = 24
        for seg in range(0, steps, 2):
            t0, t1 = seg / steps, (seg + 1) / steps
            draw.line([start[0] + (end[0] - start[0]) * t0, start[1] + (end[1] - start[1]) * t0,
                       start[0] + (end[0] - start[0]) * t1, start[1] + (end[1] - start[1]) * t1],
                      fill='#f87171', width=2)
    draw.text((30, 590), 'KV Cache：预填充并行写入全部输入位置；解码每步读全部历史并追加新位，随生成增长（64+31=95 位置）。',
              font=small, fill='#4b5563')
    img.save(OUT)
    print('saved:', OUT, img.size)


if __name__ == '__main__':
    main()
