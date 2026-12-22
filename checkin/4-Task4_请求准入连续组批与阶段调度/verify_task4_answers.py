"""Task4 issue 365 计算题独立验算（不依赖 notebook 实现）。"""
# 4.1(2) 四轮调度表：预算8，先保护解码各1，剩余给D预填充；B第1轮末结束
budget, remaining, decoders, rows = 8, 20, ['A', 'B', 'C'], []
for r in range(1, 5):
    d = len(decoders)
    prefill = min(budget - d, remaining)
    total = d + prefill
    assert total <= budget, f'round {r} over budget'
    remaining -= prefill
    rows.append((r, remaining + prefill, d, prefill, total, remaining))
    if r == 1:
        decoders.remove('B')
print('4.1(2) 轮次 | 开始剩余 | 解码 | 预填充 | 本轮词元 | 结束剩余')
for row in rows:
    print(' ', row)
assert [x[5] for x in rows] == [15, 9, 3, 0]
assert [x[4] for x in rows] == [8, 8, 8, 5]
print('  第4轮末 D 预填充完成并采出首词元 -> 第5轮进入解码  PASS')

# 4.1(1)2 保护解码后给D的预填充位置
assert 8 - 3 * 1 == 5
print('4.1(1)2 预填充位置 = 8-3 = 5  PASS')

# 4.2(1) 前缀命中：20输入15命中，预算8，A/C解码各1
suffix = 20 - 15
left = 8 - 2
assert suffix == 5 and left == 6 and suffix <= left and 2 + 5 <= 8
print(f'4.2(1) 后缀={suffix}, 剩余预算={left}, 本轮可完成(2+5=7<=8)  PASS')

# 4.2(2) 词元数核对
assert 3 + 5 == 8 and 8 * 1 == 8
print('4.2(2) 两轮词元数均为8，耗时6ms/10ms为构造值  PASS')
print('ALL CHECKS PASSED')