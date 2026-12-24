# -*- coding: utf-8 -*-
"""Task5 issue 366 数值独立验算（教程06构造值）。"""
# 现场A 权重容量账本
assert 8 + 3 == 11 and 11 > 10          # 浮点权重+KV/工作区 超预算
assert 5 + 3 == 8 and 8 <= 10           # AWQ 5GiB(含元数据)+3 可容纳
assert 5 + 3 + 3 == 11 and 11 > 10      # KV 再增3GiB 又超 -> 权重压缩不改KV增长
print('现场A: 11>10, 8<=10, 11>10  PASS')

# 现场B FP8 完整调用成本
assert abs(0.6 + 0.5 - 1.1) < 1e-9 and 1.1 > 1.0   # 独立转换反而更慢
assert abs(0.6 + 0.1 - 0.7) < 1e-9 and 0.7 < 1.0   # 融合后才有收益
print('现场B: 0.6+0.5=1.1>1.0; 融合0.6+0.1=0.7<1.0  PASS')

# 现场C KV 容量与每步读取
assert abs(1 + 0.2 - 1.2) < 1e-9
assert abs(4 / 1.2 - 10 / 3) < 1e-9                  # 约3.33x容量
assert abs(1.2 + 1.0 - 2.2) < 1e-9 and 2.2 > 2.0     # 容量改善但单步退化
print('现场C: 1+0.2=1.2GiB, 4/1.2≈3.33x, 1.2+1.0=2.2>2.0ms  PASS')

# 4.1(1) 衔接：前缀命中省prefill不省decode读取（Task3已验 40*5/20=10ms）
assert 20 - 15 == 5 and abs(40 * 5 / 20 - 10) < 1e-9
print('前缀命中: 20-15=5 token, 40*5/20=10ms（省prefill重算，decode读取不变）  PASS')
print('ALL CHECKS PASSED')