# -*- coding: utf-8 -*-
"""Task6 总结引用数值 + worker 算例独立复核。"""
# 总结引用（Task5 构造值）
assert abs(1 + 0.2 - 1.2) < 1e-9 and abs(4 / 1.2 - 10 / 3) < 1e-9
assert abs(1.2 + 1.0 - 2.2) < 1e-9 and 2.2 > 2.0
assert abs(0.6 + 0.5 - 1.1) < 1e-9 and 1.1 > 1.0
assert 8 - 3 == 5 and 20 - 15 == 5 and abs(40 * 5 / 20 - 10) < 1e-9
print('总结引用数值  ALL PASS')

# 81 阶段成本算例（prefill 0.01/decode 0.02/comm 0.03, tp=2, pp=1, kv_bytes_per_token=16, handoff base 0.2 带宽 1024B/ms）
def cost(p, g, tp=2, pd=False):
    pre, dec = p * 0.01, g * 0.02
    comm = 0.03 * (p / 128 + g / 64) * max(0, tp - 1)
    t = pre + dec + comm
    if pd:
        hb = p * 16
        t += 0.2 + hb / 1024
    return t
assert abs(cost(128, 64) - 2.62) < 1e-9
assert abs(cost(128, 64, pd=True) - 4.82) < 1e-9
assert abs(cost(64, 32) - 1.31) < 1e-9
single = cost(128, 64) + cost(64, 32)
assert abs(single - 3.93) < 1e-9
makespan = max(cost(128, 64), cost(64, 32))
assert abs(makespan - 2.62) < 1e-9 and abs(2 / makespan - 0.7634) < 1e-3
imb = (2.62 - 1.31) / ((2.62 + 1.31) / 2)
assert abs(imb - 0.6667) < 1e-3 and imb <= 0.8
comm_ratio = (0.06 + 0.03) / 2.62
assert abs(comm_ratio - 0.0344) < 1e-3 and comm_ratio <= 0.05
print('81 算例: 2.62/4.82/1.31/3.93->2.62(1.5x)/0.7634/0.6667/0.0344  ALL PASS')

# PAR-REPLICA 局部性门槛算例 u=[20,5], a=0, 前缀在副本0
def pick(delta):
    shortest = min(20, 5)
    return (0, 'prefix_locality') if 20 <= shortest + delta else (1, 'queue_fallback')
assert pick(20) == (0, 'prefix_locality') and pick(5) == (1, 'queue_fallback')
assert abs((4 - 1) / 2.5 - 1.2) < 1e-9          # 偏斜 [4,1]
assert abs(5 * 1000 / 101 - 49.5) < 0.05        # 吞吐
print('PAR-REPLICA 算例: δ=20->prefix_locality / δ=5->queue_fallback / 偏斜1.2 / 49.5req/s  ALL PASS')

# 26 通信账本与容量（带宽 100GiB/s, latency 5us）
def comm_ledger(payload_mib, calls):
    return calls * (payload_mib / 1024 / 100 * 1000 + 5 / 1000)
assert abs(comm_ledger(256, 1) - 2.505) < 1e-9
assert abs(comm_ledger(32, 8) - 2.54) < 1e-9
assert 13 + 4 + 2 == 19 <= 24 and 24 - 19 == 5
assert 22 + 5 + 2 == 29 > 24 and 29 - 24 == 5
assert 4 * 2 * 2 == 16                          # TP4×PP2×DP2 独立轴
print('26 算例: 2.505 vs 2.54ms / 19<=24余5 / 29>24缺5 / 16ranks  ALL PASS')
print('ALL CHECKS PASSED')