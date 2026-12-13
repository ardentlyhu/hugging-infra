# 【202612 Task1 打卡】模型前向、融合与执行分派

- **微信群昵称**：飞鸟（GitHub ID：ardentlyhu）
- **环境**：本地 NVIDIA GPU（RTX 5080 Laptop / 16GB 显存 16303MiB，sm_120，60 SMs；驱动 615.73 / CUDA UMD 13.4）；conda `infra`：Python 3.12.12 / torch 2.11.0+cu128
- **系统**：WSL2（Windows + Ubuntu）
- **AI 比例 : 人工比例**：8:2
- **任务题号**：4.1（1）（2）（3）+ 4.2（1）（2）+ 4.3（1）（2）——选择第 3 档：4.1 + 4.2 + 4.3 全部完成
- **当前卡点**：#11 Step5 官方 measure 模式基准未运行（需写入 benchmarks/results/ 并注册运行时，超出打卡范围）；read 门禁用官方既有记录跑通（已声明）；GPU 对照均以本机独立脚本完成。
- **代码与证据**：https://github.com/ardentlyhu/hugging-infra/tree/202612-checkin （`checkin/` 目录）

---

## 4.1 最小打卡

### （1）LLaMA 一层 Decoder Block 的执行顺序；Prefill 为何"划算"、Decode 为何受显存读写限制

**执行顺序（Pre-Norm）**：输入 x → RMSNorm → Attention（Q/K/V 投影；Q/K 施加 RoPE；写入 KV Cache；缩放点积注意力）→ 残差相加 → RMSNorm → MLP（SwiGLU：down( silu(gate(x)) × up(x) )）→ 残差相加 → 输出送下一层。两次残差保持主干数值/梯度通路，归一化都在子层之前。#05 notebook 的测试验证了残差顺序、梯度连通与层堆叠（见 4.1(3)）。

**Prefill 一次处理很多 token 比较"划算"**：全部输入 token 并行参与矩阵×矩阵乘（GEMM），权重从显存读一次就被成百上千个 token 复用，算术强度（每读一字节的计算量）高，GPU 计算单元吃得饱——瓶颈在算力（compute-bound），吞吐高。

**Decode 更容易受显存读写速度限制**：每步只生成 1 个 token，运算是矩阵×向量（GEMV），但每步仍要把全部权重和历史 KV Cache 从显存读一遍，计算量极小、读取量不变，算术强度低——瓶颈在显存带宽（memory-bound）。连续批处理、KV 量化、投机解码等优化本质都是"少读、摊薄读"。

### （2）FlashAttention 四条结论改错

已知：TTFT 60ms = 排队+输入准备 20ms + Prefill 40ms；Prefill 内部 Attention 25ms、MLP 10ms、其他 5ms。

**三条不可能成立**：
- ①「输入 1000→2000 token，分数矩阵只会翻倍」：分数矩阵是 S×S，序列翻倍则矩阵变 **4 倍**（二次增长）；且 FlashAttention 分块在线 softmax，根本不物化完整分数矩阵。本机证据：[1,16,2048,64] 档显式路径物化 S×S 峰值显存 429184 KiB，SDPA/Flash 仅 36097 KiB（11.9× 省）。
- ③「KV Cache 显存因此减少一半」：KV Cache 大小只取决于 层数×序列长×头数×head_dim×dtype，与注意力算法无关；FlashAttention 不改变 KV Cache 占用。
- ④「输出明显不同，说明算法变了」：FlashAttention 与标准注意力**数学等价**（精确注意力，分块计算+最大值重标定），差异仅在浮点舍入量级；"明显不同"说明实现有 bug，不是算法性质。

**成立的一条**：② Attention 耗时 25→13ms（FlashAttention 减少 HBM 读写，加速合理）。

**新 Prefill = 13 + 10 + 5 = 28ms；新 TTFT = 20 + 28 = 48ms。**

### （3）#05（TODO 1–3）与 #20（TODO 1–4）测试截图

- **05_LLaMA3_Block_Tutorial**：TODO 1–3 补全，测试通过（残差顺序、梯度连通、层堆叠）。截图：`checkin/1-Task1_模型前向与执行分派/results/task1_llama3_block_tests.png`
- **20_FlashAttention_Sim**：TODO 1–4 补全（m/l 初始化、局部分数+全局因果掩码、最大值重标定含全掩码块 −inf 安全处理、指数和与归一化合并），**5 组测试通过**（数值等价/因果/大分数稳定性/工作集代理/输入契约）。截图：`checkin/1-Task1_模型前向与执行分派/results/task1_notebook_tests.png`

## 4.2 学有余力增项 1

### （1）小红的融合账

- 正确前向耗时：20 − (2 − 1) = **19ms**。融合只把 RMSNorm 这一段从 2ms 降到 1ms（省 1ms），占整个前向 1/20 = **5%**，不是"整个前向快 50%"。
- 回本次数：编译准备 300ms ÷ 每次省 1ms = **至少 300 次**。"跑 10 次回本"错——10 次只省 10ms，远不够 300ms 前置成本。

### （2）INF-EXECUTION-DISPATCH：TODO 1–3、执行路径、一致性、首次与稳态

- TODO 1–3 补全（长模式优先匹配、五类能力门槛、按优先级分派+全失败回退 eager 保留拒绝原因），**3 组测试通过**，截图同上 `task1_notebook_tests.png`。
- 工作负载：TinyDecoder 4L/d256（随机权重），prefill seq=128 与 decode seq=1（带 KV，位置 128），float32；预热 5 / 重复 20，CUDA 事件计时。
- **实际执行路径**：torch.compile (inductor)，无回退。**输出一致**：最大绝对差 3.58e-7 ✓。
- **首次准备耗时（含编译）2603ms**；**稳态耗时** prefill 中位 1.81ms（P95 2.44），对比 eager 2.59ms（P95 2.72），稳态加速 1.43×；decode eager 中位 1.29ms（P95 1.45）。
- 编译是固定前置成本：2603ms ÷ (2.59−1.81)ms ≈ 3300 次同形状调用才回本，一次性/低频请求不适合 compile，动态 shape 还会反复重编译。
- 峰值显存 eager 26040 → compile 27319 KiB（+4.9%）；TF32 未启用；60 SMs 不满足 max_autotune_gemm 自动降级（已记录）。

## 4.3 学有余力增项 2

### （1）CUDA Graph 两句话分别错在哪

- 「用了 CUDA Graph 矩阵乘法变快了」：CUDA Graph 降低的是 **CPU 侧 kernel 启动/提交开销**（把一串 launch 录成图一次回放），GPU 上 kernel 本身的执行时间不变，矩阵乘法不会因此变快。收益出现在小 kernel 多、launch-bound 的场景；大 GEMM 本就计算受限，几乎无感。
- 「每次请求长度不一样，录一张图也能一直用」：图在捕获时**固定了形状、内存地址与参数**；序列长度变了原图就不能复用，需要按形状分桶重录或 padding 到固定桶。动态形状正是 CUDA Graph 的适用边界。

### （2）#11 Step 1–3（CPU 候选筛查）+ 固定形状 GPU 对照

- **Step 1–3 CPU 筛查测试通过**（串行估算、候选门槛、边界）。截图：`checkin/1-Task1_模型前向与执行分派/results/task1_cuda_graph_tests.png`
- **本机 GPU 对照**（RTX 5080，fp32，16 步 add+mul 固定形状链，预热 5 / 重复 50，CUDA 事件逐次计时，eager/graph 逐轮交替顺序）：

| 元素数 | eager 中位/P95 (ms) | graph 中位/P95 (ms) | 中位加速 | 一致性 | 每轮 launch 次数 |
| --- | --- | --- | --- | --- | --- |
| 4096 | 0.2300 / 0.3276 | 0.0327 / 0.0436 | **7.04×** | max_err=0 ✓ | eager 32×cudaLaunchKernel vs graph 1×cudaGraphLaunch |
| 65536 | 0.5580 / 0.9745 | 0.0656 / 0.0879 | **8.51×** | max_err=0 ✓ | 同上 |

- 峰值显存两路径一致（4096：82944 B；65536：1311744 B，allocated）；profiler 10 轮计数 320 vs 10 直接印证提交次数差异。
- 解释：本负载单 kernel 设备执行时间远小于提交间隔，属提交受限（launch-bound）；Graph 把每轮 32 次提交降为 1 次回放，故事件时间大幅下降——与（1）一致：快的是提交，不是 kernel 计算。捕获+首次回放 2.41ms（4096 档）是一次性准备成本，需按复用次数摊销。
- **边界**：Step5 官方 measure 模式未运行；notebook read 门禁使用官方既有记录（RTX 5070 Ti，2026-11-10），非本机数据；上表为本机独立脚本证据（`checkin/results_gpu/task1_cuda_graph.json`）。

## 附加发现（非题目要求，如实记录）

- **GPU 不一定比 CPU 快**：同一 TinyDecoder 在 GPU 上 TPOT ~1.9ms、吞吐 ~525 tok/s，比 CPU（0.48ms / 1921 tok/s）更慢——模型极小，kernel launch + 逐词元同步开销主导；执行分派要按工作负载选路径。
- **SDPA/Flash 四档对照**（fp16，预热 5 重复 20）：2.60–10.09× 加速，2048 档显存 11.9× 省，四档全命中 Flash 后端；支撑 4.1(2)① 的二次增长与不物化结论。

## 边界声明

模型为随机权重教学模型（真实 GPU/CPU 计算，无质量意义）；GPU 对照来自独立脚本（`gpu_task1_experiments.py`、`gpu_task1_cuda_graph.py`），非 notebook Step5 官方 v3 工作负载；TF32 未启用；compile/graph 收益只覆盖所测形状与稳态口径。

## 附件（均在 fork 分支 checkin/ 下）

- 截图：`1-Task1_模型前向与执行分派/results/task1_llama3_block_tests.png`、`task1_notebook_tests.png`、`task1_cuda_graph_tests.png`
- 证据：`results_gpu/task1_gpu_experiments.json`、`results_gpu/task1_cuda_graph.json`、`results_gpu/gpu_probe.json`
- 分支：https://github.com/ardentlyhu/hugging-infra/tree/202612-checkin