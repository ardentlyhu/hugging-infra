# 【202612 Task1 打卡】模型前向、融合与执行分派

- **微信群昵称**：飞鸟（GitHub ID：ardentlyhu）
- **环境**：本地 NVIDIA GPU
- **系统**：WSL2（Windows + Ubuntu）
- **关键信息**：RTX 5080 Laptop GPU / 16GB 显存（16303MiB，sm_120，60 SMs），驱动 615.73 / CUDA UMD 13.4；conda `infra`：Python 3.12.12 / torch 2.11.0+cu128
- **AI 比例 : 人工比例**：8:2
- **任务题号**：4.1（1）（2）（3）+ 4.3（1）（2）（3）；4.2 扩展二未选做
- **当前卡点**：官方 `INF-CUDA-MECHANISM` Profile 未注册，notebook Step5 `real_gpu` 门禁未过；GPU 对照用独立脚本完成（同机制、不同工作负载身份，已标注）。

---

## 4.1 最低打卡

### （1）固定小张量单层前向手算（真实 GPU 执行）

配置：batch=1 / seq=8 / d=64 / heads=4 / float32 / cuda:0，固定 seed。逐步记录（完整 trace 见 `results_gpu/task1_gpu_experiments.json` Part A）：

| 步骤 | 形状 | dtype / device |
| --- | --- | --- |
| ln1 | [1,8,64] | float32 / cuda:0 |
| qkv_projection | [1,8,192] | float32 / cuda:0 |
| q_k_v_split（transpose 后） | [1,4,8,16] | float32 / cuda:0 |
| qk_scores（QKᵀ/√d） | [1,4,8,8] | float32 / cuda:0 |
| softmax_attn（因果掩码后 @V） | [1,4,8,16] | float32 / cuda:0 |
| merge_heads | [1,8,64] | float32 / cuda:0 |
| out_projection | [1,8,64] | float32 / cuda:0 |
| residual_1 | [1,8,64] | float32 / cuda:0 |
| ln2 | [1,8,64] | float32 / cuda:0 |
| ffn_expand_gelu（4× 展开） | [1,8,256] | float32 / cuda:0 |
| ffn_contract | [1,8,64] | float32 / cuda:0 |
| residual_2_output | [1,8,64] | float32 / cuda:0 |

正确性：显式 softmax(QKᵀ/√d)V 与 `F.scaled_dot_product_attention` 输出最大绝对差 **4.86e-5**（fp32，一致 ✓）。链路：输入投影 → Attention → 残差 → FFN → 残差 → 输出投影，两次残差保持主干梯度/数值通路，LayerNorm 在子层前（Pre-LN）。

### （2）eager / compile 候选卡（真实 GPU 实测）

| 字段 | 值 |
| --- | --- |
| 工作负载 | TinyDecoder 4L/d256（随机权重），prefill seq=128 与 decode seq=1（带 KV，位置 128），float32 |
| 预热 / 重复 | 5 / 20，CUDA 事件计时 |
| eager 延迟 | prefill 中位 2.59ms（P95 2.72）；decode 中位 1.29ms（P95 1.45） |
| compile 延迟 | prefill 中位 1.81ms（P95 2.44），**稳态加速 1.43×** |
| 输出一致性 | 最大绝对差 3.58e-7 ✓ |
| 峰值显存 | eager 26040 KiB → compile 27319 KiB（+4.9%，编译产物略增） |
| 实际执行路径 | torch.compile (inductor)，无回退 |
| 首次调用（含编译） | **2603ms**，约为 eager 单次（2.59ms）的 **1005×** |
| 环境备注 | TF32 未启用（inductor 提示）；60 SMs 不满足 max_autotune_gemm（自动降级，已记录） |

**为什么 compile 不适合一次性执行**：编译是固定前置成本（本例 2.6s），只有高复用稳态才能摊薄——稳态 1.43× 收益需要约 2.6s ÷ (2.59−1.81)ms ≈ **3300 次**同形状调用才回本。一次性/低频请求付全部编译成本却拿不到收益，还可能因动态 shape 反复重编译。这与仓库正式结论一致（执行分派：1/32 Token 仅适合高复用稳态编译，256/1024 回退 eager）。

**Attention 路径候选（Part B，fp16，CUDA 事件，预热 5 重复 20）**：

| 形状 [B,H,S,D] | 显式中位 (ms) | SDPA 中位 (ms) | 加速 | 峰值显存 显式→SDPA (KiB) | 最大绝对差 | Flash 后端 |
| --- | --- | --- | --- | --- | --- | --- |
| [1,4,256,64] | 0.100 | 0.023 | 4.34× | 11584→10117 | 0.00195 ✓ | 命中 |
| [1,8,512,64] | 0.317 | 0.068 | 4.68× | 24576→12561 | 0.00195 ✓ | 命中 |
| [1,8,1024,128] | 0.310 | 0.119 | 2.60× | 70272→22177 | 0.00195 ✓ | 命中 |
| [1,16,2048,64] | 2.497 | 0.247 | **10.09×** | 429184→36097（**11.9× 省**） | 0.00195 ✓ | 命中 |

显式路径物化 S×S 分数矩阵（二次增长），SDPA/Flash 分块在线 softmax 不物化全矩阵——序列越长收益越大，与 20 号 Step1–3 的工作集分析一致。

### （3）Notebook 练习（两个都完成，超出"任选其一"）

- **20_FlashAttention_Sim** Step4 TODO1–4：m/l 跨分块状态初始化、局部分数 + 全局位置因果掩码、最大值重标定（含全掩码块 −inf 安全处理）、指数和与归一化输出合并。**5 组测试通过** ✅（数值等价/因果/大分数稳定性/工作集代理/输入契约）。
- **INF-EXECUTION-DISPATCH** Step4 TODO1–3：长模式优先匹配、五类后端能力门槛（模式/dtype/设备/序列上限/动态 shape）、按优先级分派 + 全失败回退 eager 并保留拒绝原因。**3 组测试通过** ✅。
- 截图见附件 `results/task1_notebook_tests.png`；关键 cells 已写回 notebook（含输出）。

## 4.3 扩展三

### （1）eager / compile / SDPA / FlashAttention 的工作负载分工

| 路径 | 适合的工作负载 | 本机证据 |
| --- | --- | --- |
| eager | 一次性/低频、动态 shape、调试与正确性基线 | 单次 2.59ms，无编译成本 |
| compile | 高复用稳态、固定形状批处理 | 稳态 1.43×，但需约 3300 次回本 |
| SDPA（自动分派） | 通用 Attention 默认入口，按 dtype/形状选后端 | 四档全命中 Flash，2.6–10.1× |
| FlashAttention | 长序列、显存敏感（分数矩阵不物化） | 2048 档显存降 11.9× |

### （2）两句断言为什么不成立

- **"compile 一定比 eager 快"**：本例首次调用 2603ms vs eager 2.59ms（约 1005× 慢）；动态 shape 触发重编译、小算子 launch-bound 时收益消失。仓库正式结果也显示 256/1024 Token 档回退 eager。
- **"SDPA 在任何环境都会命中 FlashAttention"**：命中取决于 dtype、head_dim、设备能力、掩码形式与后端版本；不满足时回退 efficient/math 路径。本机四档恰好全命中（fp16、hd 64/128），但脚本记录了回退检查逻辑，换 dtype/形状需重验——"默认选 SDPA"不等于"保证 Flash"。

### （3）下一项单点改动与验证计划

**改动**：把 compile 候选的形状矩阵扩到 1/32/256/1024 Token（复现仓库"短序列回退 eager"边界），其余条件不变。
**验证**：同工作负载配对，输出 allclose 一致性 → CUDA 事件中位/P95 → 峰值显存 → 记录实际路径与回退原因；只有净收益为正且一致性通过才接受该档 compile。

## 附加发现：GPU 不一定比 CPU 快（Part D）

同一 TinyDecoder 在 GPU 上：TTFT 1.6–1.9ms、TPOT ~1.9ms、E2E ~60ms、吞吐 ~525 tok/s——**比 CPU（TPOT 0.48ms / 1921 tok/s）更慢**。原因：模型极小，每步解码的 kernel launch + 逐词元同步/主机传输开销远超计算本身；GPU 优势要在更大工作负载才显现（Part B 2048 档 10×）。这正说明"执行分派"要按工作负载选路径，也说明本基线协议含逐词元同步，真实服务会用流水线避免。输入长度扫描在 GPU 上 TTFT 几乎平坦（launch 开销主导），与 CPU 档的计算主导增长形成对照——两个档位各自成立，不可跨档外推。

---

**边界声明**：模型为随机权重教学模型（真实 GPU/CPU 计算，无质量意义）；GPU 对照来自独立脚本（`gpu_task1_experiments.py`），非 notebook Step5 官方 v3 工作负载（官方 Profile 门禁未过）；TF32 未启用；compile 收益只覆盖所测形状与稳态口径。

**附件**：`results/task1_notebook_tests.png`（两个 notebook 测试通过）、`results_gpu/task1_gpu_experiments.json`（Part A–D 完整证据）、`results_gpu/gpu_probe.json`（环境探针）。
