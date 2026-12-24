# 【202612 Task5 打卡】权重、激活与 KV 低精度执行

- **微信群昵称**：飞鸟（GitHub ID：ardentlyhu）
- **环境**：本地 NVIDIA GPU（RTX 5080 Laptop / 16GB 显存，sm_120）；conda `infra`：Python 3.12.12 / torch 2.11.0+cu128（本任务机制 notebook 与验算在 CPU 执行；4.2 对照为实验设计，标注未实测）
- **系统**：WSL2（Windows + Ubuntu）
- **AI 比例 : 人工比例**：8:2
- **任务题号**：4.1（1）（2）（3）+ 4.2 + 4.3——选择第 4 档：4.1 + 4.2 + 4.3 全部完成
- **当前卡点**：无。7 个机制 notebook（25/40/53/41/54/82/83）已补全 TODO 并跑通 CPU 测试（截图见附）；4.2 的 2×2 真实后端对照按 issue 允许提交设计并标注「未实测」。
- **教程**：DataWhale 社区 [hugging-infra](https://github.com/datawhalechina/hugging-infra)，本任务对应 [06 量化推理与部署](https://github.com/datawhalechina/hugging-infra/blob/main/topic_discussion/inference_optimization/06_quantized_inference_and_deployment.md)。

---

## 4.1 最小打卡

### （1）分支与衔接表

| 对象或手段 | 主要瓶颈／主要减少什么 | 不能替代什么 | 至少一个验证指标或直接证据 |
| --- | --- | --- | --- |
| 权重量化 | 权重驻留与参数读取带宽；减少权重字节（如 W8A16/AWQ 产物） | 不能减少 KV 随上下文的增长，也不能降低激活计算成本 | 产物身份/质量门禁 + 目标加载器实际装载足迹 + 配对请求 TPOT |
| 激活与计算低精度 | 计算吞吐（compute-bound 的 prefill/大批量）；降低矩阵计算成本（FP8/INT8） | 不能减少权重与 KV 的驻留字节 | 含转换/缩放/输出处理的完整调用内核计时 + 回退日志 + 同协议服务对照 |
| 分页分配与生命周期管理 | KV 碎片与预留浪费；提高显存利用率、支持共享 | 不能降低任何数据的位宽，也不能减少重复计算 | 分配/回收账本、碎片与 OOM/抢占次数、容量利用率 |
| Prefix Cache 前缀复用 | 重复的 prefill 计算；降低命中请求的 TTFT | 不能减少 decode 每步读取的历史 KV，也不能减少 KV 驻留 | 命中/复用词元数与引用轨迹 + 配对请求 TTFT |
| KV Cache 量化 | KV 驻留容量与 decode 每步历史读取带宽；减少状态字节 | 不能减少权重字节，也不能减少 prefill 计算 | 实际状态字节账本（含 scale 与残留窗口）+ 恢复误差/质量门禁 + TPOT |

**为什么三者都不能单独证明 Decode 一定变快？** Decode 单步时间取决于每步实际读取的字节、实际走的内核与新增开销，而不是文件或理论位宽：①「文件更小」不等于设备在用低比特内核——执行时可能先反量化回浮点再走普通矩阵乘，省了容量却增加转换成本（教程 06）；②「前缀已命中」省的是 prefill 重复计算，decode 每步仍要读取全部历史 KV（含复用前缀），读取量不变（Task3 结论）；③「KV 位宽已降低」只有内核真正按打包表示读取、且恢复/反量化开销被覆盖时才变成延迟收益——教程构造反例：驻留 4→1.2 GiB，但读取+注意力 2 ms 加恢复 1 ms 后反而 2.2 ms。容量与延迟可以朝不同方向变化，必须沿各自执行路径回到同一任务与请求协议复测。

### （2）54 号 KV Cache 量化 Step4 CPU 练习

测试已通过（截图 `results/task5_kv_cache_tests.png`，原文同名 .txt；机制测试覆盖量化轴、追加状态、窗口边界与字节账本）。结合代码：

1. **量化轴与 scale 形状**：K 用 per-channel——沿 **token 维（dim=-2，keepdim）**聚合 absmax，scale 形状 **[batch, heads, 1, head_dim]**，即每个 head_dim 通道一个 scale、段内所有 token 共享；V 用 per-token——沿 **head_dim 维（dim=-1，keepdim）**聚合，scale 形状 **[batch, heads, tokens, 1]**，每 token 独立。两者 scale=absmax/qmax 并 clamp_min(eps)（全零通道仍为有限正数）；教学 qmax=7（有符号 4-bit 范围），码值以 int8 容器保存、不打包。
2. **残留窗口转存与按序读取**：append_and_partition 把旧残留与新 token 沿 token 维拼接，flush_tokens=max(0, 窗口总 token − residual_length)；只把**最旧的 flush_tokens 个 token** 本轮量化成新分段对（K per-channel、V per-token）追加进分段列表，已量化分段绝不重写；最新 residual_length 个 token 留在高精度残留并 .clone() 拥有独立存储。read_state 按追加顺序逐段 restore(q,s)=q.to(s.dtype)*s，沿 token 维 cat 后再拼 residual.float() 尾部——Attention 即按原顺序读到完整历史；临时完整浮点 K/V 不计入持久账本。
3. **理论打包 vs 实际字节**：logical_state_bytes = 码容器字节（int8 容器每码 1 字节，尽管 code_bits=4）+ fp32 scale 元数据 + 高精度残留；minimum_packed_state_bytes 把码按 ceil(numel×4/8) 理论打包（码字节减半），scale 与残留仍高精度。physical_storage_bytes 按 (device, data_ptr) 去重取 untyped_storage().nbytes()——若张量是大缓冲区的视图或分配器超额分配就会与 logical 不同（本实现残留 clone 自有存储，两者相等）。小分段时元数据可能反超节省（如 ones(1,1,1,1)：2 码字节+8 scale 字节=10 > 原始 8 字节）。**缓存变小仍可能不加速**：每步读取要加状态恢复/反量化开销，残留窗口与元数据也需要读——教程构造反例：驻留 4→1.2 GiB，但读取+注意力 2 ms 加恢复 1 ms 反而 2.2 ms；容量收益与生成延迟朝不同方向变化。

### （3）组合场景判断

**监控报告自相矛盾，先补证再谈扩并发。** 两处硬伤：① 表示不一致——A 的 P0、P1 是 FP16 KV，服务默认切到 INT8 后 B「直接命中复用」，但前缀复用要求缓存表示（精度/scale）一致（Task3 4.2(2)）：要么命中是误报（B 实际读的仍是 FP16，监控的 INT8 标签失真），要么发生过转换（与「无换入、重算」矛盾）。② 引用计数矛盾——B 仍在 Decode 且每步读 P0、P1，就仍持有活动引用，引用计数不可能降为 0；「归 0 立即回收」与「B 继续读取且无换入/重算/重分配」不能同时为真，必有一处统计失真，否则就是读已回收内存的正确性事故。

**扩大并发前要核对**：逐块表示标签（dtype/scale 元数据）与命中匹配日志；引用计数生命周期轨迹（A 释放、B 保留是否记账正确）；实际容量账本（理论打包字节 vs 实际驻留，含 scale 与高精度残留窗口）；恢复/读取内核路径与回退日志；质量检查（数值误差、实际输出长度与停止原因、长上下文信息利用）。

**至少比较三项**：(a) 命中与表示一致性证据（块 dtype + 引用轨迹）；(b) 实际驻留/峰值显存账本；(c) 同协议请求质量 + TPOT/TTFT（含输出长度与停止原因）。

**判定**：表示一致、引用自洽、质量过预声明门禁、且匹配负载下 TPOT/显存确有改善 → 值得继续复测扩并发；出现跨精度「命中」、引用归 0 仍被读、质量退化或提前停止、显存读数与账本不符 → 先暂停，修复监控/实现并补证。

## 4.2 学有余力增项一：前缀复用 × KV 量化 2×2 对照（实验设计，未实测）

**未实测声明**：目标后端对「低精度 KV × Prefix Cache」组合的支持情况未在本机验证，按 issue 允许只提交设计、预期观测与判定规则。

- **固定量**：同一模型（如 Qwen3-8B）、同一请求集（RAG 式共享长前缀 + 各自后缀）、同一生成参数与到达顺序；浮点基线先跑通。
- **四组**：B0=FP16 KV+APC 关；B1=FP16 KV+APC 开；Q0=低精度 KV（如 FP8）+APC 关；Q1=低精度 KV+APC 开。
- **每组记录**：实际缓存表示（后端 cache dtype/scale 配置日志与块元数据）、前缀命中/复用证据（命中词元数、块引用轨迹）、缓存容量/峰值显存（cache 账本 + 设备峰值）、请求质量与失败（对 FP 基线的输出差异、停止原因、错误数）、TTFT/TPOT/吞吐。
- **预期观测**：B1 相对 B0 的 TTFT 下降（省 prefill 重算），TPOT 基本不变；Q0 相对 B0 峰值显存下降，TPOT 视恢复内核可能改善或退化；Q1 叠加两者，但需防跨精度命中误报。
- **判定规则**：预声明质量门禁与匹配协议；任一组出现表示不一致命中、引用异常或质量退化即判该组无效并补证；后端不支持组合则记录 unsupported，不伪造数据。

**归因**：前缀复用收益看 **B0 vs B1**（高精度下开/关 APC），并在 Q0 vs Q1 复核低精度下是否保持；量化收益看 **B0 vs Q0**（APC 同关），并在 B1 vs Q1 复核。**Q1 相对 B0 同时改了 KV 表示与 APC 两个因素，还可能有交互效应**（如量化改变命中判定），不能把全部变化归因于 KV 量化。

## 4.3 学有余力增项二：三条路线选一条——选 C（KV 路线）

**1. 选路线**：选 **现场 C｜KV 路线**。RAG 长上下文 + 共享前缀的瓶颈是 **KV 驻留容量与 decode 每步历史读取带宽**：浮点 KV 载荷约 4 GiB，量化后 1 GiB + 0.2 GiB 元数据/残留窗口 = 1.2 GiB，约 3.3× 容量收益，直接作用于该瓶颈。权重路线减少的是参数驻留/读取，不改变每个新词元的 KV 增长量（教程 06 反例：权重压到 5 GiB 后 KV 再增 3 GiB 仍超预算）；激活与计算路线降低矩阵计算成本，但不减少 KV 驻留与每步历史读取。两者都不能替代 KV 路线。

**2. 写代价**：
- 新增成本：**缩放元数据 + 高精度残留窗口的额外驻留（0.2 GiB）与状态恢复/反量化内核开销**（可能含额外临时张量）。观察：实际状态字节账本（理论打包 vs 实际驻留）、恢复/读取内核计时、设备峰值显存。
- 质量风险：**恢复误差随长上下文累积，远处信息利用退化**。观察：长上下文针检索/长文 QA 质量门禁、数值误差日志、对 FP 基线的实际输出长度与停止原因比对（防「提前结束导致总时间下降」的假收益）。

**3. 标证据**：已有数值「浮点 KV 载荷约 4 GiB → 量化载荷约 1 GiB + 0.2 GiB 元数据/窗口」属于 **CPU 机制／静态账本层**（CPU 练习记录，单位 GiB，比较对象是同一工作负载的浮点 vs 量化状态字节）。它能支持：机制正确性与约 3.3× 的理论容量缩减；不能支持：目标 GPU 后端真的以该表示存储/读取 KV、恢复内核的实际成本、服务级 TPOT/显存收益（教程构造反例 2→2.2 ms 说明容量与延迟可反向）。**下一个要补的字段**：目标后端的实际 KV 块 dtype/scale 配置日志 + cache 账本的实际分配字节（含元数据与残留窗口）——来自尚未回答的问题「目标 GPU 后端是否真用低精度 KV、实际驻留多少」，而不是「再测一下速度」。

**4. 定下一步**：最该补 **GPU 加载／后端表示证据（加载器层）**。前序 CPU 机制层已足够（机制跑通、恢复误差有记录），但「目标后端实际 KV 表示」这一层缺失：内核与服务证据都必须建立在确认的表示之上，否则测到的可能是回退路径。先确认后端配置真正启用量化 KV、账本字节与预期一致，再进入内核计时与同协议服务对照；若后端不支持该 KV 格式，回配置/产物层换路径，不硬测。

---

## 附：机制 notebook 实测证据

7 个 notebook 均在 WSL2 conda `infra`（Python 3.12.12 / torch 2.11.0+cu128，CPU）逐 cell 执行，TODO 补全后测试全部通过；输出已写回 ipynb。脚本 `fill_and_run_task5.py`、渲染 `render_task5.py`、改动范围核对 `verify_task5.py`、答案独立验算 `verify_task5_answers.py` 均在本目录。

| notebook | 补全 TODO（骨架 cell8） | 测试输出原文 |
| --- | --- | --- |
| 25_W8A16（4 处） | 对称/非对称 qparams、尾组分组、反量化前向 | ✅ W8A16 机制测试通过：qparams、粒度、尾组与反量化前向均已验证。 |
| 40_GPTQ/AWQ（3 处） | Hessian 对角/激活 RMS、AWQ 显著通道掩码、未保护权重 scale | ✅ GPTQ/AWQ 机制测试通过：统计、分组、显著通道、误差代理与 artifact 均已验证。 |
| 53_SmoothQuant（3 处） | 逐通道范围与 s=act^α/w^(1−α)、等价迁移、alpha 择优 | ✅ SmoothQuant 机制测试通过：范围统计、等价迁移、误差转移与 alpha 选择均已验证。 |
| 41_FP8（3 处） | absmax 缩放、e4m3/e5m2 格式舍入、运行时路径 gate | ✅ FP8 运行时机制测试通过：scale、格式舍入、误差和路径 gate 均已验证。 |
| 54_KV_Cache（3 处，issue 必做） | K per-channel / V per-token 量化、残留窗口 flush | ✅ KV Cache 策略测试通过：量化轴、追加状态、窗口边界与字节账本均已验证。 |
| 82_Artifact_Eval（3 处） | 候选契约、质量/证据门禁、加载与显存决策 | 测试通过：候选契约、数据与质量证据、真实加载决策相互一致。 |
| 83_Serving_Profile（3 处） | 部署血缘、Profile/SLO 契约、方向化主指标择优 | ✅ 部署血缘、Profile 契约和方向化 SLO 选择均已验证。 |

终端风格截图（含真实输出，本目录 `results/`）：task5_w8a16 / task5_gptq_awq / task5_smoothquant / task5_fp8_runtime / task5_kv_cache / task5_artifact_eval / task5_serving_profile 各 _tests.png + 同名 .txt（逐张目检，内容真实无乱码）。

**改动范围核对**：`verify_task5.py` 对比 git HEAD 逐 cell 检查——7 本仅骨架 cell8 的 ???/raise/守卫行被替换为实现，参考实现 cell（25/54 为 cell13，其余 cell12）source 逐字未动且未执行；未执行 cell 的 outputs/execution_count 与 HEAD 一致；benchmarks/ 无新增文件。`verify_task5_answers.py` 独立重算 4.3 三组构造数值（11>10/8≤10；1.1>1.0、融合 0.7<1.0；1.2 GiB、4/1.2≈3.33×、2.2>2.0 ms）全部 PASS。

**边界声明**：25/41 Step5 仅执行纯配置 cell（dry_run），5.2/5.3 未执行（dry_run 也写结果 JSON，real_gpu 需 Q-CUDA-MECHANISM 预检）；40/53/54 Step5 仅执行纯配置 cell，5.2/5.3 未执行（读代码确认 dry_run 也无条件写 OUTPUT_PATH，real_gpu 需 LLM Compressor/Transformers 与模型下载）；82/83 Step5 执行只读 prepare 预检（上游真实结果缺失→ready=False，后续 pending/skipped/blocked 均为真实输出），measure/close 未执行、未启动 vLLM、未写任何 JSON。67 号无 TODO 未动。全部参考 cell 未执行未改动，未伪造输出。
