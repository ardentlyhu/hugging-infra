# 【202612 Task6 打卡】目标负载复测与方案采用 + 总结

- **微信群昵称**：飞鸟（GitHub ID：ardentlyhu）
- **环境**：本地 NVIDIA GPU（RTX 5080 Laptop / 16GB 显存，sm_120）；conda `infra`：Python 3.12.12 / torch 2.11.0+cu128（机制 notebook 与验算在 CPU 执行；4.3 为实验设计，标注未实测）
- **系统**：WSL2（Windows + Ubuntu）
- **AI 比例 : 人工比例**：8:2
- **任务题号**：4.1 + 4.2 + 4.3 + 4.4——选择第 4 档全做
- **当前卡点**：无。
- **教程**：DataWhale 社区 [hugging-infra](https://github.com/datawhalechina/hugging-infra)。成果分支：[ardentlyhu/hugging-infra @ 202612-checkin](https://github.com/ardentlyhu/hugging-infra/tree/202612-checkin)。

---

## 4.1 回看并补齐 Task0～5

**教程更新检查**：与上游 main 对比（基线 1230633f），推理优化主线文档（topic_discussion/inference_optimization）与 Task0–5 所用机制 notebook 均无变化；仅 05_LLaMA3_Block_Tutorial.ipynb 小幅修订（+2/−5 行），不影响 Task1 结论；新增内容以后训练开放项目（X01–X03）与工具/文档为主。无漏项需补做。

| Task | 已完成的最小任务或证据链接 | 我现在能回答的核心问题 | 一个遗留问题 |
| --- | --- | --- | --- |
| Task0 | [issue 361 打卡](https://github.com/datawhalechina/hugging-infra/issues/361#issuecomment-7672160830)；[材料](https://github.com/ardentlyhu/hugging-infra/tree/98ec04be/checkin/0-Task0_推理请求与测量基线) | 一次请求的测量基线怎么立：TTFT/TPOT/吞吐各测哪段、预热与重复怎么声明 | 暂无 |
| Task1 | [issue 362 打卡](https://github.com/datawhalechina/hugging-infra/issues/362#issuecomment-7773232898)；[材料](https://github.com/ardentlyhu/hugging-infra/tree/98ec04be/checkin/1-Task1_模型前向与执行分派) | 模型前向与执行分派：算子分派、CUDA Graph 为什么能减 launch 开销、本机对照怎么做 | 暂无 |
| Task2 | [issue 363 打卡](https://github.com/datawhalechina/hugging-infra/issues/363#issuecomment-7859144469)；[材料](https://github.com/ardentlyhu/hugging-infra/tree/98ec04be/checkin/2-Task2_自回归生成与投机验证) | 自回归生成与投机验证：候选预算、接受率与临时 KV 回退怎样共同决定收益 | 暂无 |
| Task3 | [issue 364 打卡](https://github.com/datawhalechina/hugging-infra/issues/364#issuecomment-7951355723)；[材料](https://github.com/ardentlyhu/hugging-infra/tree/98ec04be/checkin/3-Task3_KV分页管理与前缀复用) | KV 分页与前缀复用：容量账本、块表/引用计数、前缀命中的完整条件 | 37 号 Step5 真实服务实验未跑（需已启动 backend） |
| Task4 | [issue 365 打卡](https://github.com/datawhalechina/hugging-infra/issues/365#issuecomment-8035561264)；[材料](https://github.com/ardentlyhu/hugging-infra/tree/98ec04be/checkin/4-Task4_请求准入连续组批与阶段调度) | 准入/连续组批/阶段调度：槽位+KV+词元预算三条件、迭代边界补位、decode 保护与分块预填充 | 70 号真实 vLLM 服务基准未跑（需启动服务） |
| Task5 | [提交 98ec04be](https://github.com/ardentlyhu/hugging-infra/commit/98ec04be09fd138d96c4c25cddf99999bda7d29e)；[材料](https://github.com/ardentlyhu/hugging-infra/tree/98ec04be/checkin/5-Task5_权重激活与KV低精度执行)（issue 366 打卡评论待手动发） | 按瓶颈选低精度分支：权重/激活/KV 各减什么、证据分层（产物→加载→内核→服务）、容量≠延迟 | 4.2 的 2×2 对照未实测（已交设计，issue 允许） |

## 4.2 本月学习总结

### （1）一表：一次请求从到达到结束

TTFT 覆盖「到达 → 首个 Token」；TPOT 覆盖「Decode 阶段相邻 token 间隔」。

| 环节 | 发生了什么 | 挂上的优化手段（Task） |
| --- | --- | --- |
| 到达 | 请求进入等待队列，测量起点 | 测量基线与口径声明（Task0） |
| 排队 / 准入 | 槽位 + KV 容量 + 词元预算三条件联合检查；分配物理块 | 准入与迭代预算（Task4）；分页分配/容量账本（Task3） |
| Prefill | 处理未缓存输入，写 KV | 前缀复用跳过命中块重算（Task3）；分块预填充保护 decode（Task4）；权重/激活低精度加速矩阵（Task5）；前向分派与 CUDA Graph（Task1） |
| 首个 Token | 预填充完成采样首词元，**TTFT 终点** | 上述手段共同决定 TTFT |
| Decode | 逐词元自回归，每步读全部历史 KV | 连续批处理迭代边界补位（Task4）；投机解码候选+验证（Task2）；KV 量化减每步读取（Task5）；分页+前缀共享（Task3） |
| 结束 | 释放活动引用，块回收或留作前缀缓存 | 引用计数与生命周期管理（Task3）；**TPOT 统计区间结束** |

### （2）两条跨模块约束

1. **可用 KV 块怎样约束准入与批次**：准入不是只看槽位——Task4 的准入公式 required_blocks ≤ free_kv_blocks 直接依赖 Task3 的容量账本；批次上界取槽位/KV/词元/SLO/后端五类上界的最小值，KV 上下文越长 binding 越紧。先按队列选完才发现没空间写 KV，只能回退/抢占，浪费调度与计算。
2. **候选预算与接受/回退怎样影响临时 KV 状态**：Task2 投机解码为候选 token 预写 KV，拒绝后临时状态必须截断回退，且要走 Task3 的缓存管理接口（不能绕过引用计数直接覆盖）；候选预算越大，临时 KV 占用越多，挤占 Task4 的准入容量与迭代预算——接受率不足时收益为负。

### （3）三种手段的收益、代价与决策顺序

- **前缀复用**：减少 prefill 重复计算（TTFT）；新增热前缀驻留、引用计数与命中验证成本；用命中词元数 + 配对 TTFT + 质量检查验证。
- **KV 量化**：减少 KV 驻留与每步读取字节；新增 scale 元数据/残留窗口驻留、恢复内核开销与长上下文质量风险；用实际状态字节账本 + 恢复误差/质量门禁 + TPOT 验证。
- **连续批处理**：减少槽位闲置、提高吞吐；单步时间可能变长、调度复杂度上升；用吞吐 + 每请求生成间隔 + 尾延迟验证。

决策顺序一行：**候选声明 → 固定比较条件 → 配对执行 → 统计 → 质量／失败／资源与性能门槛 → accept / tune / reject**。

### （4）自己的收获

三点最重要的认识：
1. **容量和延迟是两本账**：文件更小、前缀命中、KV 位宽降低都不能单独证明 decode 变快——驻留 4→1.2 GiB 的同时单步可以 2→2.2 ms（Task5 构造反例）。
2. **证据分层，结论不能跨层**：CPU 机制/静态产物 → GPU 加载 → 隔离内核 → 服务请求，每层只支持该层的结论；「再测一下速度」之前先问「表示/加载确认了吗」（Task5 4.3、Task4 70）。
3. **监控必须自洽**：跨精度「命中」、引用计数归 0 却仍被读取，都是硬矛盾；先修证据再谈优化，否则扩并发只是放大错误（Task5 4.1(3)、Task3 引用计数）。

下次准备继续解决的问题：在真实 backend 上把 Task5 的 2×2（前缀复用 × KV 量化）对照实测出来，把「未实测」设计变成服务证据。

## 4.3 复合场景实验（实验设计，未实测）

**未实测声明**：以下为设计、预期观测与判定规则，不虚构加速结果。场景采用 issue 参考场景（RAG 共享长前缀，并发提高后 KV 池近上限；开 Prefix Cache 后 TTFT 改善但热前缀驻留增加；再开大候选预算投机解码后短请求 TTFT P95 变差、长请求 TPOT 无改善）。

**1. 目标与基线**：固定模型（Qwen3-8B）、请求集（共享系统提示+文档前缀+各自问题，按长度分桶）、采样与停止规则、到达顺序；预声明门槛：质量（对 FP 基线输出一致性/结构化字段检查）不下降、峰值显存 ≤ 预算（本机 16GB 内留工作区余量）、TTFT P95 / TPOT / 吞吐目标值由基线测量后写入配置；冷缓存与热缓存分开；声明预热轮次、≥3 轮交替重复与每桶样本量。

**2. 拆成三个子问题**（现象 → 可能瓶颈 → 需要的证据 → 对应 Task → 候选动作）：
- 并发提高后排队/驱逐 → KV 容量不足 → cache 账本、驱逐日志、准入阻塞原因（slot/kv/budget 哪个 binding）→ Task3/4 → 先核容量账本，再决定 KV 量化或并发上限。
- 开 Prefix Cache 后 TTFT 改善但热前缀驻留增加 → 前缀驻留与可用块的权衡 → 命中词元数、块引用轨迹、驻留字节 → Task3 → 淘汰策略/驻留上限，观察命中与容量的联动。
- 大候选预算投机解码使短请求 TTFT P95 变差、长请求 TPOT 无改善 → 候选 prefill/验证挤占迭代预算与临时 KV、接受率不足 → 接受率、每轮词元构成（prefill/decode/候选）、临时 KV 占用、每轮时间 → Task2/4 → 缩小候选预算/自适应候选 + decode 保护。

**3. 处理顺序**：① 先确认测量与正确性（基线可复现、监控自洽：表示标签与引用计数无矛盾）→ ② 容量与准入证据（子问题1，硬约束）→ ③ 前缀驻留权衡（子问题2）→ ④ 投机解码预算（子问题3，其收益依赖前两步稳定）→ ⑤ 最后做组合复测。理由：正确性是一切比较的前提；容量是硬约束；投机解码在容量/调度不稳时测不出真实收益。

**4. 实验组**：G0 基线（FP16 KV、APC 关、无投机）；G1 单变量（仅开 APC）；G2 单变量（仅 KV 量化）；G3 单变量（仅小候选预算投机解码）；G4 最终组合（按证据选定的组合，显式声明为组合组）。单变量组相对基线只改一个主要因素，其余条件（模型/请求集/采样/到达/预热/重复）完全一致；多轮交替执行，保留失败与超时。

**5. 记录与收口**：按相同长度桶与统计口径比较；保留质量、失败、显存、TTFT、TPOT、吞吐及缓存/调度证据（命中、引用、每轮构成）；结论声明适用的输入长度与并发范围；样本不足只描述当前样本，不把小样本 P95 当稳定生产结论。**accept** 保留配置、来源与可恢复基线；**tune** 写明已通过/未通过/未评估项，修复或补证后重测；**reject** 保留失败原因与原基线，修复后换新标签复测。

## 4.4 可选扩展：分布式推理 + 遗留问题登记

### 分布式推理（CPU 机制证据，非多卡实测）

补全并跑通 81_Distributed_Inference_Project（阶段成本/路由/迁移决策 3 TODO）与 PAR-REPLICA_Serving_Replica_Routing（副本选择 3 TODO），26_Parallel_Strategy_Decision_Framework 无 TODO 原样执行全部断言通过。要点：

1. **PD 分离的交接成本要进账本**：81 的阶段成本 = prefill + decode + 模型内通信 + 流水线惩罚；PD 形态另加 handoff_bytes = prompt × kv_bytes_per_token、handoff_ms = base + bytes/带宽。算例：r0(128,64) 非 PD 2.62 ms，PD 加 2048 B 交接（0.2 + 2048/1024 = 2.2 ms）后 4.82 ms——分离减少争用但新增交接，与 Task5「拆分不消除容量约束」一致。
2. **副本路由的局部性要让位于负载**：PAR-REPLICA 的 locality_aware 先会话粘连后前缀命中，但候选须满足 max(到达, 副本可用) ≤ 最短队列 + δ，否则 queue_fallback。算例 u=[20,5]、前缀在副本0：δ=20 命中局部性，δ=5 回退最短队列——前缀收益不能以排队失控为代价（呼应 Task4 等待目标）。
3. **决策三路径与证据分层**：81 的候选筛选 makespan ≥ 基线 → reject；有改善但 imbalance 或 comm/makespan 超限 → tune；改善且双达标 → ready_for_gpu。算例 2 副本 least_loaded：3.93 → 2.62 ms（1.5×），imbalance 0.6667 ≤ 0.8、comm 占比 0.0344 ≤ 0.05 → ready_for_gpu。注意这只是 CPU 模拟成本假设下的结论，下一层才是 GPU/真实集群证据。
4. **并行组合不是名字相乘**：26 校验仅独立轴才相乘（TP4×PP2×DP2=16 ranks，8 ranks 不足）；EP>1 需 MoE；Replica 与训练 DP 角色冲突；通信账本同 256 MiB 载荷一次大消息 2.505 ms vs 8 次小消息 2.54 ms——同载荷高频小消息多付延迟。容量账本 13+4+2=19 GiB ≤ 24（余 5），22+5+2=29 > 24（缺 5）。

### 遗留问题登记

| 来源 | 遗留 | 补证条件 |
| --- | --- | --- |
| Task3 | 37 号 Step5 真实服务实验未跑 | 已启动推理 backend |
| Task4 | 70 号真实 vLLM 服务基准未跑 | 启动 vLLM 服务 |
| Task5 | 4.2 的 2×2（前缀×KV量化）未实测 | 后端支持组合 + GPU |
| Task5 | issue 366 打卡评论待主人手动发 | 主人手动 |
| Task6 | 4.3 复合场景为设计未实测；81/PAR-REPLICA 真实 GPU 段未跑 | 真实 backend/多卡 |

---

## 附：机制 notebook 实测证据

3 个 notebook 均在 WSL2 conda `infra`（Python 3.12.12 / torch 2.11.0+cu128，CPU）逐 cell 执行；输出已写回 ipynb。脚本 `fill_and_run_task6.py`、渲染 `render_task6.py`、改动范围核对 `verify_task6.py`、答案与算例独立验算 `verify_task6_answers.py` 均在本目录。

| notebook | 补全 TODO | 测试输出原文 |
| --- | --- | --- |
| PAR-REPLICA_Serving_Replica_Routing（cell8，3 处） | 局部性门槛副本选择、时间线（命中×0.7）、P95/吞吐/偏斜指标 | ✅ Serving 副本选择、时间线与策略对照验证通过。 |
| 81_Distributed_Inference_Project（cell10，3 处） | 阶段成本（含 PD handoff）、least_loaded 路由、reject/tune/ready 决策 | ✅ 请求阶段成本、路由模拟与候选筛选通过基础校验。 |
| 26_Parallel_Strategy_Decision_Framework（无 TODO，原样执行） | — | cell4/7/10/13 全部断言通过（容量账本、通信账本、候选评估、并行组合校验）。 |

终端风格截图（本目录 `results/`）：task6_par_replica / task6_distributed / task6_decision_framework 各 _tests.png + 同名 .txt（逐张目检，内容真实无乱码）。

**改动范围核对**：`verify_task6.py` 对比 git HEAD 逐 cell——PAR-REPLICA/81 仅骨架 cell 的 TODO 行被替换为实现，参考 cell（13/15）逐字未动；26 全部 source 逐字不变（仅执行元数据）；未执行 cell 元数据零变化。`verify_task6_answers.py` 独立重算总结引用数值与 worker 全部算例（81：2.62/4.82/1.31/3.93→2.62、imbalance 0.6667、comm 占比 0.0344；PAR-REPLICA：δ 门槛两例、偏斜 1.2、49.5 req/s；26：2.505 vs 2.54 ms、19/29 GiB、16 ranks）全部 PASS。

**边界声明**：PAR-REPLICA Step5 按默认 dry_run 执行只读段（不启 torchrun、不写 JSON）；81 Step5（cell18-26）全部保持默认不执行（RUN_GPU_EXPERIMENT=False、命令为空、需多卡+真实 backend）；26 无 GPU/下载/写盘行为。全部数值为题目给定成本假设下的 CPU 模拟，非真实多卡实测；未伪造输出。
