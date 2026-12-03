# Ember 原型近期执行计划

> 2026-11-29 更新。依据 [Co-design 路线图](ember-co-design-roadmap.md)、[成熟框架复用计划](framework-reuse-plan.md)与 [h20 Foundry TP2 实验](../experiments/2026-11-29-h20-sglang-foundry-tp2.md)。本计划是可调整的实施顺序，不预设最终研究贡献。

## 当前决策与下一动作（11 月 29 日晚）

主要研究主张是：明确框架与 Runtime 的资源生命周期，可以在特定配置中恢复原生优化并保留 Graph 恢复收益。通信恢复支持这一主张；编译、workspace 与新版 Graph 策略目前主要体现上游能力复用，不能累计成 Ember 的原创机制数量。

| 工作 | 当前状态 | 下一动作 / 重新进入条件 |
| --- | --- | --- |
| TP2/TP4 通信 | 已完成受控输出、局部吞吐和 TP4 热缓存启动验收 | 保留最小集成；新正确性失败或新目标负载才重开，不追逐同负载残余百分比 |
| LOAD 图外编译 | [正式 LOAD 同图 ABBA](../experiments/history.md#2026-11-29-h20-vllm-load-branch)通过输出、形状、Graph 身份检查，局部优势保留 | 关闭当前筛选，复用上游；尚无服务级吞吐结论，不为相同问题加扫矩阵 |
| workspace / tactics / 直接 rank 文件共享 / 旧 Graph 切换 | 已有停止结论 | 只有新依赖或实测瓶颈才重开；不建设通用管理层 |
| 复现流程 | 构建指纹、来源与歧义归档检查已实现；[第二阶段 SAVE 准备入口](../../experiments/README.md#vllm-两阶段-save-的准备与验收)已用真实容量种子完成 CPU 验证 | 不覆盖旧目录，不把准备记录当作 SAVE 成功；以后按入口执行，不为包装重新跑 GPU |
| 跨 rank Graph Template | 分支已完成[Runtime 直接消费与真实 TP4 模型验收](../experiments/2026-11-29-h20-direct-template-runtime.md)：无完整旧图展开，binary-only 归档减少 18.9%；启动观测 35.634→35.420 s，但图解析更慢，未证明稳定净加速。整模型仍依赖全部 rank capture | 直接消费成为后续基线；保留已关闭的展开路线。下一步须从框架资源接口生成至少一个非代表 rank 的绑定，并实际减少 capture/逐 shape 准备；不追逐本轮不足 1% 的波动 |
| 注意力资源语义准备 | [真实 Qwen3-32B TP4 原型](../experiments/2026-11-29-h20-semantic-decode-resources.md)从当前 wrapper 绑定 FA2 内核和本地资源，初始计划由每 rank 64 次降为 0；完整输出/形状通过。启动 ABBA 未体现净收益 | 保留显式 opt-in 的机制实验，停止初始 planner 的微调；下一阶段转向算子调用层导出参数来源，完整 kernel ABI 与非代表 rank 免 capture 仍为未完成项 |
| 通用资源管理层 | 尚缺跨独立子系统、相对最小补丁的增量证据 | 不扩建通用框架；模板原型仅定义 GraphTemplate、RankBinding、DistributedGraphPlan 的必要边界 |

每次 GPU 实验先记录问题、准确版本及必需阶段、主要变量、正确性参考、计时边界和停止条件。失败先核对前提；没有能区分新解释的证据，不继续切换开关。原始日志即时保留，Sites 按稳定的研究阶段合并更新。

### 当前架构判断与下一项研究门槛

对本轮证据的接口盘点如下。这是决定是否实现的依据，不新增管理层：

| 依赖 | 现有最小处理 | 是否形成独立的重复适配需求 |
| --- | --- | --- |
| TP2 push / TP4 pull 通信 | 当前进程重建 workspace/epoch；pull 另外在原生入口重建输入表注册 | 有资源依赖差异，但仍属一个通信子系统，不能按两个独立案例计数 |
| vLLM 图外编译与容量 profiling | 复用上游编译能力；严格执行两阶段 SAVE | 本轮没有新增编译恢复资源或重绑定逻辑，流程准备不能充当第二个资源适配器 |
| FlashInfer workspace | 当前本地 buffer + 显式 FA2 实现键已用于替代 LOAD 初始计划；请求计划仍由原生接口生成，VMM 布局保持不变 | 准备责任可以分离，但尚无净启动收益；它没有为整模型 opaque 参数提供语义，不据此扩建通用管理器 |

这些局部适配不直接合并为通用资源管理器。根据后续研究方向，当前进入 **跨 rank Graph Template 的有界架构原型**：以公共程序描述和有语义的 rank 绑定为边界，检验能否减少各 rank 独立 capture 的依赖，而非继续增加通信补丁。完整[可行性、收益与分阶段门槛](cross-rank-graph-template-feasibility.md)已用现有归档和日志评估。

batch 1/39 的 CPU 清点已覆盖四 rank、25 个内核符号，确认仍有未声明 ABI 与 event/PDL/属性要求。分支已用受控的已知 ABI 双 GPU 程序验证模板、当前资源绑定和组内 Ready；后续 capture-backed 桥接又验证了真实模型的字节保真与兼容性，但没有消除模型 capture，反而增加还原成本。**表示可共享、模型能运行、部署更快是三个独立验收项，不能互相替代。**

随后已按用户要求实现 C++ 直接消费公共 section 和 rank binding，通过两臂模型输出/实际形状验收及 ABBA 测量；普通基线也使用相同二进制通信审计。直接路径消除了展开步骤，但 Phase 1 从约 11 ms 增至 43 ms，端到端 0.214 s 的小幅差异不能直接归因为构图加速。

下一阶段只保留一个架构问题：框架能否在常规初始化时，为公共图生成有来源、所有者、大小和恢复动作的当前资源绑定，而不重新执行非代表 rank 的完整模型 capture。cuBLAS 等 opaque 参数不能凭数值猜测；若目标路径无法提供完整接口，就保留明确的 unsupported 状态。直接消费公共描述的基线已具备，不能把它等同于消除 capture，也不能把各 context 的 GraphExec 称为跨进程共享执行对象。旧通信吞吐、编译等关闭结论保持关闭，不为 CRC/压缩参数或小幅吞吐波动继续重跑 GPU。

以下为能力与已完成结果索引；末尾历史验收条件不构成新的待办列表。当前工作以本节为准。

## 当前状态

| 能力 | 已有实现与证据 | 仍需验证或实现 |
| --- | --- | --- |
| Qwen3 Dense 推理 | 单 GPU 模型加载、贪心生成、逐 token prefill/decode；整段 prompt 与 chunk prefill 均已在 1.7B BF16 的跨页输入上与 Hugging Face token 对齐 | 更多输入长度、EOS 与模型规格 |
| 调度与 KV cache | 基础连续批处理调度、分页 KV block 分配与回收；20 项 CPU 测试与 [h20 多请求实验](../experiments/history.md#2026-11-27-h20-batch)通过 | 更长上下文与更高并发下的资源压力 |
| Graph 与持久化 | 原生 CUDA Graph；Foundry SAVE → 进程退出 → LOAD → HTTP Serving 已在 batch 1/2/4 验证 | 更多模型/配置的布局稳定性与失败恢复 |
| Attention | PyTorch prefill 与参考路径；FlashInfer 0.6.13 paged KV decode 已完成 eager/native/SAVE/LOAD/HTTP 验证；可选 [paged chunk prefill](../experiments/2026-11-28-h20-paged-prefill.md)已完成跨页、batch、eager/native/SAVE/LOAD/HTTP 输出验收及同卡 backend 配对，plan/metadata 分段成本也已测量 | 更多配置只在具体研究候选需要时扩展 |
| 性能 | 已增加启动阶段、TTFT、TPOT、输出速率、plan 时间与 PyTorch 显存计时；[逐 token Graph prefill](../experiments/history.md#2026-11-27-h20-prefill-profile)、[整段 prompt prefill](../experiments/history.md#2026-11-27-h20-full-prefill)及[chunk prefill](../experiments/history.md#2026-11-27-h20-chunk-prefill)都有单次模式对照，长短混合请求另有 8/16-token 同时到达与 [10 ms 错峰](../experiments/history.md#2026-11-28-h20-mixed-prefill-stagger)的三组配对测量；[archive 文件组成](../experiments/history.md#2026-11-27-h20-archive-inventory)和[同步分段开销](../experiments/history.md#2026-11-28-h20-prefill-stage-cost)已记录 | 优先用可控开关实验量化兼容性损失；启动与 archive 细分只针对已发现的瓶颈继续测 |
| 成熟框架对照 | Foundry-vLLM fork、[上游 vLLM 0.33.0](../experiments/history.md#2026-11-28-h20-vllm-upstream-baseline)与[上游 SGLang 0.5.23](../experiments/history.md#2026-11-28-h20-sglang-baseline)均完成同模型输出检查和三轮流式测量；[上游 HTTP 部分交替](../experiments/history.md#2026-11-28-h20-upstream-http-comparison)已统一协议，但旧客户端经 SSH 转发；[Ember SSE 同机计时及逐步 Graph 诊断](../experiments/history.md#2026-11-28-h20-ember-http-streaming)已把 LOAD 的 bucket 切换 CPU 调用成本定位到约 3.4–4.2 ms/次；[Foundry SGLang TP2 SAVE/LOAD](../experiments/2026-11-29-h20-sglang-foundry-tp2.md)完成同版本四臂与交替复测、双 rank 通信派发核验 | TP2/TP4 的受控输出与恢复性能已验收；后续只按独立候选扩展。跨框架排名仍须统一同机计时口径 |

目前是 **V0/V1 的功能纵向切片，并已有 TP2/TP4 成熟框架通信恢复原型**。`main` 已包含 chunk prefill、LOAD→HTTP 验收、同时到达与错峰配对测量；已验证原型不意味着后续组件都必须自行实现。

## 当前执行顺序（2026-11-29）

### 已完成的通信闭环

| 项目 | 结论与证据 | 边界 |
| --- | --- | --- |
| TP2 push | [受控核心/边界验收](../experiments/2026-11-29-h20-sglang-push-controlled.md)每臂 218/144 请求完整输出、EOS、执行形状一致；[性能恢复](../experiments/2026-11-29-h20-sglang-custom-push.md)相对 Symm +6.8%–10.3% | 固定 BF16 TP2、batch 1–32；任意异步调度不保证 bitwise 一致 |
| TP4 表项 pull | [616 请求验收与性能](../experiments/2026-11-29-h20-sglang-tp4-pull.md)：每 rank 重建 3,354 行，实际 64→38 切换通过；LOAD/Symm 相邻吞吐 +2.6%–12.8% | 并发 64 比单个原生 Custom 臂仍低 1.0%–2.6%；不称为完全收回 |
| TP4 启动代价 | 同文六次交替重启：恢复 LOAD 首请求完成中位数 35.06 s，原生 43.70 s（约 1.25×），未修复 LOAD 33.99 s | 热缓存、每模式两次；不称为冷存储启动 |
| 最小集成 | [TP2 安装/回滚](../experiments/sglang-custom-push-integration.md)、[通信资源契约](../experiments/sglang-communication-resource-contract.md)已整理；归档和实际 workspace 检查通过 | TP2 不需要输入表，TP4 在原生位置重建注册；仍是同一通信子系统 |
| 公开证据 | Sites 已发布通信、构建身份和两阶段 SAVE 更正；后续结果按阶段合并更新 | 仓库原始结果优先于站点摘要，发布频率不作为进展指标 |

**停止条件已满足：**停止同一颜色 prompt 的吞吐/序列计数扫描，不再追逐并发 64 的单个残余百分比，不为约 0.66 s 的归档核验新建缓存协议。发生新的正确性错误或目标负载变化时再回到该路线。

### Workspace 候选：边界已确认，停止扩大

1. [旧 rc5 的首次分配错误](../experiments/2026-11-29-h20-flashinfer-workspace.md)已复现；上游提交 `8ebf121eb0a6503da0d672eb34ba6b295bf3f7a1` 隔离构建后四模式全部通过，停止旧版补丁。
2. 新版合成算例与真实 FP8 GEMM 均完成独立 SAVE/LOAD、eager、再次 replay 的完整输出验收。lazy LOAD 后 Host cache 缺失，eager 另取 workspace；两侧按同一顺序在同 stream 准备可保持地址身份。
3. GEMM 请求的 workspace 为 40 MiB，但未测净显存或模型性能代价。保留最小复现与准备边界，不开发通用 rebind、不下载完整 FP8 模型来扩大同一问题。

### V2 tactics：原生筛选已完成，未达到适配门槛

[三形状 FP8 cuBLAS 筛选](../experiments/history.md#2026-11-29-h20-flashinfer-tactics)已完成：新进程 strict replay 51 hits / 0 misses，全部输出与参考相等；默认/replay 时间比为 1.0006×、1.0001×、1.0044×。当前 hot-cache 算子负载没有足够的原生收益，停止该配置的 Foundry 适配，不实现通用归档格式。此结果不否定其他后端/模型，也不能套用 GB200 MoE 历史 12%–17%。

### 未捕获 forward：原生因果边界与正式编译 LOAD 已验收

[单卡执行路径诊断](../experiments/2026-11-29-h20-vllm-compile-boundary.md)直接捕获 mixed 1+63、1+63、1+2；在同一组已编译 Graph 上切换图外分支，mixed 同步 forward 约 8 ms 与 30 ms，decode 约 1.96 ms 不变。完整输出存在编译状态差异，不能当作已验收恢复收益。

最初两次单进程 LOAD 停滞使用了缺少第二阶段 SAVE 的归档。[流程修正](../experiments/2026-11-29-h20-vllm-two-pass.md)后功能通过。[正式 LOAD 同图分支对照](../experiments/history.md#2026-11-29-h20-vllm-load-branch)进一步通过 8 请求、128 token、80 step 的对应原生输出与形状验收，四轮 Graph 身份和捕获计数不变；mixed 约 8.2–8.7 ms / 31.1 ms，decode 约 1.97 ms。复用已有编译支持，关闭当前筛选；同步诊断不等于服务性能。

### CPU 结构审计：已完成，停止直接共享候选

[四 rank 完整审计](../experiments/2026-11-29-h20-tp4-rank-structure.md)确认同名 64 张图的节点身份和 72,067 条完整依赖边一致，包括 PDL 端口/类型；但 embedding/all-gather 的二进制身份与大量参数不同，输出元数据也需要设备绑定。完整文件去重只有 0.064%，单独依赖表共享上限约 0.297%；未发现明确 I/O/build 瓶颈。停止直接复用 rank 0 文件，不扩建通用模板层、不开展 GPU 共享试验。

### 复现条件：已加入启动前检查

[CPU 来源检查](../experiments/2026-11-29-h20-source-preflight.md)已接入运行器，自动核对实际 SGLang commit、包路径、通信源码、Foundry Python/二进制及对应补丁。两个有效环境通过，错误 commit、错误 overlay、同名新版 rc5 均在服务启动前拒绝。没有为包装重新跑吞吐；公开摘要以已发布状态为准。

### 执行约束

[新版 Graph 切换路径](../experiments/history.md#2026-11-29-h20-foundry-graph-switch)已完成整模型四模式验收和 native/LOAD/LOAD/native 同序列诊断：每臂 36 请求完整 token 一致，36 测量 step / 12 切换；LOAD 切换调用约 54–55 μs，native 约 48 μs。当前配置没有旧版毫秒级开销，停止自行实现切换缓存，也不为了确认同一结论扩大 HTTP 扫描。

[归档运行库身份](../experiments/2026-11-29-h20-archive-runtime-identity.md)已写入 Ember 格式 2 并通过新 SAVE/LOAD 与三个 CPU 拒绝负例；SGLang 既有归档不受影响。恢复开发后已完成一次有界编译对照，GPU 随结束释放。接下来按顶部当前决策推进，不重复失败归档、不新建已有上游能力的替代实现。

- 先完成 CPU 准备，再领取 GPU；所有计时在 h20 同机，完成即清理并释放。
- 每项先验证成熟框架能否局部修复；多个独立子系统反复需要同一协议后，才抽象公共资源接口。
- 为每次实验写清要回答的问题、通过/停止条件、实际输出与形状；诊断与性能分开。
- 不把较大的 batch 扫描、框架功能数量或文档篇幅当作研究进展。

## 原型阶段与历史验收条件

以下保留最初 V0/V1 及后续架构的验收参考，不是重新执行全部历史实验的当前待办。已完成情况以上表和实验记录为准。

### 1. 固化正确性基线

- 将已验证修正和实验记录纳入可复现的代码版本；为 tied embedding、Foundry 初始化顺序、旧版 API 返回值补回归检查。
- 在 h20 上增加多 prompt、EOS、batch 1/2/4 和不同 context 的 GPU 对照；检查同时到达的 HTTP 请求是否真正合批，以及 block 回收后的重复请求。
- 每项都对照 Hugging Face token，SAVE 与 LOAD 必须使用相同配置；记录失败时的 archive、日志和显存状态。

**通过条件：** 已测试配置下 eager、原生 Graph、Foundry SAVE/LOAD 的输出一致；新进程 LOAD 不调用 capture；多请求执行后无悬挂请求或 KV block 泄漏。未通过时先定位最小复现，再扩展功能。

### 2. 接入 FlashInfer，完成首个综合 Milestone

- 先核对 h20 的 FlashInfer、PyTorch、Foundry 版本及其 attention 接口，固定实验环境。
- 以 decode 为切入点，将 attention backend 与模型计算分离。显式准备 FlashInfer 所需的 plan、workspace 和 metadata，分别规定 SAVE 与 LOAD 的创建和恢复时机；再处理 prefill。
- 保留 PyTorch attention 作为正确性参考，在相同输入下比较 eager、原生 Graph、Foundry SAVE/LOAD。

**通过条件：** 单卡 Qwen3 使用 FlashInfer 完成 SAVE → 进程退出 → LOAD → Serving，输出与参考一致；资源创建顺序和 Graph 依赖在代码及 archive 记录中可追踪。若 FlashInfer 在 capture/restore 中失败，先区分 CUDA Graph 本身约束与跨进程持久化新增约束。

### 3. 改善执行路径并建立性能基线

- 已用可选 `--graph-prefill` 让逐 token prefill 复用 FlashInfer Graph；`--full-prefill` 已对单个请求一次执行整段 prompt。`--prefill-chunk-size` 的跨页 token、KV 回收、SAVE/LOAD 和 LOAD→HTTP 并发已在 GPU 验收；长短混合请求的[同时到达配对](../experiments/history.md#2026-11-27-h20-chunk-prefill)和[10 ms 错峰配对](../experiments/history.md#2026-11-28-h20-mixed-prefill-stagger)均确认了 chunk 与 decode 交错执行，但当前 chunk 显著增加完整响应和长请求 TTFT，短请求 TTFT 无稳定收益。[同步分段计时](../experiments/history.md#2026-11-28-h20-prefill-stage-cost)显示多次独立模型 forward 是直接成本；[同卡 FlashInfer paged chunk 配对](../experiments/2026-11-28-h20-paged-prefill.md)改善了部分时延，尚未改变多次模型 forward 的结构性成本。下一步对照成熟框架的混合执行，再决定是否实现混合 forward。避免把当前全量预留 KV 和 FIFO 等待误当成最终设计。
- 用同一模型、attention backend、请求集合与 batch 配置比较 Ember eager、原生 Graph、Foundry SAVE/LOAD。已补充 Foundry binary 导入、Graph warmup、capture/save/pack 与 restore/build 的分段计时字段；首轮 GPU 测量已保存原始数据，长短混合请求已经按交替顺序重复三组。下一步同卡重复配对测量完整服务的启动至 ready、稳态 TPOT、吞吐和峰值显存，并结合 archive 大小定位开销。
- 已对首次实验约 2.14 GB 与后续约 1.61 GB 的 archive 做[文件组成分析](../experiments/history.md#2026-11-27-h20-archive-inventory)；下一步在相同配置下拆分 kernel image、Graph 构建与 archive I/O 的实际时间成本。

**通过条件：** 可以将性能差异归因到具体阶段或资源，而不是只比较单条请求的总进程耗时。若 LOAD 的总成本高于基线，先定位 I/O、二进制加载或 Graph 恢复时间，再决定优化方向。

### 4. 由实测问题决定 Co-design 与分布式扩展

若 FlashInfer 的 workspace、plan、JIT 或 autotune 状态确实妨碍持久化，先实现最小的资源生命周期契约，并验证它对不止一个算子或配置有效。若没有此类问题，不把一般的算子接入工作包装成新的 Co-design 机制。

单卡 V0/V1 的正确性和基线稳定后，再进入路线图 V2：TP=2、通信资源重建、Graph 恢复与 AllReduce 性能。每次 GPU 实验先预约，完成即释放。
