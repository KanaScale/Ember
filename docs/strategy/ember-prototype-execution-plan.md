# Ember 原型近期执行计划

> 2026-11-29 更新。依据 [Co-design 路线图](ember-co-design-roadmap.md)、[成熟框架复用计划](framework-reuse-plan.md)与 [h20 Foundry TP2 实验](../experiments/2026-11-29-h20-sglang-foundry-tp2.md)。本计划是可调整的实施顺序，不预设最终研究贡献。

## 当前状态

| 能力 | 已有实现与证据 | 仍需验证或实现 |
| --- | --- | --- |
| Qwen3 Dense 推理 | 单 GPU 模型加载、贪心生成、逐 token prefill/decode；整段 prompt 与 chunk prefill 均已在 1.7B BF16 的跨页输入上与 Hugging Face token 对齐 | 更多输入长度、EOS 与模型规格 |
| 调度与 KV cache | 基础连续批处理调度、分页 KV block 分配与回收；20 项 CPU 测试与 [h20 多请求实验](../experiments/2026-11-27-h20-batch.md)通过 | 更长上下文与更高并发下的资源压力 |
| Graph 与持久化 | 原生 CUDA Graph；Foundry SAVE → 进程退出 → LOAD → HTTP Serving 已在 batch 1/2/4 验证 | 更多模型/配置的布局稳定性与失败恢复 |
| Attention | PyTorch prefill 与参考路径；FlashInfer 0.6.13 paged KV decode 已完成 eager/native/SAVE/LOAD/HTTP 验证；可选 [paged chunk prefill](../experiments/2026-11-28-h20-paged-prefill.md)已完成跨页、batch、eager/native/SAVE/LOAD/HTTP 输出验收及同卡 backend 配对，plan/metadata 分段成本也已测量 | 更多配置只在具体研究候选需要时扩展 |
| 性能 | 已增加启动阶段、TTFT、TPOT、输出速率、plan 时间与 PyTorch 显存计时；[逐 token Graph prefill](../experiments/2026-11-27-h20-prefill-profile.md)、[整段 prompt prefill](../experiments/2026-11-27-h20-full-prefill.md)及[chunk prefill](../experiments/2026-11-27-h20-chunk-prefill.md)都有单次模式对照，长短混合请求另有 8/16-token 同时到达与 [10 ms 错峰](../experiments/2026-11-28-h20-mixed-prefill-stagger.md)的三组配对测量；[archive 文件组成](../experiments/2026-11-27-h20-archive-inventory.md)和[同步分段开销](../experiments/2026-11-28-h20-prefill-stage-cost.md)已记录 | 优先用可控开关实验量化兼容性损失；启动与 archive 细分只针对已发现的瓶颈继续测 |
| 成熟框架对照 | Foundry-vLLM fork、[上游 vLLM 0.33.0](../experiments/2026-11-28-h20-vllm-upstream-baseline.md)与[上游 SGLang 0.5.23](../experiments/2026-11-28-h20-sglang-baseline.md)均完成同模型输出检查和三轮流式测量；[上游 HTTP 部分交替](../experiments/2026-11-28-h20-upstream-http-comparison.md)已统一协议，但旧客户端经 SSH 转发；[Ember SSE 同机计时及逐步 Graph 诊断](../experiments/2026-11-28-h20-ember-http-streaming.md)已把 LOAD 的 bucket 切换 CPU 调用成本定位到约 3.4–4.2 ms/次；[Foundry SGLang TP2 SAVE/LOAD](../experiments/2026-11-29-h20-sglang-foundry-tp2.md)完成同版本四臂与交替复测、双 rank 通信派发核验 | TP2/TP4 的受控输出与恢复性能已验收；后续只按独立候选扩展。跨框架排名仍须统一同机计时口径 |

目前是 **V0/V1 的功能纵向切片，并已有 TP2/TP4 成熟框架通信恢复原型**。`main` 已包含 chunk prefill、LOAD→HTTP 验收、同时到达与错峰配对测量；已验证原型不意味着后续组件都必须自行实现。

## 当前执行顺序（2026-11-29）

### 已完成的通信闭环

| 项目 | 结论与证据 | 边界 |
| --- | --- | --- |
| TP2 push | [受控核心/边界验收](../experiments/2026-11-29-h20-sglang-push-controlled.md)每臂 218/144 请求完整输出、EOS、执行形状一致；[性能恢复](../experiments/2026-11-29-h20-sglang-custom-push.md)相对 Symm +6.8%–10.3% | 固定 BF16 TP2、batch 1–32；任意异步调度不保证 bitwise 一致 |
| TP4 表项 pull | [616 请求验收与性能](../experiments/2026-11-29-h20-sglang-tp4-pull.md)：每 rank 重建 3,354 行，实际 64→38 切换通过；LOAD/Symm 相邻吞吐 +2.6%–12.8% | 并发 64 比单个原生 Custom 臂仍低 1.0%–2.6%；不称为完全收回 |
| TP4 启动代价 | 同文六次交替重启：恢复 LOAD 首请求完成中位数 35.06 s，原生 43.70 s（约 1.25×），未修复 LOAD 33.99 s | 热缓存、每模式两次；不称为冷存储启动 |
| 最小集成 | [TP2 安装/回滚](../experiments/sglang-custom-push-integration.md)、[通信资源契约](../experiments/sglang-communication-resource-contract.md)已整理；归档和实际 workspace 检查通过 | TP2 不需要输入表，TP4 在原生位置重建注册；仍是同一通信子系统 |
| 公开证据 | Sites 第 6 版已发布 TP4 功能、性能及启动边界；36 条记录的仓库来源检查通过 | 仓库原始结果优先于站点摘要 |

**停止条件已满足：**停止同一颜色 prompt 的吞吐/序列计数扫描，不再追逐并发 64 的单个残余百分比，不为约 0.66 s 的归档核验新建缓存协议。发生新的正确性错误或目标负载变化时再回到该路线。

### Workspace 候选：边界已确认，停止扩大

1. [旧 rc5 的首次分配错误](../experiments/2026-11-29-h20-flashinfer-workspace.md)已复现；上游提交 `8ebf121eb0a6503da0d672eb34ba6b295bf3f7a1` 隔离构建后四模式全部通过，停止旧版补丁。
2. 新版合成算例与真实 FP8 GEMM 均完成独立 SAVE/LOAD、eager、再次 replay 的完整输出验收。lazy LOAD 后 Host cache 缺失，eager 另取 workspace；两侧按同一顺序在同 stream 准备可保持地址身份。
3. GEMM 请求的 workspace 为 40 MiB，但未测净显存或模型性能代价。保留最小复现与准备边界，不开发通用 rebind、不下载完整 FP8 模型来扩大同一问题。

### V2 tactics：原生筛选已完成，未达到适配门槛

[三形状 FP8 cuBLAS 筛选](../experiments/2026-11-29-h20-flashinfer-tactics.md)已完成：新进程 strict replay 51 hits / 0 misses，全部输出与参考相等；默认/replay 时间比为 1.0006×、1.0001×、1.0044×。当前 hot-cache 算子负载没有足够的原生收益，停止该配置的 Foundry 适配，不实现通用归档格式。此结果不否定其他后端/模型，也不能套用 GB200 MoE 历史 12%–17%。

### 未捕获 forward：原生因果边界与正式编译 LOAD 已验收

[单卡执行路径诊断](../experiments/2026-11-29-h20-vllm-compile-boundary.md)直接捕获 mixed 1+63、1+63、1+2；在同一组已编译 Graph 上切换图外分支，mixed 同步 forward 约 8 ms 与 30 ms，decode 约 1.96 ms 不变。完整输出存在编译状态差异，不能当作已验收恢复收益。

最初两次单进程 LOAD 停滞使用了缺少第二阶段 SAVE 的归档。[CPU 复核与流程修正](../experiments/2026-11-29-h20-vllm-two-pass.md)后，正式 SAVE / 编译 LOAD 均与原生编译臂的 4 请求、64 token、40 step 完整一致。新增重复图标识检查在预约前拒绝该类歧义归档。此前失败保留为流程错误证据，不再称当前恢复阻塞；尚未量化合规归档下的编译开关恢复性能。

### CPU 结构审计：已完成，停止直接共享候选

[四 rank 完整审计](../experiments/2026-11-29-h20-tp4-rank-structure.md)确认同名 64 张图的节点身份和 72,067 条完整依赖边一致，包括 PDL 端口/类型；但 embedding/all-gather 的二进制身份与大量参数不同，输出元数据也需要设备绑定。完整文件去重只有 0.064%，单独依赖表共享上限约 0.297%；未发现明确 I/O/build 瓶颈。停止直接复用 rank 0 文件，不扩建通用模板层、不开展 GPU 共享试验。

### 复现条件：已加入启动前检查

[CPU 来源检查](../experiments/2026-11-29-h20-source-preflight.md)已接入运行器，自动核对实际 SGLang commit、包路径、通信源码、Foundry Python/二进制及对应补丁。两个有效环境通过，错误 commit、错误 overlay、同名新版 rc5 均在服务启动前拒绝。没有为包装重新跑吞吐。Sites 第 9 版内容已补齐编译与结构审计边界，公开摘要以最新发布状态为准。

### 执行约束

[新版 Graph 切换路径](../experiments/2026-11-29-h20-foundry-graph-switch.md)已完成整模型四模式验收和 native/LOAD/LOAD/native 同序列诊断：每臂 36 请求完整 token 一致，36 测量 step / 12 切换；LOAD 切换调用约 54–55 μs，native 约 48 μs。当前配置没有旧版毫秒级开销，停止自行实现切换缓存，也不为了确认同一结论扩大 HTTP 扫描。

[归档运行库身份](../experiments/2026-11-29-h20-archive-runtime-identity.md)已写入 Ember 格式 2 并通过新 SAVE/LOAD 与三个 CPU 拒绝负例；SGLang 既有归档不受影响。编译失败的 CPU 复核进一步发现漏做正式 SAVE，补齐后 LOAD 已通过。**当前按用户要求暂停，不保留 GPU 作业。** 恢复工作后，优先在合规归档上决定是否值得做同图、同形状的编译开关恢复对照；不重复失败归档、不新建已有上游能力的替代实现。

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

- 已用可选 `--graph-prefill` 让逐 token prefill 复用 FlashInfer Graph；`--full-prefill` 已对单个请求一次执行整段 prompt。`--prefill-chunk-size` 的跨页 token、KV 回收、SAVE/LOAD 和 LOAD→HTTP 并发已在 GPU 验收；长短混合请求的[同时到达配对](../experiments/2026-11-27-h20-chunk-prefill.md#交替顺序的重复测量)和[10 ms 错峰配对](../experiments/2026-11-28-h20-mixed-prefill-stagger.md)均确认了 chunk 与 decode 交错执行，但当前 chunk 显著增加完整响应和长请求 TTFT，短请求 TTFT 无稳定收益。[同步分段计时](../experiments/2026-11-28-h20-prefill-stage-cost.md)显示多次独立模型 forward 是直接成本；[同卡 FlashInfer paged chunk 配对](../experiments/2026-11-28-h20-paged-prefill.md)改善了部分时延，尚未改变多次模型 forward 的结构性成本。下一步对照成熟框架的混合执行，再决定是否实现混合 forward。避免把当前全量预留 KV 和 FIFO 等待误当成最终设计。
- 用同一模型、attention backend、请求集合与 batch 配置比较 Ember eager、原生 Graph、Foundry SAVE/LOAD。已补充 Foundry binary 导入、Graph warmup、capture/save/pack 与 restore/build 的分段计时字段；首轮 GPU 测量已保存原始数据，长短混合请求已经按交替顺序重复三组。下一步同卡重复配对测量完整服务的启动至 ready、稳态 TPOT、吞吐和峰值显存，并结合 archive 大小定位开销。
- 已对首次实验约 2.14 GB 与后续约 1.61 GB 的 archive 做[文件组成分析](../experiments/2026-11-27-h20-archive-inventory.md)；下一步在相同配置下拆分 kernel image、Graph 构建与 archive I/O 的实际时间成本。

**通过条件：** 可以将性能差异归因到具体阶段或资源，而不是只比较单条请求的总进程耗时。若 LOAD 的总成本高于基线，先定位 I/O、二进制加载或 Graph 恢复时间，再决定优化方向。

### 4. 由实测问题决定 Co-design 与分布式扩展

若 FlashInfer 的 workspace、plan、JIT 或 autotune 状态确实妨碍持久化，先实现最小的资源生命周期契约，并验证它对不止一个算子或配置有效。若没有此类问题，不把一般的算子接入工作包装成新的 Co-design 机制。

单卡 V0/V1 的正确性和基线稳定后，再进入路线图 V2：TP=2、通信资源重建、Graph 恢复与 AllReduce 性能。每次 GPU 实验先预约，完成即释放。
