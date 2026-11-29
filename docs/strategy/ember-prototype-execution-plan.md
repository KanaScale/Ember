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
| 成熟框架对照 | Foundry-vLLM fork、[上游 vLLM 0.33.0](../experiments/2026-11-28-h20-vllm-upstream-baseline.md)与[上游 SGLang 0.5.23](../experiments/2026-11-28-h20-sglang-baseline.md)均完成同模型输出检查和三轮流式测量；[上游 HTTP 部分交替](../experiments/2026-11-28-h20-upstream-http-comparison.md)已统一协议，但旧客户端经 SSH 转发；[Ember SSE 同机计时及逐步 Graph 诊断](../experiments/2026-11-28-h20-ember-http-streaming.md)已把 LOAD 的 bucket 切换 CPU 调用成本定位到约 3.4–4.2 ms/次；[Foundry SGLang TP2 SAVE/LOAD](../experiments/2026-11-29-h20-sglang-foundry-tp2.md)完成同版本四臂与交替复测、双 rank 通信派发核验 | 完成并发 8 严格输出等价诊断，并收窄已恢复 Custom push 的兼容条件；跨框架排名仍须统一同机计时口径 |

目前是 **V0/V1 的功能纵向切片，并已有 TP2 成熟框架集成原型**。`main` 已包含 chunk prefill、LOAD→HTTP 验收、同时到达与错峰配对测量；已验证原型不意味着后续组件都必须自行实现。

## 接下来按顺序做

### 当前优先：成熟框架对照与复用判断

**17:30 当前决策（取代下方历史待办）：**[TP4 表项 pull 的最小恢复](../experiments/2026-11-29-h20-sglang-tp4-pull.md)已完成真实 Foundry 替代基线、SAVE 依赖观察、独立 LOAD、受控输出验收和无诊断性能闭环。每 rank 重建 3,354 行；616 个请求的完整输出/结束原因/形状一致，包含 64→38 的 pull→push 切换。恢复 LOAD 相对 Symm 的相邻吞吐提升为 2.6%–12.8%；并发 64 相对单个原生 Custom 臂仍低约 1.0%–2.6%，不称为完全收回。四 rank trace 确认恢复了原生派发。

接下来只做三个有明确退出条件的收口任务：①把 TP2 的“无需输入表”与 TP4 的“必须重建输入表”整理成同一份资源边界和最小集成说明，不提前建立通用管理器；②独立核对可重复进程启动至 ready 及恢复准备成本，区分热缓存进程重启与冷存储启动；③同步公开站点和研究证据。通信候选到此停止同负载吞吐扫描。下一独立候选按 Kernel/Workspace 的真实失败或原生收益筛选，先读固定版本与上游修复状态，避免重做已解决问题。

**17:38 收口进展：**[资源边界](../experiments/sglang-communication-resource-contract.md)已整理；六次交替进程重启、首请求完整输出一致。恢复 LOAD 到首请求完成中位数 35.06 s，原生 43.70 s，约 1.25×；未修复 LOAD 33.99 s。当前保留启动优势但新增约 1.07 s，且只有热缓存、每模式两次。下一候选的上游状态有变化：Foundry PR #43 已于 11 月 28 日合并，改变了 `torch.cuda.CUDAGraph` 捕获边界；当前 rc5 包仍用旧实现。先用模型无关的 FlashInfer workspace 复现和新版对照验证，不先设计旧版专用修复或下载完整 FP8 模型。

**16:35 最新决策：**[受控核心与边界矩阵](../experiments/2026-11-29-h20-sglang-push-controlled.md)已完成。核心矩阵原生/SAVE/LOAD 每臂 218 个请求，边界矩阵原生/LOAD 每臂 144 个请求，完整 token、结束原因、实际执行形状以及进程内重复轮次全部一致；包含 batch 32、不同 prompt 与 EOS 后 8→5 的 Graph 切换。SAVE 的 BF16/push-only capture guard、SAVE 后及 LOAD 前的归档检查也通过。已整理[最小集成与回滚](../experiments/sglang-custom-push-integration.md)。下面按时间记录的“严格配对待完成”已被本项受控验收更新；任意异步调度的 bitwise 一致仍不是结论。

当前停止 TP2 同一样例的重复扫描，转向 **TP4 原生筛选**：先在并发 1/32/64 比较 Custom 与 Symm，再用独立 trace 确认是否实际进入不同的通信算法。只有原生收益与真实资源依赖都成立才扩展恢复。TP2 默认消息上限内使用 push，不能人为强制 pull 制造问题；TP4 可能选择 multicast 或输入指针表 pull，必须以实际派发为准。现有 TP2 guard 不为探索 TP4 而放宽。

**16:50 更新：**[TP4 原生筛选](../experiments/2026-11-29-h20-sglang-tp4-native.md)完成，Custom/Symm 相邻配对优势约 5.5%–12.4%；四 rank trace 确认 graph 输入指针表 two-shot pull。源码进一步区分了 TP4 eager multicast 与 graph pull，未强制算法。接下来进行真实 Foundry 对照，再按[表项注册切入点](../experiments/2026-11-29-sglang-tp4-pull-analysis.md)做隔离 SAVE-only 观察。站点第 5 版已发布受控 TP2 验收与集成说明，维持公开访问。

**11 月 29 日下午更新：**[push 最小原型](../experiments/2026-11-29-h20-sglang-custom-push.md)已完成独立 SAVE/LOAD。两个 rank 的 8,256 个归档 push 节点与 LOAD 实际 slot/epoch 地址一致；输入指针表注册为零，故当前负载不需要先做该表 sidecar。局部解 pin 后 LOAD 相对 Symm 的配对吞吐增幅为约 6.8%–10.3%，与原生 Custom 差异小于 0.8%。下一步优先定位并发 8 的严格输出差异，并将开关收窄为可验证的 push-only 兼容条件；不预设还需要新增资源重建机制。以下原先的“最小 IPC 重建”安排据此调整。

**16:00 后续更新：**[流式采样前诊断](../experiments/2026-11-29-h20-sglang-push-output-diagnostic.md)已复现第 26/48 token 分歧；四臂 12,288 个 token 与 argmax 全部对齐，原生 Custom 和 LOAD 的首轮序列集合与计数相同，输出变化与 prefill 分组对应。已有证据不支持把这项差异归因为 LOAD 独有错误，但严格配对门槛不取消。LOAD replay 前的 push 归档/workspace 检查已通过真实归档及独立 LOAD 短验收。下一步按顺序：①受控 prefill 分组与多 prompt 的原生/SAVE/LOAD 配对；②补齐 SAVE 配置准入与不支持算法的拒绝条件；③验收完成后整理最小集成补丁与公开站点证据。停止重复同一颜色 prompt 的吞吐/序列计数扫描，不实现无证据需要的 sidecar。

研究决策先检验[具体的兼容性限制](../research/Foundry_框架兼容性损失与Ember机会_证据梳理.md)：选择原生框架确实会使用、且 Foundry 集成明确关闭或替代的优化；在同模型同负载下先做原生开/关对照，确认有收益后，再测 Foundry 实际使用的替代路径、SAVE/LOAD 与最小修复。若兼容替代路径同等或更快，停止该候选，不为其扩建 Ember。[SGLang 0.5.23 官方说明](https://github.com/sgl-project/sglang/blob/v0.5.23/docs/docs/advanced_features/expert_parallelism.mdx#computation-and-communication-overlap)把 Two-Batch Overlap 放在 MoE/EP 的计算通信重叠场景；当前单卡 Qwen3-1.7B Dense 负载不适合验证它，不在此负载上做无效开关扫描。

TP2 的[原生 Custom/NCCL 四臂筛选](../experiments/2026-11-28-h20-sglang-tp2-custom-ar.md)、[原生 Custom/torch symmetric memory 四臂筛选](../experiments/2026-11-29-h20-sglang-tp2-torch-symm.md)与[固定 Foundry/SGLang 提交的 SAVE→退出→LOAD](../experiments/2026-11-29-h20-sglang-foundry-tp2.md)均已完成。Qwen3-32B BF16、并发 1/8/32 下，同版本 Custom 相对真实 LOAD 的首轮吞吐优势为 +10.24%/+8.48%/+6.93%，反向顺序复测的相邻配对仍同向；原生 Symm 与 LOAD 仅差约 0.1%–0.2%。双 rank trace 确认 LOAD 派发到 Symm kernel。后续 push 最小原型已恢复这部分吞吐，当前不再预设需要新增 IPC 重建。严格输出等价尚未通过：并发 8 Custom 多一种流式输出；独立非流式 logprob 诊断未复现第 26 token 分歧，需在原负载核对 logits 与实际 batch 形状。

负载适用性已由源码与 trace 两侧核对：[SGLang 0.5.23 的 SM90 配置](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/distributed/device_communicators/configs/custom_all_reduce_v2.py)包含 TP2，Graph 路径的小消息阈值覆盖 Qwen3-32B 隐藏维度 5120、BF16、batch 1/8/32 对应约 10/80/320 KiB 的 AllReduce 输入；短请求 trace 中确有 Custom one-shot push kernel。trace 是派发证据，性能数字来自未开启 profiler 的同机测量。

- 固定 vLLM、SGLang 上游版本，在隔离环境中用同一模型、输入、到达顺序和测量口径建立原生基线；记录调度形态与 KV 准入策略。
- h20 上的 [Foundry-vLLM fork 隔离 worktree](../experiments/2026-11-28-h20-vllm-clean-baseline.md)、[真正上游 vLLM 0.33.0](../experiments/2026-11-28-h20-vllm-upstream-baseline.md)和[上游 SGLang 0.5.23](../experiments/2026-11-28-h20-sglang-baseline.md)均已完成 10 ms 错峰测量，完整 8-token 序列一致。早期 [vLLM→SGLang→vLLM HTTP 部分交替](../experiments/2026-11-28-h20-upstream-http-comparison.md)虽然统一外部协议，却受到 SSH 转发事件聚集影响，不能用于稳定排名。[Ember 本机 SSE 与内部 `/profile` 配对](../experiments/2026-11-28-h20-ember-http-streaming.md)已把计时边界校正，二者通常只差约 1–2 ms；同文还把 LOAD 的 bucket 切换 CPU 调用成本定位到约 3.4–4.2 ms/次。下一步以同机计时和具体优化开关对照建立因果证据。
- [FlashInfer paged chunk prefill](../experiments/2026-11-28-h20-paged-prefill.md)已通过跨页、SAVE/LOAD/HTTP 输出验收。同步后复测确认三组完整输出跨 backend 一致，5 次 plan 累计约 1.02 ms，其中 `wrapper.plan()` 约 0.94 ms；页表与 CPU 张量仅约 0.08 ms，不是当前完整响应延迟的主要来源。[SGLang 混合 chunk 初查](../experiments/2026-11-28-h20-sglang-baseline.md)在 10 ms 错峰下没有稳定收益，140 ms 定向重叠负载中长请求完成更快而短请求更慢，尚缺实际混合 batch 计数。下一步直接记录混合执行次数，再用交替服务顺序评估收益。
- 具体来源、复用候选、许可与验收门槛见[成熟框架复用计划](framework-reuse-plan.md)。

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
