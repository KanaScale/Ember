# Ember 论文规划

[高到达率对照](experiments/2026-12-13-external-rate.md)补充了过载边界。4.44、5.92、7.40 请求/秒时，Ember 默认策略严格达标 271、25、0 条，SGLang 与 vLLM 三档均为 0 条，每组 444 条。论文应分开报告全程吞吐与达标吞吐。7.40 档的优势体现在更早完成整批请求。

更新于 2026-12-13 · [Ember 动态 prefill 与历史基线对比](experiments/2026-12-13-p03-dynamic-prefill.md) · [交互图表](figures/2026-12-13-p03-dynamic-prefill.html)。Qwen3-32B TP4，同一条含 444 条请求的轨迹，第 150 秒Ember / Dynamic、Ember / Old、SGLang + Foundry、SGLang、vLLM 严格达标 410 / 32 / 28 / 17 / 14 条。两版 Ember 基本达标均为 411 条。

[P0-3](experiments/2026-12-13-p03-service.md) 已完成首轮。Qwen3-32B TP4，444 条请求从进程启动起按计划到达。150 秒内 Ember、SGLang + Foundry、SGLang、vLLM 基本达标 411 / 231 / 171 / 173 条，严格达标 32 / 28 / 17 / 14 条。[P0-1](experiments/2026-12-12-load-stage-pair.md) 和 [P0-2](experiments/2026-12-12-p02-external.md) 保留启动归因与基线，[TP4 同卡反序对照](experiments/2026-12-12-tp-production.md) 保留饱和吞吐结果。[持续到达出词停顿与混合批限额](experiments/2026-12-13-streaming-prefill.md)完成同归档消融。原四框架对照保留为基线。[新的动态限额对照](experiments/2026-12-13-deadline-prefill.md)单独报告同一批积压请求的清空时间。

**拟题**　Ember — 面向 CUDA Graph 持久化的推理框架与运行时协同设计

**研究问题**　Foundry 已能恢复离线捕获的 CUDA Graph。模型启动还要准备权重、通信、算子和分词器。框架与 Runtime 能否共同识别这些工作的真实依赖，进一步缩短从拉起进程到交付首个正确结果的时间，并在给定显存预算下维持高效服务？

**核心洞察**　恢复图时需要知道权重放在哪里，执行图时才需要读到正确的权重值。Ember 将地址就绪、内容就绪和允许执行分开。SAVE 记录初始化分配和图所依赖的布局，LOAD 让权重传输与资源准备、图恢复并行，所有 rank 满足执行条件后才对外服务。这一区分也解释了服务期的显存复用。图长期引用地址，临时内容只需保留到最后一次访问结束。

## 一、候选创新点

| 贡献 | 已有机制 | 还要证明什么 |
| --- | --- | --- |
| 持久化感知的启动流水线 | [框架](../ember/distributed/worker.py)在权重存储稳定后提前发起传输。[图管理器](../ember/graphs/graph_manager.py)按初始化合同恢复图，在执行前等待传输完成。[协调器](../ember/distributed/engine.py)并行准备 tokenizer，统一发布 Ready。 | [InitPlan 与等待位置消融](experiments/2026-12-12-load-init-pair.md)和[图外编译前移](experiments/2026-12-12-first-use.md)已完成。验证不同模型与加载条件，分离启动波动。 |
| 统一资源生命周期 Schema | [资源描述](../ember/resources/resource_schema.py)与[运行时绑定](../ember/resources/resource_runtime.py)分离。区分逻辑资源、内容、地址、异步访问和物理驻留五种生命周期。图租约保护地址，最后一次访问完成后才允许覆盖旧值。 | 相同规则能否覆盖串行工作区、跨算子激活和并发执行，并在重叠访问时拒绝不安全的共享。 |
| 持久化感知的存储规划 | [规划器](../ember/resources/resource_plan.py)按后端能力、串行域和读写依赖安排槽位。[串行计算](../ember/resources/blas_workspace.py)可让七个 decode 桶、prefill 和 cuBLAS 共用 128 MiB，[并发 prefill](../ember/execution/prefill_overlap.py)使用独立空间。 | 将更多布局决策前移到 SAVE，量化 LOAD 仍需规划的成本。固定 KV 的独立贡献见[当前版本的显存归因](experiments/2026-12-13-memory-attribution.md)。 |
| 跨阶段延迟绑定与弹性服务 | SAVE 记录[初始化依赖](../ember/execution/execution_backend.py)和[分配事件](../runtime/native_restore/apply.py)。[LOAD](../ember/graphs/graph_manager.py) 区分地址就绪与权重内容就绪，重绑进程状态，按各 rank 最小余量确定[物理 KV 额度](../ember/cache/capacity_plan.py)。请求期由[调度器](../ember/scheduling/scheduler.py)控制接纳和[物理映射](../ember/cache/kv_vmm.py)。 | 同一[归档合同](../ember/distributed/config.py)跨预算复用时，相比为每个预算单独准备归档，能否保住首个正确结果时间和稳态服务效率。 |

[Foundry](https://arxiv.org/abs/2604.06664)已解决图与执行上下文持久化，[vAttention](https://arxiv.org/abs/2405.04437)已有 KV 虚实分离。Ember 的研究增量在于用框架掌握的使用关系，明确哪些状态必须随图固定、哪些可在恢复或服务时改变，并测量它们对服务的影响。背景见[研究定位](strategy/Ember_研究定位与Co-design核心共识.md)与[生命周期设计](strategy/unified-resource-lifecycle-plan.md)。

## 二、已有证据

### 启动主线 · 从恢复图到交付首个结果

**主实验。** [固定通用并行与提前 H2D](experiments/2026-12-12-load-init-pair.md)，在已有 Foundry 持久化基础上，常规预热、InitPlan、再延后等待三组从进程启动到首个正确 32 token 请求完成分别用时 11.958、10.162、9.670 秒，累计节省 **2.288 秒（19.1%）**。HTTP Ready 提前 3.691 秒，首请求自身多耗 1.403 秒，其中 1.399 秒发生在发出请求到首段非空内容之间。[首轮时间分解图](figures/2026-12-12-load-init-pair.svg)

**整条流水线。**** [固定同一归档的两次 LOAD](experiments/2026-12-12-load-stage-pair.md)中，Qwen3-32B BF16 TP4 各恢复 29 张图，阶段串行与完整流水的 HTTP Ready 分别为 15.134 和 8.466 秒，缩短 **44.1%**。从进程启动到首个正确的 32 token 请求完成仍省 6.603 秒。两组都保留双缓冲权重加载和 Foundry 内部并行。[四 rank 时间轴](figures/2026-12-12-load-timeline.html)显示，到全部 rank 都开始读取权重时，6.669 秒的总领先中已形成 6.012 秒。

[历史七场景](experiments/2026-12-08-comparison-v2-results.md)中，兼容配置 SGLang 原生启动均值为 34.763 秒，接入 Foundry 后 LOAD 均值为 33.442 秒。另一次[同机四组对照](experiments/2026-12-10-four-runtime-startup-metrics.md)中，Qwen3-32B BF16 TP4 使用上游 SGLang + Foundry LOAD 与当时的 Ember LOAD，HTTP Ready 分别为 36.199 和 14.854 秒。加入各自首个 32-token 请求的耗时，两段合计为 36.535 和 16.600 秒。下面用 Ember 内部的 LOAD 对照解释可归因的增量。

| 改变了什么 | 启动结果 | 原因或代价 |
| --- | --- | --- |
| [decode InitPlan](experiments/2026-12-09-runtime-startup-pipeline.md) | 引擎 Ready 21.258 → 20.252 秒 | SAVE 记录分配事件。LOAD 免去 rank 0 的 3.364 秒预热前向，权重流水耗时随之增加，端到端净省 1.006 秒。 |
| [prefill 初始化前移](experiments/2026-12-09-prefill-init-pipeline.md) | 引擎 Ready 19.920 → 18.277 秒 | 首次 32 token 请求多耗 0.316 秒，两段合计仍省 1.327 秒。 |
| [tokenizer 与 worker 并行](experiments/2026-12-10-tokenizer-worker-overlap.md) | 引擎 Ready 18.340 → 13.805 秒 | worker 派发完成从 4.159 提前到 0.181 秒，tokenizer 加载本身仍约 4 秒。 |
| [权重 H2D 与图恢复重叠](experiments/2026-12-10-runtime-weight-transfer-overlap.md) | 引擎 Ready 11.608 → 10.961 秒 | rank 0 生产者等待空槽从 2.054 降至 0.269 秒。图恢复窗口从 0.181 增至 0.329 秒，启动仍净省 0.647 秒。 |
| [模型元数据预热与精确 CuTe 绑定](experiments/2026-12-10-runtime-startup-switch-stability.md) | HTTP Ready 同轮配对中位节省 1.703 秒 | 其余流水线固定。加入首次 32 token 请求耗时，六轮均有净收益，中位节省 **1.615 秒**。 |

最后一行复算自 h20 的 `experiments/runs/runtime-startup-switch-stability-20261210/progress.json`。逐轮比较两项均关和均开时的 `startup_seconds + first.seconds`，净节省为 1.324–2.048 秒。24 次 LOAD 全部零捕获，同轮四组首请求文本一致。[默认配置验收](experiments/2026-12-10-runtime-startup-default-on.md)另测得 HTTP Ready 8.121 秒。

### 服务主线 · 显存、容量与吞吐

| 问题 | 关键结果 | 支持的结论 |
| --- | --- | --- |
| 当前版本的因果链 | [当前版本的显存归因](experiments/2026-12-13-memory-attribution.md)固定 165 组 KV，attention 共槽省 896 MiB/卡，cuBLAS、图池和紧凑权重各省约 64、374、226 MiB/卡。 | 同样 24 GiB/卡，单独共享 attention 后 KV 165 → 193 组，主批量 27 → 32，稳态和整批分别提高 **3.71%、13.35%**。 |
| 显存从哪里省下来 | [TinyLlama TP4 固定 KV](experiments/2026-12-05-resource-schema.md)下，原实现、仅接入 Schema、仅 decode 共用、再加入 prefill，浮点工作区依次为 1024、1024、256、128 MiB/卡。 | 仅接入 Schema 节省 0，共槽使实际设备占用降低 **896 MiB/卡**。 |
| 空间能否转给 KV | [Qwen3-32B TP4 短上下文](experiments/2026-12-05-auto-kv-capacity.md)将省下的 896 MiB 中的 217 MiB 转给 KV，块数 40 → 257，重算 21 → 0。 | 复用释放的空间可转为接纳能力，已分配显存仍净降 679 MiB/卡。 |
| 容量怎样影响吞吐 | [同归档 KV 限容消融](experiments/2026-12-12-kv-fixed-ablation.md)中，Qwen3-32B TP4、24 GiB/卡、C64、128 条 2048 → 1024，物理 KV 5376 → 6176 MiB/卡，主批 27 → 32，吞吐 1266.68 → 1458.38 token/s（**+15.13%**）。 | 两组全文一致、LOAD 零捕获、零抢占。纯 decode 有效行占比 79.52% → 99.69%。最后 20 条排空耗时 15.25 → 0.58 秒，解释了整批净差。 |

**收益边界**　[固定预算对照](Ember_固定显存预算实验报告.md)中，24 GiB/卡时 Ember 相对 vLLM、SGLang 的吞吐分别高 8.3%–19.7%、10.8%–22.1%。到 32 GiB/卡、C64 时分别落后 5.5%、8.0%，九个点中八个的平均 TTFT 高于 vLLM。[图池共享](experiments/2026-12-06-graph-memory.md)实省 114 MiB/卡，继续[借给 prefill](experiments/2026-12-06-prefill-graph-memory.md)只再省 2 MiB/卡且吞吐下降，已撤回。

### 请求期消融 · 调度与图重放的贡献

[固定 KV 消融](experiments/2026-12-12-kv-fixed-ablation.md)两组纯 prefill 图均未重放。mixed forward 把需要采样的 decode 行并入前向，[原选图条件](../ember/execution/prefill_shapes.py)会排除整个批次。[新增混合主干图](experiments/2026-12-12-mixed-buckets.md)把混合步覆盖率从 3.56% 提到 85.54%，整批吞吐只高 0.32%。[配对分解](experiments/2026-12-12-mixed-profile.md)显示，中等批次的填充几乎抵消了精确命中的收益。

[主动图调度](experiments/2026-12-12-fa3-graph-scheduling.md)在 Qwen3-32B TP4、24 GiB/卡、193 组 KV、冷 C64 下使用同一份修复 FA3 的 `buckets-v2` 归档。`pack` 减少碎片，吞吐从 1454.73 提到 1490.34 token/s。`cohort` 再把长提示词轮转为每步 16 条、每条 128 token，达到 1520.76 token/s。原有 `2048×16` 图重放 116 次，覆盖 90.94% 的 prefill token，混合图命中 0/11。

复算 h20 上 `experiments/runs/attention-fix-20261212/{base,cohort}` 的原始 SSE，以首请求发出为零点。首条可见内容从 1.67 推迟至 9.40 秒，已有 32 条请求拿到首个输出的时刻则从 10.66 提前至 10.00 秒。每 rank 的 41 张 prefill 与混合图中有 39 张未用，对应四 rank 的 `graph_*` 文件共 397.22 MiB，占 `archive-v2` 的 70.1%。

**单图消融的含义。** [固定 cohort 调度](experiments/2026-12-12-cohort-replay.md)时，两组均恢复同一归档，目标图在请求期重放 116 → 0 次，吞吐 1569.85 → 1571.75 token/s。关闭重放后仍比同期原调度高 6.68%。调度带来的收益与启动流水线分别评价。图集合的取舍需另测跳过保存和恢复后的启动、显存及请求成本。

## 三、与成熟框架及相关工作的差距

**论文定位。** 最有价值的问题是，在新进程里恢复持久化图时，哪些初始化工作可以直接重放，哪些只依赖地址，哪些必须等到数据有效。用这套规则同时解释 LOAD 缩短和请求期安全复用。把通用主机并行列为系统优化，把图恢复与权重提交之间的依赖作为需要证明的贡献。

| 已有工作 | Ember 要回答的问题 |
| --- | --- |
| [Foundry §6.2.1](https://arxiv.org/html/2604.06664v1) 的主对照假定执行环境已热，并排除权重加载。[InstantInfer](https://arxiv.org/html/2607.18957v1) 已研究跨组件并行，附录 A 将编译和图捕获留给互补技术。 | 计入进程、CUDA、分词器和权重后，通用并行已经消除了哪些等待？进一步恢复初始化分配、重绑当前进程状态能让首个正确结果提前多少？ |
| [SGLang 启动重叠](https://github.com/sgl-project/sglang/pull/32017)预取权重文件，待图初始化后原位提交真实权重。1.0.0 和上游 `3e966530` 均默认串行，预取原生限 TP1、TP2。 | [P0-2](experiments/2026-12-12-p02-external.md)仅扩展 TP4 适用范围，验证预取与[上游 Foundry](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/cuda_graph_persistence.mdx)组合四 rank 各恢复 7 张图。区分预取改变读盘方式的收益与并行的收益。 |
| [vLLM](https://docs.vllm.ai/en/stable/configuration/engine_args/) 已能预留 KV 虚拟地址并按预热后余量提交物理页。[GPU 常驻权重](https://docs.vllm.ai/en/stable/features/preload/)另可加速进程重启。 | 实测同一归档在不同预算下绑定、请求中映射和回收的成本。把无 GPU 常驻权重的新进程启动、文件页缓存冷暖、常驻权重重启分开，列出进程启动前占用。 |
| [成熟服务栈](https://github.com/vllm-project/vllm)支持多种采样、量化、并行和协议。Ember 已有 [Dense／MoE 适配](../ember/models/adapter.py)、TP／DP／EP、连续合批、分块 prefill、前缀复用与流式输出。[基准接口](../benchmarks/protocol.py)限定单字符串 greedy，连接中断后[服务端](../benchmarks/ember_server.py)仍消费生成结果。 | 主实验补自然 EOS、混合长度、持续到达和压力下的排队统计。生产化另排取消与资源回收、过载控制、监控、采样和 Chat API。多机、量化、多模态与推测解码按目标场景扩展。 |

**历史持续服务差距。** [旧版高到达率泊松负载](experiments/2026-12-08-comparison-v2-results.md)中，按计划到达算 TTFT ≤ 2 秒、TPOT ≤ 30 ms，Ember 与普通 SGLang 分别达标 259/334 和 334/334。再要求单请求最大 token 间隔 ≤ 100 ms，分别为 259/334 和 49/334。Ember 的 75 次基本超时全部来自 2048 token 输入。[当前版本](experiments/2026-12-13-p03-service.md) 从进程创建前计时，覆盖整个到达序列，单列最后 60 秒的请求。

## 四、投稿前的建设顺序

### P0-1 · 已验证初始化前移与延后等待

[三组消融](experiments/2026-12-12-load-init-pair.md)使用相同的 Qwen3-32B BF16、H20 TP4、B64 和 449 组 KV。A/B 在 pregraph barrier 后等权重到齐，C 在图交接后确认传输完成。三组传输起点相同，A 的独立归档与 B/C 归档只在配置的恢复协议上有差异，B/C 共用归档。

| 组别 | HTTP Ready | 首个 32 token 完成 | 相邻组净节省 |
| --- | ---: | ---: | ---: |
| A · 常规预热与恢复 | 11.684 s | 11.958 s | — |
| B · InitPlan 重放初始化 | 8.540 s | 10.162 s | 1.797 s |
| C · 再延后等待 | 7.993 s | 9.670 s | 0.491 s |

B/C 反序复测，C 的首请求仍提前 0.600 秒完成。两轮都能在权重传输尾段创建 prefill 资源并准备图。图提交到交接与传输重叠的 rank 数分别为 1/4 和 0/4。核心贡献应表述为放宽初始化对权重内容的依赖，让提交图之前的工作也能提前推进。

[后续同归档消融](experiments/2026-12-12-first-use.md)定位到图外 prefill 的 CuTe 编译、Triton 缓存键及 FlashInfer 加载。SAVE 持久化可复用算子，LOAD 并行准备进程状态，再把权重传输提前至存储就绪，首请求完成为 9.899 → 8.497 → 8.378 秒，累计节省 15.4%。请求自身少用 1.170 秒，Ready 提前 0.351 秒。该组以已有 InitPlan 和延后等待为基线，和上表分开报告。

[通信与资源规划消融](experiments/2026-12-12-packed-tp.md)沿用图外离线编译与参数就绪即传。把同流的归约与 gather 合并到一个对称分配，再精简资源依赖检查，Ready 为 7.855 → 7.638 → 7.408 秒，首个正确请求完成为 8.311 → 8.089 → 7.886 秒。该组热缓存各测一次，权重传输尾部也有波动，收益与前组分开报告。

[原生双缓冲传输](experiments/2026-12-12-native-transfer.md)复用同一归档和参数布局。反序对照中，最慢 rank 的传输流水线缩短 1.796 秒，HTTP Ready 提前 272 ms，首个正确请求提前 264 ms。原生传输结束后仍有 1.75 秒才提交图恢复，说明 LOAD 的主要等待已转向其他初始化工作。首轮对照的 CUDA 初始化存在约 0.2 秒偏差。

[同归档 C64 稳态验证](experiments/2026-12-12-steady-transfer.md)中，原生传输开关前后稳态输出吞吐为 1674.17 和 1677.64 token/s，整批吞吐变化 +0.07%。128 条长请求逐 token 一致，请求显存峰值相同。单次观测按持平解读，后续优化继续要求稳态对照。

[CUDA 初始化与模型结构构建重叠](experiments/2026-12-12-early-meta.md)让最晚开始读权重的 rank 提前 117 / 104 ms。两次配对 Ready 平均缩短 128 ms，反序时晚 16 ms，C64 稳态均值变化 +0.15%。证据支持提前启动权重加载，端到端收益仍受后续阶段波动影响。提前绑定对称显存的方案已撤回。

### P0-2 · 外部强基线（首轮已完成）

[实验报告](experiments/2026-12-12-p02-external.md) · [冷热时序图](figures/2026-12-12-p02-timing.svg) · [复算数据](../experiments/results/p02-20261212/analysis.json)

Qwen3-32B BF16、TP4、H20 4–7、请求期 32 GiB/卡。以 Popen 到首个正确 32 token 请求完成计时，随后同进程完成 C64。正式组均通过 133 条输出文本和长度核验。

| 方案 | 热权重首请求 | 冷权重首请求 | 热稳态 token/s | 热整批 token/s |
| --- | ---: | ---: | ---: | ---: |
| Ember 完整 LOAD | 7.631 s | 21.015 s | 1692.4 | 1721.6 |
| 上游 SGLang + Foundry | 37.664 s | 72.550 s | 1800.3 | 1555.4 |
| 同上 + 预取（TP4 研究扩展） | 37.773 s | 47.895 / 46.141 s | 1800.3 | 1555.4 |
| SGLang 1.0.0 原生 | 48.388 s | — | 1821.5 | 1643.0 |
| vLLM 0.35.0 原生 | 52.655 s | — | 1783.4 | 1771.8 |

**主张与证据。** 同一归档热启动时，Ember 最晚权重就绪 5.167 秒，图交接 7.123 秒。冷启动时图交接 6.082 秒，权重就绪 18.202 秒。顺序反转后仍能正确执行，支持将地址绑定、内容就绪和执行许可分开。热缓存四格中，固定同一上游构建和相同 KV、通信、图形状，Foundry 比在线捕获节省 1.149–1.407 秒。冷缓存下预取价值明显，叠加持久化的增量随复测变号。

**首轮结果。** 上表的 Ember 默认路径相对串行 Foundry 热启动首请求提前 30.033 秒，稳态吞吐低 6.0%，整批高 10.7%。保留这组结果作为后续改进的起点。

### TP4 请求更替 · 正式路径已通过同卡反序对照

[实验记录](experiments/2026-12-12-tp-turnover.md) · [逐组数据](../experiments/results/tp-turnover-20261212/analysis.json)。同一归档和 449 组 KV，C64 闭环发送 128 条 2048 入、1024 出的请求。按单行查询占比选择混合注意力后端，按目标分块回收前缀，再筛选可回收物理组。

| 配置 | 稳态 token/s | 整批 token/s | 平均 TTFT 秒 | 平均 TPOT ms |
| --- | ---: | ---: | ---: | ---: |
| Ember 同期基线 | 1704.7 | 1727.6 | 10.11 | 26.82 |
| Ember 三项组合 | **1887.6** | **1875.3** | 5.54 | 28.55 |
| P0-2 SGLang 1.0.0 | 1821.5 | 1643.0 | 5.96 | 29.31 |
| P0-2 vLLM 0.35.0 | 1783.4 | 1771.8 | 5.26 | 30.81 |

**收益来自请求更替。** 相对同期基线，稳态提高 10.73%，窗口缩短 3.73 秒，其中 3.52 秒（94.4%）来自第 49152 至 73728 个输出 token 之间。已有输出的平均并发从 46.58 提至 61.07。单独扩大分块使稳态下降 1.78%，叠加注意力选型和回收筛选后才同时改善吞吐与 TTFT。133 条输出逐 token 一致，零抢占、零 LOAD 捕获。

**正式路径复验。** [同卡正反序对照](experiments/2026-12-12-tp-production.md)中，Ember 稳态 1879.4 / 1881.3 token/s，比 SGLang 高 3.09% / 3.30%，比 vLLM 高 4.39% / 5.54%。整批吞吐分别领先 13.82%–14.06% 和 4.66%–5.98%。同归档消融中，请求更替段贡献稳态节省时间的 96%。与 vLLM 对比时，更替段耗时相差不足 0.03 秒，主要优势来自前后两段。正式路径平均 TTFT 仍比 vLLM 慢 0.13–0.28 秒。上表保留早期消融和历史热组，论文对外吞吐采用这两轮正式测量。

### P0-3 · 从启动到达标服务（首轮已完成）

[实验与复算](experiments/2026-12-13-p03-service.md) · [论文图](figures/2026-12-13-p03-service.pdf) · [交互查看](figures/2026-12-13-p03-service.html)。Qwen3-32B TP4，444 条请求从进程启动起按计划到达。150 秒内 Ember、SGLang + Foundry、SGLang、vLLM 基本达标 411 / 231 / 171 / 173 条，严格达标 32 / 28 / 17 / 14 条。

Ember 比 SGLang + Foundry 早 29.65 秒就绪。用同一 Ember LOAD 推迟到第 35.02 秒才放行，150 秒内基本达标数从 411 降至 245，少了 166 条，相当于两系统实测差额 180 条的 92.2%。

每卡少给 KV 800 MiB 后，150 秒内基本达标数仍为 411，严格达标数从 32 变为 38。

将启动等待计入 TTFT。第 90–150 秒到达的 171 条请求，四家均满足基本门槛，严格达标分别为 14 / 23 / 18 / 15 条。

**流式服务。** [混合批限额](experiments/2026-12-13-streaming-prefill.md)只在至少四分之一请求槽空闲、没有待接纳请求且正在解码时限制 prefill。同一份 TP4 LOAD 归档下，444 条持续到达请求的严格达标数从 36 提高到 410（8.1% → 92.3%）。C64 稳态 1874.36 → 1879.85 token/s，未观察到回退。基本达标数 416 → 410，首条达标完成 12.27 → 14.06 秒。

**启动积压。** [按首 token 截止时间调整 prefill](experiments/2026-12-13-deadline-prefill.md)时，用到达时间、前面等待的输入量和当前请求未处理的行数估算剩余时间。Qwen3-32B TP4，从固定 512 改成动态限额，就绪后清空同一批 21 条请求由 8.03 秒缩短至 6.34 秒，排空后严格达标 410 → 416 / 444。C64 正反序稳态均值 1880.57 → 1879.16 token/s（-0.075%）。启动期 27 条请求出现超过 100 ms 的出词间隔。 [动态 prefill 默认启用](experiments/2026-12-13-default-prefill.md)后，以未提供调度参数的新默认值对照显式不限额。同归档 Qwen3-32B TP4，444 条持续到达请求严格达标 37 → 416 条。C64 稳态均值 1884.27 → 1877.47 token/s（-0.36%）。

**不同到达率。** [固定动态 prefill 参数的到达率对照](experiments/2026-12-13-arrival-rate.md)覆盖 7 档实际负载。Qwen3-32B TP4 固定参数，动态组在 1.48、2.96 请求/秒时全程严格达标率为 97.3%、93.7%。3.70 请求/秒时每秒完成 2.83 条严格达标请求，为实测最高值。5.92 请求/秒时仅 5.6% 达标，7.40 起两组均为零。 各档全程输出 token/s 与同版不限额组相差不到 1%。

**恢复期间的调度。** [有界穿插解码对照](experiments/2026-12-13-backlog.md)。固定 4.44 请求/秒，积压后穿插纯解码步使两轮严格达标从 267 / 272 增至 308 / 309 条（每组 444 条），第 30 秒后到达的 295 条均达标。C64 稳态 1875.10 → 1875.43 token/s。5.92 请求/秒时仅多达标 3 / 7 条，基本达标减少，全程输出吞吐低约 1.3%。 该策略保持可选。

### P0 · 其余待验证项

1. **给出可检验的依赖规则。** [InitContract](../ember/graphs/init_contract.py)描述有序初始化，实际并行顺序由 worker 和图管理器实现。画出 SAVE 记录、LOAD 绑定、首次读取和最后访问的依赖图。沿用[现有测试](../tests/test_restore_pipeline.py)，延迟或中断一个 rank 的传输，验证无提前执行或误报 Ready。覆盖错版归档、临时区污染、前缀复用和回收后重用。同批形核对 logits、token 和零 LOAD capture，另以独立参考检查任务质量。
2. **固化复现入口。** 把[阶段消融](experiments/2026-12-12-load-stage-pair.md)依赖的临时补丁、启动配置、归档生成、测量与复算脚本整理成可版本管理的入口。保存源码与未提交 diff、依赖和归档哈希。探索每组一次，投稿主结果另安排交错配对并报告波动。

### P1 · 决定第二贡献和适用范围

- **显存归因。** [当前版本的显存归因](experiments/2026-12-13-memory-attribution.md)已覆盖工作区、激活、图池、权重和按需 KV。固定 KV 时单独共享 attention，稳态仅变化 +0.27%。后续若要主张额外 KV 改善达标吞吐，需要将持续到达的活跃集推至容量边界。
- **迁移验证。** 先在 [Qwen3 MoE／EP4](experiments/2026-12-11-ep-initplan-startup.md)复验相同依赖规则，定位 [HF 贪心分叉](experiments/2026-12-10-native-ep.md)的首个位置、专家路由和质量差异。已有反例中，EP prefill 前移使 Ready 提前 0.608 秒，Ready 加首次请求反而慢 0.184 秒。按结论范围再选另一模型族或硬件验证。

**成稿决策**　开篇用 Foundry 恢复后还剩哪些等待引出设计。主图展示 A/B/C 对首个正确结果的作用，第二张图展示从启动到稳定服务的达标请求。显存复用已有同版本的独立归因和固定预算吞吐证据，第二项贡献聚焦持久化图约束下的资源复用与可用 KV 容量。

**维护与范围**　新证据改变判断时更新对应行、日期和实验链接，保留反例。跨框架差距包含实现与配置差异。各组启动消融有各自的基线和计时边界，时间与显存差额均不能跨实验相加。主实验 A 一次，B/C 因控制点前波动反序复测一次，权重页缓存已热，首个结果从 Popen 连续计时。延后等待的收益包括图提交前的准备，不能全部归给图构建与 H2D 的直接重叠。[当前 native](../ember/distributed/config.py) 不支持完整 worker 准备与 prefill 图组合，在线捕获需先对齐图集与执行路径再量化持久化总收益。SGLang TP4 预取为研究扩展，冷权重仅驱逐实验专用文件，未清系统缓存。旧版开环负载有单独预热，预算和当前版本不同。历史表中的两段合计不含中间的测量等待。早期 800 MiB 是人为控制的 KV 容量差，本轮 896 MiB 来自 Qwen3-32B 实际工作区共享。激活极端对照不作跨框架结论。单次有限批次结果不代表稳态收益，[EP 跨框架对照](experiments/2026-12-12-ep-c4-ember-foundry.md)含拓扑差异。图调度与混合分桶默认关闭，单图消融保留完整归档。未用图的文件体积不能换算为可回收显存或启动时间。全局 SAVE 规划与按负载裁剪归档仍属研究设想。资源 Schema 扩展、进一步图恢复加速和跨 rank 模板研究沿用暂停状态。
