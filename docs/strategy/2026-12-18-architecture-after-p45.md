# Ember P45 后的架构差距与建设顺序

后续见 [P54 后的架构对照与建设计划](2026-12-18-architecture-after-p54.md)。

2026-12-18 · 原规划，P46–P50 已有[实施结果](../experiments/2026-12-18-continuous.md)。下文的 CLI 拒绝和串行调度为实施前状态。第二批见[P51–P54](../experiments/2026-12-18-scale.md)。

2026-12-18 · 建议稿 · [上一轮规划](2026-12-17-architecture-gaps.md) · [P42–P45 实测](../experiments/2026-12-18-extensions.md)

**建议 P46–P48 先让新能力进入同一套请求调度和图恢复流程，P49–P50 再补量化质量和专家并行。** 最直接的验收是同一台 Qwen3.5 服务同时收到普通请求和 MTP 请求时，两者都能持续输出，且不同请求可以共享一次验证图重放。之后再按实测决定哪些能力值得扩大覆盖。

## 为什么先做这几项

1. **入口与执行能力已有偏差。** [CLI](../../ember/entrypoints/cli.py) 注册了 `--mtp`，但 hybrid 允许参数列表漏了 `mtp`。h20 上 CPU 运行 `python -m ember.cli --task hybrid --model "$M/Qwen3.5-0.8B" --task-device cpu --mode eager --mtp --prompt test --max-new-tokens 1` 在解析阶段返回 `unsupported text task arguments: mtp`，退出码 2。[P45 实验](../../experiments/extension_mtp.py)直接构造 `TextConfig(mtp=True)`。部署入口需要一起验收。
2. **混合批会改变执行方式。** [TextWorker._iteration](../../ember/distributed/text_worker.py) 在准入循环内同步调用 `_mtp.generate`，直到整条请求结束才继续处理其他请求。[MTP](../../ember/models/mtp.py) 只有一套私有状态和一个回滚点。另一边，[分布式采样](../../ember/sampling/sampler.py) 要求本轮没有预填充、所有解码行都投机才做批量验证，混批时退回普通采样。二者都需要调度器按行决定本步验证宽度。
3. **算子正确、模型任务质量、服务收益要分别回答。** P43 的 49.9% 是专家权重和比例的存储降幅。相对误差 1.45×10⁻⁴ 的参考也使用同一份 INT8 权重。P44 首层受控因子证明换槽隔离。P45 单条计数请求 248.3 → 260.2 输出 token/s，增加 102 MiB/卡。下一次应分别检查 BF16 任务质量、多请求公平性和计入全部开销后的吞吐。

## 与两个稳定版对照

按 GitHub 正式发布和 PyPI 交叉核对 [vLLM v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)（[PyPI](https://pypi.org/project/vllm/0.35.0/)）及 [SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0)（[PyPI](https://pypi.org/project/sglang/1.0.0/)）。以下链接固定到发布标签。Ember 依据 h20 与本地一致的 `7d4aca8` 加 P45 工作区，审查前差异内容归一化 SHA-256 前缀 `aa0392788939`。

| 领域 | vLLM 对照点 | SGLang 对照点 | Ember 当前边界与待补模块 |
| --- | --- | --- | --- |
| 模型、任务和并行继承 | [模型注册表](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/models/registry.py)覆盖混合模型和序列、token 分类 | [Qwen3.5](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/models/qwen3_5.py)包含分片线性注意力和 MoE 变体 | [分布式适配器和文本任务](../../ember/models/adapter.py)分开选择。混合生成、向量、重排共用图管理器，当前限 TP1。缺跨任务的能力声明、混合模型 TP、通用编码器与分类头 |
| 调度与投机 | [调度器](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py)按请求跟踪投机 token 和编码输入，[配置](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/speculative.py)区分草稿类型 | [批次](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/schedule_batch.py)携带投机与递归状态，[算法配置](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/fields/spec.py)支持多种草稿 | 已有查表、小草稿、拒绝采样和单步 MTP。缺逐请求验证预算、批量 MTP 状态、混批推进和设备端概率校正 |
| 状态与分层缓存 | [混合缓存](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/kv_cache_manager.py)管理缓存组与状态检查点，[连接器](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/kv_transfer/kv_connector/v1/base.py)分层装卸 | [HiCache](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/hicache_storage.py)定义存储后端、多个池与传输结果 | 已有滑窗、MLA、[联合前缀](../../ember/scheduling/recurrent.py)、[主机缓存](../../ember/cache/host_prefix.py)及[同机交换](../../ember/cache/transfer.py)。缺跨实例持久缓存后端、异步回填及多种状态共同提交 |
| MoE 和低精度 | [并行配置](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/parallel.py)包括专家放置、负载均衡、All-to-All 后端 | [执行配置](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/fields/exec_.py)包括专家通信和动态再平衡 | [专家实现](../../ember/models/expert_parallel.py)按连续编号切分，[INT8 算子](../../ember/models/int8_experts.py)已验 TP1。缺真实负载统计、可替换映射、按目标 rank 分发与归并及低精度 EP 验收 |
| LoRA 与在线发布 | [LoRA 配置](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/lora.py)区分专家秩、CPU 驻留和分片，[引擎](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/core.py)有暂停与缓存重置 | [LoRA](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/fields/lora.py)支持重叠装载，[服务入口](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/entrypoints/http_server.py)有多种权重更新方式 | 已有多副本换槽、[常驻装卸](../../ember/engine/resident.py)及[副本修复](../../ember/engine/replica_pool.py)。弹性池要求固定 LOAD 归档且排除 LoRA 图。缺底座版本路由、灰度、回退、修复后版本对齐及专家 LoRA |
| 多模态与外部接口 | [Qwen3-VL](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/models/qwen3_vl.py)接入图像和视频处理，[聊天协议](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/openai/chat_completion/protocol.py)区分推理等字段 | [输入处理](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/tokenizer_manager.py)有异步批量分词和多模态传输，[HTTP](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/entrypoints/http_server.py)有分类及 Responses 入口 | [动态视觉](../../ember/models/dynamic_vision.py)已在模型设备上编码、缓存双图。原生图文可用，[标准聊天](../../ember/serving/openai.py)仅接收文本，[混合任务](../../ember/execution/text_protocol.py)要求预格式化输入。缺编码预算、跨请求视觉合批、图文聊天、视频与音频、通用分类与 Responses |
| 服务治理和观测 | [引擎指标](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/metrics/loggers.py)跟踪 KV 使用和抢占 | [观测指标](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/observability/metrics_collector.py)跟踪各类队列、缓存命中、投机接受率 | 已有 SSE、取消、限流、[响应直方图](../../ember/serving/metrics.py)和引擎统计。缺按副本和阶段关联的请求追踪、持续过载及真实慢读验证、统一的多任务超时与公平调度 |
| 拓扑与分布式 | [并行轴](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/parallel.py)包括 PP、多节点、预填充及解码上下文并行 | [并行参数](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/fields/parallel.py)包括 PP、节点及上下文切分 | [同机拓扑](../../ember/distributed/topology.py)已有 DP、TP、EP，组宽 1/2/4，部分轴共组。缺多机启动和故障域、PP 跨段调度、上下文分片和更通用的并行组映射 |

## 建议先做 P46–P50

| 阶段 | 改动和复用位置 | 代表验证与决策 |
| --- | --- | --- |
| **P46 统一部署入口和能力检查** | 修复 hybrid 的 MTP 白名单。把模型、任务、并行轴和可选能力从[适配器](../../ember/models/adapter.py)与[已有能力检查](../../ember/execution/capabilities.py)提供给 CLI、Python 和 HTTP。SAVE 记录会影响图的选项，LOAD 报告实际选择和拒绝原因 | 对同一 Qwen3.5 归档经 CLI 与 Python 启动，核对 HTTP 普通请求、投机请求和图桶。错误组合在分配设备前拒绝。普通部署不导入草稿、视觉、MoE 或 LoRA 后端。先修真实不一致，再扩展共用规则 |
| **P47 让 MTP 逐步参与连续批处理** | 把完整生成循环拆成一次提案、验证和提交。复用 [Scheduler](../../ember/scheduling/scheduler.py)、[递归状态](../../ember/cache/recurrent.py)和取消流程。按行保留可写页、草稿进度、检查点与随机状态，先保留单行验证图 | Qwen3.5-0.8B TP1，长 MTP 请求中插入普通短请求。验证短请求在长请求结束前产出，取消与拒绝后页和状态归还，输出与逐条参考一致。记录等待和最长输出间隔，单独判断公平性 |
| **P48 批量验证图与采样成本** | P47 通过后，在 [TaskExecution](../../ember/execution/text_execution.py) 复用现有图桶，SAVE 固定验证行和检查点容量，LOAD 只绑定本次行号。先做贪心批量图。对非贪心统计返回字节与主机时间，确有瓶颈再做设备端校正 | 同一 Qwen3.5 TP1 C4，固定长短混合输入和预算，比较同一 MTP 归档关闭和启用投机请求。检查实际批宽、接受率、回滚、TTFT、TPOT、稳态吞吐及额外显存。另用普通归档核算部署增量。确认回退则保留普通默认路径 |
| **P49 补量化组合的质量对照** | 先用 Qwen3-30B-A3B TP1，复用[固定题及评分器](../../experiments/precision_checks.py)与 [P43](../../experiments/extension_moe.py)。同输入、同分词器对照 BF16 和仅专家 INT8，另核对同一量化权重的算子误差 | 报告逐题差异、正确率、首个分歧、输出吞吐和实际峰值。出现系统性差异先查比例、投影与路由，再决定布局。第二个独立问题是同一适配器在 BF16 与 INT8 底座上的质量，用相同因子分别绑定，单独验收 |
| **P50 专家负载与布局** | 沿用 P49 模型，选同机 EP2。检查本地权重、非本地路由和归并。采样各层专家 token、各 rank 等待与通信字节。确认偏斜后才在 [GroupPlan](../../ember/execution/planning.py) 和[权重切分](../../ember/weights/expert_slices.py)持久化逻辑专家到物理槽映射 | 同一量化格式和 EP 拓扑比较连续切分与静态重排，分离校准和计时输入。若通信占主导，转向按目标 rank 派发。仅在负载随时间明显漂移时考虑动态重平衡。以最慢 rank 和端到端吞吐判断收益 |

P46 是公共入口。P47 → P48 解决服务可调度性，P49 → P50 解决量化与专家扩展性，两条顺序之间没有算法依赖。实现仍沿用同一套 [启动计划](../../ember/execution/startup.py)、[执行资源](../../ember/resources/execution_resources.py) 和 [GraphManager](../../ember/graphs/graph_manager.py)。记录决策需要的计数器随各阶段补齐，避免对关闭的能力增加启动探测或逐 token 检查。

## 第二批与按需建设

| 建议顺序 | 最小可交付结果 | 启动条件 |
| --- | --- | --- |
| P51 混合模型进入分布式主线 | 同一 Qwen3.5 文本骨干 TP1 → TP2，按本地头数切分历史和递归矩阵。先对齐 logits、取消与前缀命中，再验证图恢复、权重装载和吞吐 | P46 的模型与任务声明稳定。首组使用已有小模型验证分片语义 |
| P52 图文聊天和编码预算 | 原生与聊天入口共享提示模板、图像身份和位置。按实际视觉 token 准入，限制在途编码显存，缓存热命中与未命中分开统计 | 复用 [P41 双图](../experiments/2026-12-17-hybrid-vision.md)，检查图像顺序、取消、混合文本首 token 和缓存隔离 |
| P53 版本化模型发布与恢复 | 在常驻 Worker 和副本池上做候选归档准备、就绪校验、切换、旧请求排空及失败回退。把 KV、视觉、适配器身份绑定到模型代次 | 先做同机两副本，故障注入验证无串版、无重复流式输出。测从切换请求到首条正确输出、服务中断和双版本峰值 |
| P54 可插拔外部前缀存储 | 从已有主机缓存接一个本地持久层，先支持整页文本前缀。用模型、布局、内容和代次校验，异步读完统一发布，丢失时重算 | 真实重复前缀超过主机容量且预取可能快于重算时启动，比较命中和未命中两种请求的 TTFT 与内存成本 |
| 后续按负载选择 | 单机放不下模型时优先多机与 PP，超长上下文受单组 KV 限制时评估上下文并行。明确业务需要后再接双向编码器、通用分类、视频音频、多候选、Responses 或独立分词进程 | 每次选一个能触发现有限制的真实模型或请求。P34 分离部署性能优化和跨 rank 图模板保持暂停 |

## 验收与范围

沿用[建设原则](../team/project.md#功能扩展与启动成本)和[实验约定](../../AGENTS.md)。每阶段先验 CPU 正确性、导入边界、关闭时的图桶与驻留资源。启用组统一新进程 LOAD 对 LOAD，固定版本、硬件、并行配置、显存预算、请求集、预热和稳态窗口。报告 Ready、首条正确输出、稳态有效吞吐、并发、抢占、尾延迟、请求显存和实际生效的图及算子。SAVE 成本单列。每组一次，异常先定位。涉及公共路径时复用[原有 TP4 C64](../experiments/2026-12-12-steady-transfer.md)并按受影响的并行配置分别验证。

本次是架构审查与 CPU 入口复现。外部版本按各自源码列举，配置项不代表所有模型和组合均可用。规划时未运行跨框架性能比较。P51–P54 的实际范围见第二批报告。P45 现有数字只适用于[报告中的代表配置](../experiments/2026-12-18-extensions.md)。
