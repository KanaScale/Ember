# Ember 架构差距与 P36 起建设计划

本页保留 P36 启动时的判断和 P41–P45 结果。后续见 [P45 后的架构对照与 P46 起建设建议](2026-12-18-architecture-after-p45.md)。

2026-12-17 · 规划稿。**P34 暂停优化。建议先让不同层按需保留状态，再让同一模型执行框架返回不同类型的结果。** P36 从滑窗层的实际显存入手，P38 用一个新架构验证通用性，到 P40 打通生成、向量、打分三种任务。

保留[严格分离、批量交接和可选解码分流](../experiments/2026-12-17-handoff.md)的现有代码、默认值、归档和数据。暂停分流阈值、交接批宽、尾部排空与 PD 传输性能调优。P31–P33 的 KV 交换、主机缓存、路由和 P35 的副本管理照常作为已有模块使用。

## 本轮判断

Ember 已有独立的模型执行、连续批处理、前缀树、分块预填充、TP / EP / DP、图持久化、弹性 KV、采样、约束、投机、LoRA、量化、图文和 HTTP 服务。最影响新模型接入的两个约束是**每层历史如何保留**和**请求完成后返回什么**。这两处都涉及资源生命周期，适合放进 Framework 与 Foundry 共同使用的计划。

| 模块 | Ember 现在能做什么 | 对照后还要补什么 |
| --- | --- | --- |
| 模型与任务 | [注册表](../../ember/models/adapter.py)内置 Qwen3、Llama、Qwen3 MoE、MiniCPM3 四类入口，支持按需加载外部适配器。LLaVA 通过拆分视觉塔接入 | 通用非生成任务执行、池化、分类和重排。外部注册仍以 DenseTPAdapter 为入口，需验证不同骨干和输出的组合。[vLLM 注册表](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/models/registry.py) · [SGLang 服务入口](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/entrypoints/http_server.py) |
| 注意力和状态 | [全局与滑窗层](../../ember/cache/layer_attention.py)按不同窗口执行，仍共享绝对页表。MLA 已有[双平面映射和调额](../experiments/2026-12-17-elastic-mla.md) | 窗口外物理页回收、跨层组前缀命中、递归状态与卷积历史的保存和恢复。[vLLM 混合缓存](https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/) · [SGLang 混合模型](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/models/qwen3_next.py) |
| 多模态 | [LLaVA-1.5](../experiments/2026-12-17-precision-llava.md) 有真实图文验证，按需启动 CPU 编码器，固定视觉槽，原生接口支持多图 | 变分辨率、动态视觉 token、编码结果复用、GPU 编码、聊天接口中的图像消息，后续再看视频与音频。[vLLM Qwen3-VL](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/models/qwen3_vl.py) · [SGLang Qwen3-VL](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/models/qwen3_vl.py) |
| 量化、专家和适配器 | [低精度投影与 KV](../experiments/2026-12-17-precision-plan.md)、[LoRA 混批和换槽](../experiments/2026-12-17-lora-scale.md)、Qwen3 MoE 专家切分均有独立验证 | 量化专家、专家负载统计与重排、低精度底座叠加 LoRA、DP 换槽一致性。先做单一组合，逐项验证。[vLLM 并行配置](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/parallel.py) · [SGLang EP](https://docs.sglang.io/docs/advanced_features/expert_parallelism) |
| 采样与投机 | [分数图、约束和 Logprobs](../experiments/2026-12-17-scored-decode.md)。[投机路径](../../ember/sampling/speculation.py)有历史查找、独立草稿和批量贪心验证 | 非贪心拒绝采样及概率校正、混合批验证、MTP 或 EAGLE 类草稿接口。分数输出还要与请求级采样策略组合。[vLLM 投机配置](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/speculative.py) · [SGLang 投机](https://docs.sglang.io/docs/advanced_features/speculative_decoding) |
| 服务前端 | [HTTP](../../ember/serving/server.py) 与[文本兼容接口](../../ember/serving/openai.py)支持单输入单候选、SSE、工具调用、取消、过载保护。部分选项等待完整结果再发送 | 统一多任务请求与错误语义、增量解码、慢客户端背压、可独立扩展的分词与输出处理。是否拆进程用并发测量决定。[vLLM 架构](https://docs.vllm.ai/en/stable/design/arch_overview/) · [SGLang 分词](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/tokenizer_manager.py)与[反分词](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/detokenizer_manager.py) |
| 可观测性与运维 | 已有健康检查、基础计数、阶段时间、[优化选择报告](../../ember/execution/capabilities.py)、[同机副本排空和重建](../../ember/engine/replica_pool.py) | 在线队列、TTFT、TPOT 分布，按副本和请求关联缓存、抢占及图执行。在[常驻 Worker](../../ember/engine/resident.py)的装卸之上补齐线上模型版本切换与回滚。[vLLM 指标](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/metrics/loggers.py) · [SGLang 指标](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/observability/metrics_collector.py) |
| 分布式与缓存层级 | [本机拓扑](../../ember/distributed/topology.py)的 TP、EP 组宽为 1、2、4，支持 DP 组合。已有同机 KV 交换和有界主机前缀缓存 | 多机进程管理、PP、长上下文切分、外部缓存后端和跨实例一致性。[vLLM 并行](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/) · [vLLM KV 接口](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/kv_transfer/kv_connector/v1/base.py) · [SGLang PP](https://docs.sglang.io/docs/advanced_features/pipeline_parallelism)与[HiCache](https://docs.sglang.io/docs/advanced_features/hicache_design) |

## 第一批建设

### P36 让滑窗真正释放显存

[当前实现](../../ember/cache/layer_attention.py)将窗口传给注意力后端，但页面仍按完整历史分配。[P21 的同权重数据](../experiments/2026-12-17-precision-plan.md)中，全局 FP8 KV 与叠加 32 层滑窗的请求峰值分别为 19119.7 和 19363.7 MiB/卡。两组注意力语义不同，只能用来说明已有结果未体现节省。**本阶段的对照必须让两组执行相同的滑窗。**

1. SAVE 在现有 [KV 容量规划](../../ember/cache/capacity_plan.py)和[资源 Schema](../../ember/resources/resource_schema.py)中表达层组、窗口、页粒度、保留规则与表地址。相同布局的全局层继续使用原页表，旧归档按原合同读取。
2. LOAD 直接绑定表和物理预算。请求期按绝对位置计算可释放范围，保留当前分块仍需读取的历史、共享前缀和正在复制的页。所有组都可恢复的位置才可作为前缀命中边界。普通稠密模型保留单表路径。
3. CPU 先验跨页、跨窗口、未对齐前缀、写时复制、抢占、取消和物理页复用。GPU 用一组 Qwen3-32B TP4，复用 P21 的 FP8 W8A8、FP8 KV、32 层全局与 32 层滑窗交替、窗长 1024、每卡预算参数 32008 MiB。对比相同窗口下全量留页与按需回收，核对逐 token、实际映射峰值、整卡请求峰值和 C64。窗口配置仅用于受控对照。
4. 完成标准为越过窗口后局部层驻留量有界、全局层历史正确、LOAD 后可以重放且无确认的稳态回退。映射减少与整卡显存收益分开记录。若整卡峰值未降，先查对齐、保留区和工作区再决定是否默认启用。

### P37–P40 扩展模型与任务

| 阶段 | 建设内容 | 代表验证与完成标准 |
| --- | --- | --- |
| P37 非 KV 状态 | 增加按请求归属的卷积历史与递归状态。SAVE 描述张量布局、更新边界和可恢复点，LOAD 绑定固定槽。调度器负责取消、重算和跨请求隔离 | 先用短序列对照逐步与分块状态，再测真实层。历史已被覆盖时只能从有效检查点重算。验证分叉后状态互不污染、取消后槽归还 |
| P38 混合模型 | 以 [Qwen3.5-0.8B 配置](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json)的文本骨干为候选，接入线性注意力和全注意力交替执行。沿用注册、权重装载、图和启动计划 | 一个真实检查点对齐参考 logits 和贪心输出，跨分块、前缀复用与重算，完整 SAVE → 新进程 LOAD → 稳态服务。单层正确不计整模型通过 |
| P39 向量任务 | 由适配器声明输出形态和结束条件，复用[预填充隐藏状态](../../ember/graphs/serial_prefill.py)。以 [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)接入最后有效 token 池化、归一化和 `/v1/embeddings` | 对齐参考向量和检索排序，检查变长、填充、分片归并。当部署只提供向量时，验证不创建生成专用图桶和解码驻留区。记录请求/秒、输入 token/s、延迟及显存 |
| P40 打分与重排 | 复用 P39 的任务完成协议与[词表投影](../../ember/execution/score_rows.py)。以 [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)接入文本对模板、指定 token 打分和 `/v1/rerank` | 对照参考打分及排序，验证跨请求合批、原文档索引、截断和取消。单列文本对/秒和 P99。通用分类头、双向编码器另行接入 |

P36、P37 逐步建立状态管理能力，P38 验证两类状态在同一模型内运行。P39–P40 依赖任务输出契约，可独立于 P37–P38 推进。若新模型检查点暂不可用，优先推进 P39，不把等待资源变成主线阻塞。

## 后续顺序

| 阶段 | 优先补齐的模块 | 首个可验证结果 |
| --- | --- | --- |
| P41 | 动态多模态 | [Qwen3.5 双图验证](../experiments/2026-12-17-hybrid-vision.md)已完成。按实际 token 规划视觉槽和缓存身份，验多图并发与取消，纯文本不导入视觉后端 |
| P42 | 请求前端与观测 | [混合 SSE](../experiments/2026-12-18-extensions.md) 已验增量解码、流式延迟分布、慢读、断连和回收 |
| P43 | 量化与 MoE | [INT8 专家](../experiments/2026-12-18-extensions.md) 已验完整模型图恢复、实际路由和工作区。待评估质量、重排与通信 |
| P44 | LoRA 组合支持 | [INT8 加 LoRA](../experiments/2026-12-18-extensions.md) 已验双副本版本一致、在途请求隔离和混合吞吐 |
| P45 | 投机解码 | [投机采样与 MTP](../experiments/2026-12-18-extensions.md) 已验概率校正、失败回滚和单步持久化验证图。下一步评估多请求合批 |

多机 PP、上下文并行、外部 KV 存储及跨实例控制面按实际集群需求排期。多硬件后端和大规模模型目录优先级更低。现有 Foundry 归档、模型执行和调度继续共用一条主线。

## 各阶段共用验收方式

- 按[功能扩展原则](../team/project.md#功能扩展与启动成本)扩展现有适配器、GroupPlan、StartupPlan 与资源 Schema。按算子、局部形状、状态归属和后端能力选择，只有影响布局或重放语义的变更才进入归档身份。
- 每阶段先跑[新进程导入隔离](../../tests/test_feature_imports.py)与相关 CPU 测试。关闭时检查主进程和 Worker 的新增依赖、图桶、预留显存及热路径。启用时计入第一次真实请求，单列 SAVE 准备成本。
- 以同版 Qwen3-32B BF16 TP4 为关闭组，配一组代表性启用任务。按[项目约定](../../AGENTS.md)使用累计优化、对应 SAVE、同硬件预算和固定负载，LOAD 对 LOAD。生成任务记录 Ready、首 token、首条完成、请求峰值、正确性、有效并发、抢占和稳态输出 token/s。非生成任务使用有效结果吞吐并保留生成回归。
- 每组先测一次，异常再定位。变更多种并行配置的公共路径时按受影响配置分别验证。报告同一条主线随功能增加的成本，未启用功能的启动开销和启用后的任务收益分别列出。

## 对照口径

2026-12-17 通过 GitHub 发布页与 PyPI 交叉核对 [vLLM v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)（[PyPI](https://pypi.org/project/vllm/0.35.0/)）和 [SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0)（[PyPI](https://pypi.org/project/sglang/1.0.0/)）。Ember 按本机和 h20 一致的 `7d4aca8` 加未提交工作区核对。上表优先引用对应发布标签源码，官方在线文档补充设计说明。

范围限于通用推理服务。已有模块按代码和项目实验区分覆盖范围，缺失指当前主线未找到对应的完整执行或服务路径。表中外部能力按具体来源列举，不假定两个框架在所有模型与组合上等价。P36 以后均为建议计划，本次未运行性能对照，不据此作跨框架性能排名。
