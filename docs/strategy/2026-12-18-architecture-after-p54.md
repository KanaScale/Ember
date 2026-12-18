# P54 后的架构对照与建设计划

后续见 [P63 后的架构对照与建设计划](2026-12-18-architecture-after-p63.md)。

2026-12-18 已有 [P55–P59](../experiments/2026-12-18-inheritance.md) 和 [P60–P63](../experiments/2026-12-18-composition.md) 实施结果。下文的 CPU 限制与框架对照保留规划时状态。

2026-12-18 · 建议稿 · [上一轮规划](2026-12-18-architecture-after-p45.md) · [P46–P50](../experiments/2026-12-18-continuous.md) · [P51–P54](../experiments/2026-12-18-scale.md)

**建议 P55–P59 聚焦 Qwen3.5。** 让同一模型在 TP1、TP2 上继承启动优化和请求控制，普通采样可以独立部署，MTP 与图像编码按需加入。最有价值的验证是增加一种能力后，关闭时普通服务的依赖、图桶和显存不变，打开后同一调度器仍能服务不同类型的请求。

## 新发现

在 h20 用已有 Qwen3.5-0.8B 权重做一次 CPU eager 检查。按 [HTTP 参数解析](../../ember/serving.py) 的 `options(payload,False)` 将选项传入 [TextWorker](../../ember/distributed/text_worker.py) 的 `submit_generation("The capital of France is",1,...)`。FP32、上下文 64、最大批量 2、块长 8、9 块、分块 8。

| 单独传入 | 实际结果 | 原因 |
| --- | --- | --- |
| `temperature=0` | 11751，Paris | 解析器消去零温度，走贪心 |
| `temperature=0.7` | 要求开启 MTP 和宽度 1 | 普通[图输出](../../ember/models/qwen3_5.py)已经取 argmax |
| `priority=1` 或 `timeout_ms=20000` | 各自触发相同的 MTP 错误 | `_generate` 把所有剩余选项都送进 MTP 分支。入口队列 maxsize 为 0，没有排队上限 |
| `n=2` | 参数解析拒绝 | 目前只提供单候选 |
| 另构造 CUDA `TextConfig` | TP2 纯文本配置通过，分别叠加 MTP 或视觉缓存均拒绝 | [部署检查](../../ember/execution/text_protocol.py)主动限制组合 |

启动方面，[HybridGroup](../../ember/distributed/hybrid_group.py) 已复用进程和控制管道，但 [原生 LOAD 引导](../../ember/distributed/engine.py)只为常规 worker 选择。混合模型先构造 TextCodec，再启动工作线程，子进程初始化 Gloo 后进入本地加载和屏障。P51 的 TP1、TP2 Ready 分别为 3.095 和 4.016 秒。这些不同的步骤是待测候选，两组的 0.921 秒差值也包含并行度变化。

## 稳定版架构对照

本次直接核对 GitHub 正式发布与 PyPI 的 [vLLM v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)（[PyPI](https://pypi.org/project/vllm/0.35.0/)）和 [SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0)（[PyPI](https://pypi.org/project/sglang/1.0.0/)）。下列对照固定到发布标签。Ember 依据 h20 和本地一致的 `7d4aca8` 加 P54 工作区，审查前 240 个差异文件归一化 SHA-256 前缀 `2be5805a31e1`。

| 领域 | vLLM | SGLang | Ember 已有能力与剩余差距 |
| --- | --- | --- | --- |
| 模型和任务 | [Qwen3.5](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/models/qwen3_5.py)文本、MoE、条件生成，[注册表](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/models/registry.py)含 BERT 和 token 分类 | [Qwen3.5](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/models/qwen3_5.py)含分片线性注意力、MoE 和条件生成 | [模型适配](../../ember/models/adapter.py)与文本任务分开选型。混合模型已验 TP2 文本，向量与重排已有专用实现。待补混合 MoE、通用双向编码器、分类头与跨任务并行继承 |
| 调度与生成 | [调度器](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py)跟踪投机 token、结构化输出和编码预算，[采样参数](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/sampling_params.py)独立 | [批次](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/schedule_batch.py)携带递归、视觉和投机状态，[采样器](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/sampler.py)处理概率和 logprobs | Dense 有约束、采样及草稿验证。混合模型 TP1 有批量 MTP，普通生成限贪心。[Dense 投机](../../ember/scheduling/sampling.py)同批含预填充或普通行时不能走现有整批验证分支。缺按行验证预算与共享采样接口 |
| 请求控制、观测 | [FCFS 和优先级](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/scheduler.py)，[等待原因及投机指标](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/metrics/loggers.py) | [排队上限和优先级](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/fields/schedule.py)，[分队列计数](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/observability/metrics_collector.py) | Dense 有[准入限额](../../ember/scheduling/admission.py)和超时，[流式输出](../../ember/stream_output.py)有有界快照与直方图。混合、向量与重排还缺统一准入、超时和跨代次请求追踪 |
| 图文与前端 | [编码缓存调度](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py)、[Responses](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/openai/responses/serving.py) | [动态批量分词](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/tokenizer_manager.py)、[分类与 Responses 入口](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/entrypoints/http_server.py) | [动态视觉](../../ember/models/dynamic_vision.py)已支持图文聊天、缓存和预算。未命中时在主执行线程逐图编码，缺跨请求批处理和 TP 视觉交接。另缺视频音频、多候选和 Responses |
| 缓存与资源 | [混合缓存组](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/kv_cache_manager.py)、[传输连接器](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/kv_transfer/kv_connector/v1/base.py) | [HiCache](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/hicache_storage.py)区分多类池和传输结果 | [递归与 KV 联合命中](../../ember/scheduling/recurrent.py)限实例内，[外部层](../../ember/cache/external_prefix.py)限共享页文本，单个暂存任务。缺跨层一致提交、持久容量管理、读取与重算选择 |
| MoE、量化与 LoRA | [All-to-All、EPLB](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/parallel.py)、[专家和分片 LoRA](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/lora.py)、[量化注册](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/layers/quantization/__init__.py) | [专家通信及再平衡](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/fields/exec_.py)、[重叠加载 LoRA](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/fields/lora.py)、[量化注册](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/quantization/__init__.py) | 已有[多格式转换](../../ember/weights/quantize.py)、INT8 EP2、适配器换槽。缺面向目标 rank 的专家派发与归并、专家 LoRA、更多低精度混合模型组合。P50 静态重排保持输出后 530.7 → 458.4 token/s |
| 服务生命周期 | [暂停调度、清除前缀](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/core.py) | [磁盘与张量更新](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/entrypoints/http_server.py) | [发布池](../../ember/distributed/releases.py)已有就绪探针、排空、切换和回退。待验不同底座、真实进程故障、[副本修复](../../ember/distributed/replica_pool.py)后的版本一致性。缺流量灰度和统一管理入口 |
| 分布式拓扑 | [多节点、PP、预填充与解码上下文并行](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/parallel.py) | [节点、PP、注意力上下文切分](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/fields/parallel.py) | [同机 DP、TP、EP](../../ember/distributed/topology.py) 组宽 1/2/4，TP 与 EP 共组或 TP1。缺独立通信组、多机启动和故障域、流水线调度、长上下文分片 |

## 第一批建议

| 阶段 | 实施内容 | 最小验收与决策 |
| --- | --- | --- |
| **P55 混合模型继承启动优化** | 在 [StartupPlan](../../ember/execution/startup.py) 和混合 worker 间共享可复用的准备步骤。先记录分词器、进程、导入、设备、Gloo、权重、图恢复及各 rank 等待的同机时间戳。按关键路径选取准备重叠、离线权重范围和初始化计划，SAVE 固定静态选择，LOAD 报告实际生效项 | 用 P51 的 Qwen3.5-0.8B **TP2 对 TP2**，先检查输出、前缀、取消和零补捕获，再看 Ready、首 token、C4 稳态与请求显存。没有端到端收益就只保留有用的诊断 |
| **P56 统一请求控制** | 在进入采样前分离优先级、期限和生成参数。复用现有 Admission 与取消语义，队列按请求数和 token 有界，视觉预算单独记账。先接混合文本和图片，再接向量、重排的按行成本。沿用现有指标，增加等待原因与到期阶段 | 先将上面的 priority 和 timeout 复现改为回归测试。TP1 长流中插入短请求，验证同级 FIFO、过载 429、排队和执行中到期、断连、额度归零。P52 的长流、候图和普通文本共存时检查饥饿与最大输出间隔 |
| **P57 普通采样独立于 MTP** | 复用 [Sampler](../../ember/scheduling/sampling.py) 与[设备采样](../../ember/execution/device_sampling.py)。SAVE 显式选择贪心或可采样输出与工作区。普通归档保留 argmax，采样归档先补温度、top-k、top-p、种子和 logprobs。TP 下单一采样决策供各 rank 推进，避免向协调进程回传完整词表 | 用固定 logits 验概率与边界、固定种子验可复现，检查普通与采样行混批、取消后随机状态隔离。TP1 先验，再验 TP2 各 rank 一致。核对关闭时无草稿权重、额外图或采样缓冲 |
| **P58 TP2 批量 MTP** | P55 和 P57 的分片、输出契约稳定后，按本地头数分配草稿 KV 和回滚状态。SAVE 记录批宽和验证桶，LOAD 绑定本地槽。先做贪心宽度 1，共用接受位置和回滚决定，再按证据扩展非贪心 | 在 TP2 上以同一 MTP 归档切换投机请求，再用普通归档计部署增量。逐 token 对齐目标，强制拒绝、取消与槽复用。比较实际批宽、接受率、端到端和稳态吞吐。P48 的 TP1 收益单独保留 |
| **P59 视觉编码合批与文本公平性** | 在 P56 预算内，先按图像身份合并并发未命中，再按兼容网格合批。按需准备编码器，保留图像顺序和各请求位置。为等待编码的请求单独排队，避免独占文本调度步 | TP1 沿用 P52 双图，比较异图、并发同图、取消其中一条及穿插文本。统计实际编码次数、文本首 token 和最长间隔、冷热响应、稳态完成量、显存。先验证批处理价值，再决定是否值得独立流或进程 |

P55 与 P56 可分别推进。P57 复用 P56 参数拆分，P58 依赖 P55、P57，P59 只依赖 P56。第一批沿用已有模型，无需新增下载。

## 第二批按负载决定

- **P60 图文 TP2**。先比较视觉权重复制与单 rank 编码、组内分发的内存和通信成本，再固定部署计划。以双图输出、各 rank 位置、视觉预算和文本并发为验收点。
- **P61 MoE 通信**。Qwen3-30B-A3B INT8 EP2 上先区分输入已经复制与按 rank 分属两种情况。对照连续放置，测每个目标的有效行、通信字节、等待和原始舍入次序。仅在节省大于派发代价时接入固定容量路由图，再考虑动态均衡。
- **P62 模型版本与真实故障**。用可辨认的两个底座版本验证灰度、代次绑定、KV 隔离和回退。受控结束自有候选 worker，验证在途流不重复、新请求可用、修复后探针通过才接流量。记录恢复时间与双版本峰值。
- **P63 持久缓存决策**。先给本地层增加容量、回收与读取耗时估计。P54 串行恢复 193.3 ms，重算 89.6 ms，该样例至少需掩盖约 104 ms。只有存在真实重复和提前量时，再做异步回填与混合状态共同提交。校验不完整时整段重算。
- **后续按部署需求选择**。模型放不下单机时优先 PP 和多机，长上下文单组 KV 受限时做上下文并行。通用编码器、分类、音视频、Responses、专家 LoRA 和混合 MoE 分别以真实请求或 checkpoint 驱动。

## 验收与范围

遵循[项目约定](../../AGENTS.md)。每阶段先做 CPU 接口、导入边界和关闭时资源检查，再按受影响配置各取一组做同硬件、同并行、同显存预算的累计优化 LOAD 对照。分开记录 SAVE，核对归档与实际选择。测 Ready、首条正确输出、固定预热和稳态窗口的输出 token/s、有效并发、抢占、请求显存和长尾。公共路径复用 [Qwen3-32B TP4 C64](../experiments/2026-12-12-steady-transfer.md)。P54 的 4.584 秒和 1893.8 token/s 是历史参照。

本次为固定版本源码审查和 CPU 入口复核，未做外部框架 GPU 性能比较。对照项是各自源码能力，不保证任意组合可用。P52、P53、P54 启用时的稳态分别随 P59、P62、P63 补验。P60–P63 的实施及暂缓项见第二批报告。P34 性能优化和跨 rank 图模板保持暂停。
