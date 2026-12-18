# P71 后的架构对照与收尾建议

2026-12-18 · [前轮对照](2026-12-18-architecture-after-p63.md) · [建设原则](../team/project.md#功能扩展与启动成本) · [P64–P68](../experiments/2026-12-18-layout.md) · [P69–P70](../experiments/2026-12-18-precision-mixed.md)

**以单机、单副本 1/2/4 卡、现有模型的在线生成和 Foundry 持久化为目标，核心模块已基本齐备。** 建议停止按功能数量扩张，先补齐模型声明和服务入口的两处断点，随后进入同条件横向评测。单副本跨八卡、跨节点或全任务平台需要额外架构。

按用户决定暂停混合投机优化。保留 P70、P71 实现、开关、[高重复验收](../experiments/2026-12-18-mixed-tail.md)、[低重复与输出分歧](../experiments/2026-12-18-mixed-traffic.md)及服务器 `archive-verifytail`。混合投机和普通行前瞻继续默认关闭。P34 性能优化和跨 rank 图模板维持暂停。

## 已具备的主线

| 层次 | 现有实现 |
| --- | --- |
| 生命周期 | [启动计划](../../ember/execution/startup.py)、[执行规划](../../ember/execution/planning.py)、[图管理](../../ember/graphs/graph_manager.py)、[常驻运行时](../../ember/distributed/resident.py)。SAVE 规划权重与资源、捕获并归档，LOAD 恢复执行镜像及图，常驻 Worker 可停放兼容镜像 |
| 执行与调度 | [调度器](../../ember/scheduling/scheduler.py)、[调度策略](../../ember/execution/policy.py)、[采样](../../ember/scheduling/sampling.py)。连续批处理、分块预填充、抢占、准入、优先级、取消、超时、结构化输出和投机路径 |
| 状态与并行 | 分页 KV、前缀复用、弹性显存、主机和文件缓存、滑窗与递归状态。TP、DP、EP、注意力与专家独立分组。P65 已处理 KV 头复制，P66 已加入按有效历史选择短桶，P68–P69 已核对 TP2/EP4 专家归并 |
| 服务与模型 | Dense、MoE、MLA、混合注意力、图文、向量、重排、量化、LoRA。已有流式服务、[副本路由](../../ember/distributed/routing.py)、[本机副本修复](../../ember/distributed/replica_pool.py)、[灰度与回滚](../../ember/distributed/releases.py)。P67 已把混合任务接入副本池 |

## 当前实现的具体断点

h20 主工作区 `7d4aca8` 加 P71 工作区，审查前两端均为 282 个差异文件，归一化摘要前缀 `ca320aaf7da1`。CPU 直接调用配置、规划和请求处理代码。

| 复核项 | 观察 | 架构影响 |
| --- | --- | --- |
| [专家布局](../../ember/distributed/layout.py)与[模型注册](../../ember/models/adapter.py) | 读取 `extensions-20261218/moe-int8` 的 128 专家配置。四个 Worker，原名 `qwen3_moe` 在 TP4 和 TP2 都得到 expert / EP4。用同一 `Qwen3MoeEPAdapter` 注册 `audit_experts`，指定相同启动特征。仅替换内存模型类型和对应注册声明，TP4 校验通过却得到 tensor / EP1，TP2 则被拒绝 | 现有注册入口面向 Dense。[拓扑](../../ember/distributed/topology.py)、CLI、模型校验与专家规划仍按名称识别专家，扩展点尚未覆盖 MoE |
| [任务入口](../../ember/execution/text_protocol.py) | 同一 CUDA 配置，混合任务 TP2 通过，向量和重排 TP2 被拒绝。BERT 向量和 Qwen3.5 MoE 混合任务不在任务映射中 | 生成与任务侧使用不同注册和能力判断。[现有池化](../../ember/models/pooled_text.py)是 Qwen3 因果末位表示或 yes/no 投影。需通用编码器、池化及分类头才能扩展到其他任务 |
| [HTTP](../../ember/cli.py)与[指标](../../ember/stream_output.py) | 用真实处理器、内存请求和返回已完成 Future 的模拟引擎请求一次 /v1/embeddings。响应 200，前后 `ember_v1_requests_total` 都为 0。生成接口的 [options](../../ember/serving.py) 拒绝 n=2 和 cache_salt | 向量与重排走独立 respond_task，未共用生成请求计量。已有排队、首 token、TPOT、流写入直方图，缺跨任务统一统计和排队原因 |
| [并行边界](../../ember/distributed/topology.py) | DP2×TP4 需要 8 卡，TP2/EP4 需要 4 卡。TP8 被拒绝，拓扑没有 PP 和 CP 参数。[进程创建](../../ember/distributed/engine.py)依赖本地管道和文件会合 | 八卡可放两个副本，单副本执行宽度上限仍为四卡。现有 [PD 分离](../../ember/distributed/disaggregated.py)按请求阶段分工，流水线并行还要按层切分 |

## 与正式版的差距

2026-12-18 通过 GitHub 发布 API 和 PyPI 元数据交叉核对 [vLLM v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)（[PyPI](https://pypi.org/project/vllm/0.35.0/)）、[SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0)（[PyPI](https://pypi.org/project/sglang/1.0.0/)）。以下按稳定标签核对实现。

| 类别 | vLLM | SGLang | Ember 的剩余工作 |
| --- | --- | --- | --- |
| 缺少规模扩展路径 | [PP、预填充及解码 CP、多机配置](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/parallel.py#L252)、[模型分层](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/models/qwen3.py#L351) | [PP、注意力 CP、节点参数](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/fields/parallel.py#L47)、[流水线调度](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler_pp_mixin.py#L145) | TP8、PP 微批与阶段图、上下文分片、跨机启动和组管理。由权重容量或单请求 KV 容量决定优先级 |
| 缺少远程缓存数据通路 | [KV 连接器](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/kv_transfer/kv_connector/factory.py#L197)、[混合缓存协调](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/kv_cache_coordinator.py#L560) | [远程发送接收](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/disaggregation/common/conn.py#L2321)、[多状态存储池](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/hicache_storage.py#L106) | [KVTicket](../../ember/cache/transfer.py)是同机、保持 rank 对应的共享页文本接口。缺远程传输、异构布局重分片与 KV、递归状态一致提交。现有本机 PD 限贪心文本 |
| 模型与任务覆盖有限 | [混合 MoE、BERT、分类和 Whisper 注册](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/models/registry.py#L206) | [混合 MoE](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/models/qwen3_5.py)、[BERT](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/models/bert.py#L96)、[语音](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/models/whisper.py#L362)、[视频](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/models/qwen2_5_vl.py#L809) | 混合 MoE、双向编码、通用分类、音视频与编码器解码器执行。图像服务已有独立编码和缓存 |
| 专家与低精度组合受限 | [专家负载重排](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/eplb/eplb_state.py#L968)、[专家 LoRA](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/lora.py#L37)、[量化后端](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/layers/quantization/__init__.py) | [运行时重平衡](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/eplb/eplb_manager.py#L96)、[专家 LoRA](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/fields/lora.py#L115)、[量化后端](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/quantization/__init__.py) | [专家放置](../../ember/execution/expert_placement.py)在 SAVE 静态决定。缺运行时专家迁移、专家投影 LoRA，以及跨模型复用的量化布局选择。现有 [AWQ/GPTQ 转换](../../ember/weights/quantize.py)有模型和格式边界 |
| 服务契约与观测分散 | [多候选和缓存盐](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/openai/chat_completion/protocol.py#L277)、[Responses](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/openai/responses/serving.py#L309)、[等待原因](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/metrics/loggers.py#L561) | [多候选和缓存盐](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/entrypoints/openai/protocol.py#L403)、[Responses](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/entrypoints/http_server.py#L2071)、[队列观测](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/observability/metrics_collector.py#L383) | 多候选、Responses、调用方缓存隔离键，以及跨入口的请求、队列、缓存和副本代次关联。已有适配器前缀隔离与版本管理 |
| 可选的在线更新能力 | [权重传输和更新](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu_worker.py#L1740) | [磁盘与张量更新](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/entrypoints/http_server.py#L1312) | Ember 可切换已准备的模型代次和适配器。训练服务共用集群时再考虑同一执行实例的底座权重在线同步与图绑定一致性 |

## 建议的收尾顺序

1. **P72 模型与任务能力声明。** 优先补专家布局继承，用同一实现换注册名做回归。复用算子声明、权重切片、拓扑和归档身份。让 Dense、MoE、混合与池化任务共用能力查询和不支持原因，保留各自必要的执行器。先验别名与原名规划相同，再用一个真实模型检查 SAVE 和 LOAD。
2. **P73 统一服务计量和请求控制。** 覆盖生成、图文、向量与重排，先修复成功请求漏计，核对拒绝、超时、取消各计一次。区分排队原因、缓存命中和副本代次。缓存隔离键按部署需求接入所有复用层。多候选与 Responses 根据目标客户端选择。
3. **进入同条件横向评测。** 先固定 Qwen3-32B BF16 TP4、同卡同预算和工作负载，分别报告进程到 Ready、首请求、稳态输出、请求显存、抢占与输出。各框架按实际生效的累计配置记录。Foundry 离线 SAVE 单列，常驻和新进程分开。先根据结果决定下一项机制优化。
4. **按容量或客户需求选后续模块。** 单副本四卡放不下时比较 TP8 和 PP2×TP4 的可行性，只有单机不足时再投入多机。单请求 KV 或长预填充受限时评估 CP。新模型优先选择能验证两类已有能力组合的真实 checkpoint。

**边界**　本轮为源码审查、CPU 配置和模拟 HTTP 检查。别名只检验规划，未进行模型前向。外部链接证明有相应实现，各组合是否适用取决于具体后端和配置。未做跨框架 GPU 性能排名。以上为实施前记录，后续见 [P72–P73 验证](../experiments/2026-12-18-capability-service.md)。
