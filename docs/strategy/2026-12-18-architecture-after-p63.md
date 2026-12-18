# P63 后的架构对照与建设计划

2026-12-18 已完成 [P64–P68 首轮建设与实验](../experiments/2026-12-18-layout.md)。下文保留实施前的对照与建议。

2026-12-18 · 建议稿 · [前轮规划](2026-12-18-architecture-after-p54.md) · [P55–P59](../experiments/2026-12-18-inheritance.md) · [P60–P63](../experiments/2026-12-18-composition.md) · [ADR-102](../team/decisions.md#adr-102-模型声明与通用机制继承)

**优先解决三件能用现有模型复现的问题。** 同一计算实现换注册名后能否继承优化，KV 头比 TP 少时能否部署，短请求会不会随上下文上限变大而承担更多工作。随后把混合任务接入既有副本池，拆开注意力和专家通信组。流水线、多机和上下文并行按实际容量瓶颈排序。

## h20 复核

Ember 为 `7d4aca8` 加 P63 工作区，审查前 257 个差异文件，归一化摘要前缀 `54c74fc40bd0`。以下均为 CPU 检查。

| 检查 | 结果 | 实现位置 |
| --- | --- | --- |
| Qwen3-32B TP4，另用 `audit_qwen` 注册原 Qwen3TPAdapter，指定 `startup_like='qwen3'`，只改内存中 model_type | 两者基础配置通过。逐项打开 decode_reduce_norm、prefill_qkv_fusion（含 operator_resources）、decode_fusion，原名全部通过，别名全部拒绝。前两项按名称判断，第三项在协调进程还看不到延迟加载的适配器 | [适配器注册与校验](../../ember/models/adapter.py) · [启动选择](../../ember/execution/startup.py) |
| Qwen3.5-0.8B，8 个 Q 头、2 个 KV 头，头宽 256，线性注意力 K/V 各 16 头，MLP 宽 3584 | TextCodec 的 TP2 LOAD 配置通过，TP4 只有 KV 头不整除。单独调用 ranges 对 512×1024 的 K 投影做 TP4 切分，每份得到 128 行，只有半个头。当前缓存整除结果为 0 头 | [入口](../../ember/execution/text_protocol.py) · [权重](../../ember/weights/hybrid_slices.py) · [Worker](../../ember/distributed/text_worker.py) · [MTP](../../ember/models/mtp.py) |
| 同模型 TP2 的局部几何，BF16、C4、每条有效 64 token，只改部署上限 128 → 8192 | 每 rank 单次 decode 输入包 4256 → 262304 字节。单个全注意力层读出的 K 和 V 合计 0.5 → 32 MiB，掩码有效位置始终为 256 个 | [任务包](../../ember/execution/text_execution.py) · [注意力](../../ember/models/qwen3_5.py) · [KV 读取](../../ember/cache/kv_cache.py) |
| ParallelTopology 构造与任务入口 | DP2、TP4/EP4 共组共需 8 卡。TP2/EP4 和单组 TP8 被拒绝。混合任务的 capabilities 固定 dp=1，CLI 也不接收非默认 dp_size | [拓扑](../../ember/distributed/topology.py) · [任务配置](../../ember/execution/text_protocol.py) |

第三项用 TaskExecution._allocate(4) 构造包，位置为 63，每行填 64 个有效槽。用 Qwen35Text.run_packet 生成 past 和 mask，在替代前向中调用实际 PagedKVStore.read，单层、每 rank 一个 KV 头、块长 16。两张结果张量的总字节数为 `2 × 4 × max_context × 1 × 256 × 2`。只压缩输入包仍会留下按上限取数的开销。

## 稳定版对照

核对正式发布和 PyPI 的 [vLLM v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)（[PyPI](https://pypi.org/project/vllm/0.35.0/)）和 [SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0)（[PyPI](https://pypi.org/project/sglang/1.0.0/)）。源码链接固定到这些标签。

| 领域 | vLLM | SGLang | Ember 到 P63 的差距 |
| --- | --- | --- | --- |
| 模型与任务声明 | [能力接口](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/models/interfaces.py)、[模型与任务注册](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/models/registry.py) | [注册与解析](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/models/registry.py)、[BERT 编码](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/models/bert.py) | 扩展模型可继承启动选择，融合和任务入口仍有名称分支。[向量与重排](../../ember/models/pooled_text.py)主要面向 Qwen3，缺通用双向编码、分类头和混合 MoE |
| GQA 分片 | [注意力头数](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/models/qwen3_next.py#L315-L327)、[权重归属](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/layers/linear.py#L1392) | [Qwen3.5 头数](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/models/qwen3_5.py#L1284-L1292)、[权重归属](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/linear.py#L1521) | 两者均处理 KV 头少于分片数时的整头复制。Ember 需要让权重、KV、投机和图归档共用同一映射 |
| 缓存与长上下文 | [混合缓存组](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/kv_cache_coordinator.py)、[上下文分组](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/parallel_state.py) | [多类缓存池](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/mem_cache/hicache_storage.py)、[注意力分组](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/distributed/parallel_state.py) | 已有分页、递归状态与实例内联合命中。混合图仍取定长历史，持久层限共享页文本，缺跨层状态一致提交、上下文切分 |
| 调度与采样 | [验证 token 和编码预算](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py) | [递归、视觉和投机批次状态](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/schedule_batch.py) | 混合 TP2 采样、MTP、图文分别已验。[Dense 验证](../../ember/scheduling/sampling.py)遇预填充或普通行会退出整批投机分支，缺按行分配验证预算和统一提交、回滚 |
| 副本和服务 | [异步输出](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/async_llm.py)、[等待与抢占](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/metrics/loggers.py) | [分词与异步批处理](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/tokenizer_manager.py)、[队列指标](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/observability/metrics_collector.py) | 已有流式、准入、灰度和故障回退。混合服务未接[副本池](../../ember/distributed/replica_pool.py)，缺跨任务排队原因、故障代次追踪和自动修复验证 |
| 拓扑与执行 | [多节点、PP、CP、EP](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/parallel.py)、[逐段执行](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/models/qwen3.py) | [并行配置](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/fields/parallel.py)、[PP 微批调度](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/managers/scheduler_pp_mixin.py) | 同机 DP、TP、EP 已有。[进程启动](../../ember/distributed/engine.py)依赖本机管道和会合文件，缺独立组、跨机控制和按层流水线。现有 Worker 重叠执行仍由各 rank 执行全部层 |
| 其他服务能力 | [专家 LoRA](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/lora.py)、[Responses](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/openai/responses/serving.py) | [LoRA 加载重叠](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/arg_groups/fields/lora.py)、[HTTP 服务](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/entrypoints/http_server.py) | 已有适配器换槽、量化、图文与聊天。专家 LoRA、混合模型量化组合、音视频、多候选和 Responses 按实际模型或客户端需求推进 |

## 建议先做 P64–P68

继续执行[模型声明、框架继承](../team/project.md#功能扩展与启动成本)。模型只声明计算特征、资源需求与能力约束。SAVE 推导执行计划并核实算子、写入归档。LOAD 核对身份和环境后绑定。未启用能力保持零额外模型导入、图桶与设备缓冲。

| 阶段 | 建设和首个配置 | 放行条件 |
| --- | --- | --- |
| **P64 优化继承** | 从注册声明读取 Q/K 归一化、残差精度、布局与算子约束。由公共选择器给出选择和拒绝原因，Worker 核实声明。先处理上述三项融合，保留延迟导入 | Qwen3-32B TP4 原名和等价注册分别 SAVE，LOAD 选项、输出、资源一致。缺少归一化、精度错误、归档版本冲突均能拒绝。startup_like 只表达启动特征 |
| **P65 统一注意力头映射** | SAVE 按 Q 分组推导本地 Q/K/V 区间和复制份数。Qwen3.5-0.8B TP4 每 rank 两个 Q 头，一个完整 KV 头，四卡逻辑 KV 编号为 0、0、1、1。线性注意力独立切分 | 切片、缓存、MTP、图身份一致。TP4 对照参考输出和同配置 SAVE/LOAD，另验 TP2 原路径。等容量下全注意力 KV 每卡与 TP2 相同，合计两倍，分别记账 |
| **P66 按有效长度取 KV** | 混合图复用页表和有效长度。先让全注意力按有效页读取，必要时 SAVE 生成有限长度桶，控制桶数与归档增长。预填充共用一份历史索引 | Qwen3.5-0.8B TP2 C4，上限固定 8192，原版与候选用相同长短请求。验证跨页、前缀复用、旋转位置和取消。核对实际取数、图数、Ready、首 token、稳态和显存 |
| **P67 混合任务接入副本池** | 复用路由、准入与代次管理，DP2×TP2 同机共享只读归档。活动请求、递归状态和视觉缓存归属具体副本 | 与同卡两组 TP2 固定分流比较。核对取消、故障隔离、流式无重复、修复探针和有效吞吐。记录失效至新请求可用时间 |
| **P68 独立通信组** | 按张量归属分别规划注意力组、专家组和副本边界。先用 Qwen3-30B-A3B INT8 在四卡做 TP2/EP4，同一专家组覆盖两个注意力组 | 核对路由行唯一归属、跨组派发和还原顺序、归档绑定、通信字节与等待。回归既有 TP2/EP2 共组，按有效行和实测成本选择通信路径 |

## 后续由负载决定

- **混合流量优先时**，可在 P66 后先做逐行投机验证。以同批普通解码、草稿验证、分块预填充为例，检查接受数、回滚后的 KV 和随机状态、普通请求长尾与总吞吐。
- **模型单组放不下时**，先做单机 PP2×TP2。按层成本划分阶段，明确首尾嵌入、共享权重、隐藏态与残差传递，以及分段图恢复和微批排空。再扩到多机，补远程会合、传输、归档一致性和节点故障处理。
- **有效历史本身超出单组容量时**，再做上下文并行。按长预填充耗时或解码 KV 容量选择第一项，先验全注意力的分块与归并，单独处理递归状态依赖。
- **保留已有实验结论**。P61 的 EP2 路由中 6111/6144 行两端都需要，等数据归属改变再评估压缩。P63 串行恢复至首 token 193.1 ms，重算 89.5 ms，等真实重复和预取提前量出现再做混合状态持久化。P34 优化、跨 rank 图模板继续暂停。

## 验收与范围

每阶段先验 CPU 语义、导入边界、禁用开销和归档兼容，再按[项目约定](../../AGENTS.md)对受影响配置各做一组累计优化 LOAD 对照。相同硬件、模型、并行配置、预算、预热和稳态窗口，记录生效开关、归档、输出、Ready、首 token、稳态 token/s、有效并发、抢占和请求显存。SAVE 单列。公共路径沿用 [TP4 C64](../experiments/2026-12-12-steady-transfer.md)。新增拓扑先验正确性和可用容量，跨拓扑数据分列。

本轮为版本源码对照与 CPU 配置、切片、张量形状复核。别名未运行模型前向，张量字节数不代表 HBM 流量、峰值显存或延迟。外部框架的独立能力不保证可任意组合。P64 起均为规划，本轮未做 GPU 性能比较。
