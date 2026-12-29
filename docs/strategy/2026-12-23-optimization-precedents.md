# Ember 优化机制与已有先例

**粗体标出 7 项核心机制。** 点击机制查看实现或实验，点击先例查看论文或项目资料。

| Ember 做的优化机制 | 已有先例 | 重合之处 | Ember 的扩展 |
| --- | --- | --- | --- |
| **[消除实现引入的真实依赖](2026-12-23-startup-dependency-audit.md)** | [InstantInfer §4.2](https://arxiv.org/html/2607.18957v1#S4.SS2)、[Foundry §4.1](https://arxiv.org/html/2604.06664#S4.SS1) | 改变下游获取状态的方式 | SAVE 固化权重布局，LOAD 无需构造模型即可确定传输目标 |
| **[启动阶段重叠与流水线](../experiments/2026-12-09-runtime-startup-pipeline.md)** | [IgniteServe](https://grid.hust.edu.cn/info/1053/3069.htm)、[InstantInfer §4](https://arxiv.org/html/2607.18957#S4) | 按状态依赖拆分启动阶段 | [权重传输、镜像绑定和图恢复](2026-12-23-startup-composition.md)可重叠执行 |
| [Worker 启动](../experiments/2026-12-10-tokenizer-worker-overlap.md)与 [CUDA 初始化](../experiments/2026-12-10-runtime-early-cuda-context.md) | [InstantInfer](https://arxiv.org/html/2607.18957#S4)、[HydraServe §5.2](https://www.usenix.org/system/files/nsdi26-lou.pdf#page=8) | 并行启动独立任务 | 分词器与 Worker 并行启动，导入框架时并行创建 CUDA 上下文 |
| **[按需导入](../../ember/execution/startup.py)与[依赖解耦](../../ember/__init__.py)** | [vLLM 延迟导入](https://github.com/vllm-project/vllm/blob/main/vllm/utils/import_utils.py) | 延迟加载模块，仍可能触发[间接导入](../experiments/2026-12-23-vllm-imports.md) | Worker 用[字符串回传版本](../../ember/distributed/worker_runtime.py#L515)，控制端收包无需导入 torch |
| [原生权重加载](../experiments/2026-12-15-native-bootstrap.md) | [HydraServe §5.2](https://www.usenix.org/system/files/nsdi26-lou.pdf#page=8) | 提前启动独立的权重管理任务 | 导入 torch 前提交映射任务，冷启动时单独控制批量读取时机 |
| **[执行镜像（Execution Image）](../experiments/2026-12-15-execution-image.md)** | [Clockwork §4](https://www.usenix.org/system/files/osdi20-gujarati.pdf#page=8) | 离线保存执行描述与内存布局 | 图外算子直接绑定持久化图使用的权重视图 |
| [权重存储与张量视图分离](../experiments/2026-12-15-native-load.md) | [ServerlessLLM §4.1](https://www.usenix.org/system/files/osdi24-fu.pdf#page=6)、[InstantInfer](https://arxiv.org/html/2607.18957#S4) | 按基址和偏移填充权重 | 根存储就绪即传输，框架可同时绑定张量视图 |
| [权重传输计划](../experiments/2026-12-15-weight-transfer-plan.md) | [ServerlessLLM](https://www.usenix.org/system/files/osdi24-fu.pdf#page=6)、[InstantInfer §4.2](https://arxiv.org/html/2607.18957#S4.SS2)、[Poppins §4.1](https://arxiv.org/html/2612.15109#S4.SS1) | 预计算块与张量的对应关系，记录源和目标偏移 | 保留原始权重文件，SAVE 按每个 rank 最终显存布局确定可跨文件的 H2D 边界。[逐项对照与归档统计](2026-12-26-weight-transfer-prior-art.md) |
| [DP 副本协同加载](../experiments/2026-12-13-dp-nvlink.md) | [InstantInfer](https://arxiv.org/html/2607.18957#S4) | 多卡分担 H2D，再互相补齐 | 仅在目标视图等价的副本间通过 NVLink 互补 |
| [权重地址与内容分时就绪](../experiments/2026-12-15-native-bootstrap.md) | [Cairn §4.2](https://arxiv.org/html/2611.16180v1#S4.SS2)、[InstantInfer](https://arxiv.org/html/2607.18957#S4) | 区分地址可用和数值可读 | 先按固定地址绑定图，首次读取前再等权重到齐 |
| **[执行环境恢复与权重加载分离](../experiments/2026-12-15-image-startup.md)** | [Dynamo §3.3](https://arxiv.org/html/2609.25451v1#S3.SS3) | 并行恢复运行时和权重 | 新进程直接绑定执行镜像和图归档，无需整进程快照 |
| **[CUDA Graph 持久化与恢复](../../ember/graphs/graph_manager.py)** | [Foundry §4.1](https://arxiv.org/html/2604.06664#S4.SS1) | 恢复内核、图依赖和固定地址，跳过捕获 | 复用 Foundry Runtime，将重放范围延伸到模型预热 |
| [InitPlan 分配重放](../experiments/2026-12-14-startup-counterfactual.md) | [Foundry §5.1](https://arxiv.org/html/2604.06664#S5.SS1)、[Foundry × vLLM](https://github.com/foundry-org/foundry/blob/main/docs/vllm/overview.md) | 按记录重放分配，保持地址一致 | 重放模型预热期间的分配，核对起止位置 |
| [TP 通信免预热](../experiments/2026-12-15-image-startup.md) | [Foundry × vLLM](https://github.com/foundry-org/foundry/blob/main/docs/vllm/overview.md)、[Foundry × SGLang](https://github.com/foundry-org/foundry/blob/main/docs/sglang/overview.md) | 处理通信初始化对地址的影响 | 重建对端映射，复现临时分配，跳过预热归约与汇集 |
| [Prefill 免预热](../experiments/2026-12-09-prefill-init-pipeline.md) | [FlashInfer plan/run](https://docs.flashinfer.ai/api/attention)、[Foundry × SGLang](https://github.com/foundry-org/foundry/blob/main/docs/sglang/overview.md) | 分离规划与执行，恢复库状态 | 只做一次 plan 绑定后端，确认下一批能否共享工作区 |
| [图恢复期间预热图外算子](../experiments/2026-12-14-startup-prime.md) | [Foundry × SGLang](https://github.com/foundry-org/foundry/blob/main/docs/sglang/overview.md) | 隔离临时分配，避免地址偏移 | 借用当前空闲的工作区，避免额外分配 |
| [逐图交接](../../runtime/native_restore/apply.py#L56) | [Foundry × SGLang](https://github.com/foundry-org/foundry/blob/main/docs/sglang/overview.md)、[IgniteServe](https://grid.hust.edu.cn/info/1053/3069.htm) | 后台构图，按需取图 | 按 SAVE 顺序交接，每次只等目标图完成 |
| **[统一资源 Schema](../experiments/2026-12-05-resource-schema.md)** | [SwiftReboot §4](https://arxiv.org/html/2612.16000v3#S4)、[Clockwork](https://www.usenix.org/system/files/osdi20-gujarati.pdf#page=8)、[Foundry](https://arxiv.org/html/2604.06664#S4.SS1) | 分离资源身份与绑定，离线规划内存布局 | 核对传输目标、图内指针和[图外视图](../experiments/2026-12-15-execution-image.md)是否指向同一存储 |
| [无权重预恢复](../experiments/2026-12-15-prepared-image.md)与[常驻重载](../experiments/2026-12-15-resident-runtime.md)（可选） | [vLLM Sleep Mode](https://docs.vllm.ai/en/v0.35.0/features/sleep_mode/)、[Dynamo GMS](https://arxiv.org/html/2609.25451v1#S3.SS3) | 让引擎与权重物理页独立驻留 | 读取权重前先恢复图，重载时保留图对象和地址 |
| [渐进式 Prefill](../experiments/2026-12-20-progressive-weight.md)（默认关闭，已暂停） | [Tidal](https://arxiv.org/html/2503.06421v1#S5.SS2)、[Poppins §4.3](https://arxiv.org/html/2612.15109v1#S4.SS3) | 前层计算与后层加载重叠 | 按最后一次写入标记层就绪，复位时保护已写入的 KV |
| [按需恢复初始化状态](../experiments/2026-12-23-init-effects.md)（CPU 原型） | [MLIR 副作用建模](https://mlir.llvm.org/docs/Rationale/SideEffectsAndSpeculation/)、[LLVM 冗余存储消除](https://llvm.org/doxygen/DeadStoreElimination_8cpp_source.html) | 依据后续读写识别冗余操作 | 筛选可省的清零操作，同时保留后端绑定、通信协议和屏障 |
| [跨图工作区复用](../experiments/2026-12-14-memory-ten.md) | [PyTorch 图内存池](https://docs.pytorch.org/docs/main/notes/cuda.html#sharing-memory-across-captures) | 执行不重叠时共享内存 | 多张图与串行 Prefill 共享浮点区，[各槽独立保存计划](../experiments/2026-12-07-worker-preparation.md) |
| [弹性 KV 映射](../experiments/2026-12-06-elastic-kv.md)与[物理页前瞻](../experiments/2026-12-08-kv-lookahead.md) | [vAttention](https://arxiv.org/html/2405.04437v1) | 固定虚拟地址，按需映射物理页 | 提前映射物理页组，调度时再分配逻辑页 |
| [在途前缀去重](../experiments/2026-12-06-prefix-dedup.md) | [PagedAttention](https://arxiv.org/html/2309.06180)、[RadixAttention](https://arxiv.org/html/2312.07104) | 共享 KV 页，改写时复制 | 同一轮请求的相同前缀只由一个请求计算 |
| [分块 Prefill 与 Decode 混批](../experiments/2026-12-13-streaming-prefill.md) | [Sarathi-Serve](https://arxiv.org/html/2403.02310) | 将长提示分块，穿插生成请求 | 可按排队情况和空闲槽位限制每步 Prefill 总量 |
| [前缀回收与注意力后端选择](../experiments/2026-12-12-tp-turnover.md) | [vLLM 前缀驱逐](https://docs.vllm.ai/en/v0.8.5/design/v1/prefix_caching.html)、[Sarathi-Serve](https://arxiv.org/html/2403.02310)、[POD-Attention](https://arxiv.org/html/2410.18038) | 按需腾页，针对混批优化注意力 | 按目标分块回收前缀，按单行查询占比选择 FA2 或 FA3 |
| [异步调度与 token 接力](../experiments/2026-12-07-decode-relay.md) | [vLLM 异步调度](https://docs.vllm.ai/en/v0.16.0/api/vllm/v1/core/sched/async_scheduler/) | 输出回到主机前准备下一步 | 在 GPU 上直接传递 token，按槽位代次判断引用是否有效 |
| [Prefill 与 Decode 交接保页](../experiments/2026-12-17-handoff.md) | [vLLM KVConnector](https://docs.vllm.ai/en/v0.32.0/api/vllm/distributed/kv_transfer/kv_connector/v1/base/) | 传输确认前保留 KV 页 | 从首 token 到导出完成持续持页，取消或失败时释放 |
| [LoRA 换槽与前缀隔离](../experiments/2026-12-17-lora-scale.md) | [vLLM LoRA 图配置](https://docs.vllm.ai/en/v0.35.0/api/vllm/config/compilation/)、[前缀缓存键](https://docs.vllm.ai/en/stable/design/prefix_caching/) | 按适配器身份区分前缀 | 复用固定图槽位，更换权重时保留其他适配器的前缀 |
| [跨 TP/EP 布局保持数值一致](../experiments/2026-12-18-precision-mixed.md) | [TBIK](https://arxiv.org/html/2511.17826) | 固定浮点归并顺序 | 按逻辑 TP 分区恢复 INT8 专家的求和顺序和 BF16 舍入位置 |
| [混批投机验证](../experiments/2026-12-18-mixed-tail.md)（[默认关闭](../experiments/2026-12-18-mixed-traffic.md)） | [Prompt Lookup Decoding](https://github.com/apoorvumang/prompt-lookup-decoding)、[vLLM 自适应验证](https://docs.vllm.ai/en/latest/features/speculative_decoding/adaptive_verification/) | 按历史匹配候选，按负载调整验证量 | 借用固定图的空余行，给普通贪心请求验证候选 token |

**讨论重点**　跳过预热后，哪些状态可以重放、哪些必须现场建立、哪些可以省略？参见[后端漏绑案例](../experiments/2026-12-09-prefill-init-pipeline.md)和[优化组合冲突](2026-12-23-optimization-conflicts.md)。

多篇先例可分别覆盖不同步骤。“Ember 的扩展”说明具体实现与适用场景，不代表首创。IgniteServe 依据作者团队公开介绍。初始化分析原型使用手工声明的约束，仅完成 CPU 验证。
