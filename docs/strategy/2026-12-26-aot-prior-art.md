# Contribution 1 · Maximizing Ahead-of-Time Preparation

**最值得展开的是 CUDA Graph 之外还要准备什么。** 即使已经恢复图，图外 Prefill 仍需要可调用的算子，通信仍需要本进程的对端映射，权重加载器仍要找到图引用的目标位置。Ember 在 SAVE 确定这些消费者共用的布局和实现，把可复用的结果写入同一部署的归档。LOAD 按后端要求恢复各项状态，并检查图内外能否使用同一批资源。

## 三个容易与先例混淆的机制

### 1. 图外算子如何在新进程中直接调用

**先例。** 执行模型后打包编译缓存、保存选定执行计划及其内核、按环境校验后恢复，都有公开实现。[PyTorch Mega-Cache](https://docs.pytorch.org/tutorials/recipes/torch_compile_caching_tutorial.html) · [cuDNN 执行计划序列化](https://docs.nvidia.com/cudnn/latest/utilities/python_graph_and_execution_backends/#serializing-a-python-engine-plan)。在 LLM 服务中，Cairn 复用编译器键和 Triton 内核，SwiftReboot 将模块二进制与存活的实例分开缓存，vLLM 按 rank 持久化 FlashInfer 调优结果。[Cairn §4.2](https://arxiv.org/html/2611.16180v1#S4.SS2) · [SwiftReboot §5.2](https://arxiv.org/html/2612.16000v3#S5.SS2) · [vLLM Preload](https://docs.vllm.ai/en/stable/features/preload/)

**Ember 的扩展。** Foundry 解决图节点如何重新找到内核函数。图外调用还需要框架知道哪个算子使用哪个入口、哪些参数在本次调用才确定。[Foundry §5.2](https://arxiv.org/html/2604.06664#S5.SS2) 描述了图内核目录。Ember 分三种情况处理图外调用。

| 已有能力 | Ember 在 SAVE 记录什么 | LOAD 如何使用 |
|---|---|---|
| [FlashInfer 预编译库](https://docs.flashinfer.ai/installation.html) | [从实际映射中筛选](../../ember/execution/flashinfer_aot.py#L34)图外激活、注意力或路由库 | 核验目标、版本及摘要，绑定实际库。EP 路由将已验证模块放入原后端缓存，跳过 JIT 规格生成和头文件扫描 |
| [CuTe 导出对象](https://docs.nvidia.com/cutlass/4.8.1/media/docs/pythonDSL/cute_dsl_general/dsl_ahead_of_time_compilation.html) | [归一化入口](../../ember/models/exact_cute_norm.py#L88)与[专家 GEMM 特化键及对象](../../ember/execution/moe_aot.py#L58) | 绑定对应调用位置或回填算子缓存，保留动态行数、指针和流 |
| [TIDAL 按执行轨迹预载内核](https://arxiv.org/html/2503.06421v1#S5.SS1) | [提前特化](../../ember/execution/image_startup.py#L52)本 rank 的 QKV、仅 KV、选词内核，保存 cubin、符号、启动参数与布局签名 | 从本进程加载 GPU 函数，按实际行数调用。TIDAL 在预热进程中用小输入触发内核加载 |

**最有说服力的对照保留了预热。** Qwen3-30B-A3B EP4 同归档只切换图外路由、注意力与归一化恢复，两组都保留四个专家对象和 48 层前向。最慢 rank 从权重就绪到 Prefill 就绪 1.006 → 0.373 秒，HTTP Ready 6.122 → 5.323 秒，C16 稳态 2332.0 → 2332.9 token/s，48 条输出一致。[EP4 实测](../experiments/2026-12-13-tp-comm-ready.md) · [实现说明](../experiments/2026-12-13-ep-prefill-init.md)。另一个例子是 MiniCPM3-4B TP4，P24 与 P25 都执行一次预填充预热，加上三个图外 cubin 后首条 32 token 用时 7.752 → 7.153 秒。[MLA 实测](../experiments/2026-12-17-mla.md)

### 2. 资源绑定表如何连接图内外两条执行路径

**先例。** Clockwork 离线计算内核所需的工作区和偏移。SwiftReboot 还追踪地址对应的分配对象与偏移，重放资源绑定，校验和修复常驻图。[Clockwork §4](https://www.usenix.org/system/files/osdi20-gujarati.pdf#page=8) · [SwiftReboot §5.1.2](https://arxiv.org/html/2612.16000v1#S5.SS1.SSS2)

**Ember 的扩展。** 在全新 CUDA 上下文中，[执行镜像](../../ember/execution/image.py#L37)给出图外算子的操作数，[资源绑定表](../../ember/resources/execution_resources.py#L84)给出根存储、别名与偏移，[图管理器](../../ember/graphs/graph_manager.py#L388)核对实际地址。绑定图时先满足地址要求，发布 Ready 时再满足内容等要求。SwiftReboot 保留服务端上下文并支持修复部分绑定，Ember 此路径要求重建与原归档相容的地址布局。

**局部证据。** Qwen3-32B TP4 的独立 CPU 计划处理由 6.38 降至 0.79 ms。同版仅切换归档直绑，完整资源绑定为 37.24 / 37.32 ms。此前 136.07 → 37.24 ms 的主要变化来自简化在线实现。[资源绑定消融](../experiments/2026-12-14-resource-bind.md)

**可对照的功能扩展是多 LoRA。** vLLM 已支持按活跃适配器数量捕获图。Foundry 当前的 SGLang 集成把 LoRA 列为不支持的配置。[vLLM 图派发](https://github.com/vllm-project/vllm/blob/main/vllm/v1/cudagraph_dispatcher.py) · [Foundry 集成范围](https://github.com/foundry-org/foundry/blob/main/docs/sglang/overview.md)。Ember 在 SAVE 固定投影、槽位和容量，LOAD 可更换因子绑定顺序，请求按槽位选适配器。Qwen3-32B TP4 两套适配器反序绑定后，每 rank 重放 364 个含适配器的解码步，LOAD 零捕获。这个对照说明固定图布局可以容纳哪些动态内容。[绑定与捕获](../../ember/weights/graph_lora.py#L125) · [同归档验证](../experiments/2026-12-17-lora-graph.md)

### 3. Prefill 图槽能复用哪一部分规划

**先例。** FlashInfer 允许多层复用一次规划的辅助数据，0.7.4 已将工作区偏移等信息编码成向量。Foundry 的 SGLang 集成明确支持在 LOAD 跳过逐批次大小的注意力元数据准备。[FlashInfer API](https://docs.flashinfer.ai/api/attention.html#flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper) · [PrefillPlanInfo](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.4/include/flashinfer/attention/scheduler.cuh#L646-L719) · [Foundry × SGLang](https://github.com/foundry-org/foundry/blob/main/docs/sglang/overview.md)

**Ember 的做法。** SAVE 对每个槽依次用短、最长、短上下文规划，检查延长上下文时捕获参数是否改变，并保存布局。LOAD 为每个槽建立一次真实设备计划，核对 FA2/FA3 与布局。请求期照常更新页表和动态计划。这里跨进程复用的是布局检查结果。[图槽实现](../../ember/graphs/prefill_graphs.py#L104)

**局部证据。** Qwen3-32B TP4 的 11 种形状各两槽，每 rank 从 66 次规划降至 22 次。首条完成正序晚 57.6 ms，反序早 43.7 ms。适合作为划分静态和动态状态的案例。[同归档消融](../experiments/2026-12-15-graph-handover.md)

## 其余机制的论文定位

| 机制 | 最接近的先例 | Ember 的具体增量 |
|---|---|---|
| 执行镜像 | 离线生成引擎、运行时独立执行，部分权重可剥离再回填。[TensorRT-LLM](https://nvidia.github.io/TensorRT-LLM/0.20.0/advanced/gpt-runtime.html) · [TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/refitting-engines.html) | 从 SAVE 实际算子提取权重和输出引用，关联原分片索引、传输计划和图归档。TP4 每 rank 跳过 Parameter 构造，图外路径绑定同一组 515 个视图。[实验](../experiments/2026-12-15-execution-image.md) |
| 图恢复与免预热 | 已有离线图物化、免捕获、免预热和选定区间分配事件重放。[Medusa](https://minhui-xie.github.io/papers/asplos25-medusa.pdf) · [Foundry §4–5](https://arxiv.org/html/2604.06664#S5.SS1) | [后端](../../ember/execution/execution_backend.py#L31)区分现场建立、重放和复位的状态。[Runtime](../../runtime/native_restore/apply.py#L28)核对预热区间起止位置。打包 TP 通信[重建对端映射](../../ember/distributed/collective.py#L135)，复现三个临时输出的分配与释放，省去试跑归约和汇集 |
| 权重索引与传输计划 | 分片读写描述、块与张量映射、目标显存偏移都有先例。[PyTorch DCP](https://docs.pytorch.org/docs/main/distributed/checkpoint.html) · [InstantInfer §4.2](https://arxiv.org/html/2607.18957#S4.SS2) · [Poppins §4.1](https://arxiv.org/html/2612.15109#S4.SS1) | 保留原始分片，按每个 rank 最终地址顺序[确定 H2D 边界](../../ember/weights/weight_transfer.py#L53)。TP4 每卡 245 次提交中有 16 次合并两个文件的片段。[详细对照](2026-12-26-weight-transfer-prior-art.md) |
| 并行执行计划 | 已有多 rank 引擎和按配置复用的编译缓存。[TensorRT-LLM](https://nvidia.github.io/TensorRT-LLM/0.20.0/advanced/gpt-runtime.html) · [vLLM](https://docs.vllm.ai/en/latest/design/torch_compile/) | [GroupPlan](../../ember/execution/planning.py#L119)将并行布局、通信、专家选项、Attention 策略和各 rank 产物摘要关联起来，供 LOAD 复核和绑定。适合作为上述机制共用的部署接口 |

## 建议主张与证据边界

**用一个需要跨层配合的例子解释整体贡献。** 权重文件还没打开时，执行环境可以恢复到什么程度？在 TP2 常驻 Worker 的[预恢复实验](../experiments/2026-12-15-prepared-image.md)中，17 个分片均未打开，每卡已恢复 32 张图。反过来，提前准备图外算子时，一次额外分配使游标多推进 20 MiB，图交接校验随即失败。[冲突与修复](../experiments/2026-12-14-startup-prime.md)。前者说明可以分开准备地址与内容，后者说明独立准备仍须遵守同一套分配约束。

本文按公开能力比较，不判定首创或通用性能排名。外部文档与主分支反映查阅时的能力，实验使用各报告注明的历史版本。TP2 预恢复只验证依赖关系。TP4 [初始化消融](../experiments/2026-12-14-startup-counterfactual.md)中，精简预热、InitPlan、连续区间预留的首条时间分别为 6.283、5.696、5.642 秒，支持替代真实前向，逐事件重放的独立优势尚未证实。资源表直绑限专用存储槽，图槽复用限相容布局。各组计时独立，不能相加或全部归因于单项。本文复核已有数据，未新增 GPU 测量。
