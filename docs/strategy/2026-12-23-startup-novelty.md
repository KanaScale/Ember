# Ember 的三类启动依赖与相关工作

2026-12-23 · [Ember 实现与消融](2026-12-23-startup-dependency-audit.md) · [从消费者反推依赖](2026-12-22-startup-dependencies.md)

**三类依赖都有公开先例。最值得验证的是，在一个新进程中，如何从同一套 SAVE 产物独立启动权重传输和执行环境恢复，并保证恢复后的图和图外算子能共用这套资源。** 这里的约束是没有预先存活的模型进程或 GPU 上下文，不恢复整进程快照，保留原始权重分片，服务前完成约定图集的绑定。

判断分两步。已有系统让同一个消费者摆脱了同一项前置条件，记为**已有先例**。已有系统解决了其中一部分，或依赖不同的常驻状态，记为**部分重合**。论文可以进一步主张的差异，应明确给出改变的接口、维持的正确性条件及观测证据。

## 一、对象依赖

| 具体问题 | 最接近的公开证据 | Ember 的增量与判断 |
|---|---|---|
| 传输权重必须先创建 Parameter 吗？ | [ServerlessLLM §4.1](https://www.usenix.org/system/files/osdi24-fu.pdf#page=6) 由模型管理器分配 GPU 存储、独立加载，推理进程按基址和张量偏移绑定。[HydraServe §5.2](https://www.usenix.org/system/files/nsdi26-lou.pdf#page=8) 在导入其他 AI 库前启动参数管理器 | **已有先例。** Ember 把原分片的读取范围、步幅、补零、别名与图所引用的最终地址连接起来。[准备文件](../../ember/weights/weight_index.py#L136)不需要模型，[根存储传输](../../ember/distributed/worker_runtime.py#L333)可先于视图绑定 |
| 启动执行引擎必须重建完整 Python 模型吗？ | [Clockwork](https://www.usenix.org/system/files/osdi20-gujarati.pdf#page=8) 离线分离权重、内核和内存偏移。[TensorRT-LLM](https://nvidia.github.io/TensorRT-LLM/0.20.0/advanced/gpt-runtime.html) 的 C++ Runtime 执行已构建引擎。[TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/refitting-engines.html) 支持剥离可回填的权重 | **已有先例。** [Execution Image](../../ember/execution/image.py#L37) 从真实算子提取层间引用。图外路径可直接使用与持久化图相同的权重视图，结合固定地址恢复是可比较的具体设计 |
| 权重映射必须等 PyTorch 初始化吗？ | [HydraServe §5](https://www.usenix.org/system/files/nsdi26-lou.pdf#page=8) 已将参数加载与库导入解耦 | **部分重合。** [Native LOAD](../../ember/weights/native_load.py#L38) 在 torch 前提交任务，Runtime 取得主上下文后映射目标地址，由框架接管。新进程仍在后端导入后[放行密集读取](../../runtime/weight_transfer/bootstrap.inc#L94) |
| 控制进程必须导入 Worker 使用的类吗？ | [vLLM](https://github.com/vllm-project/vllm/blob/main/vllm/utils/import_utils.py) 已用推迟导入来隔离模块副作用 | **通用工程。** Ember [把版本对象变为字符串](../../ember/distributed/worker_runtime.py#L515)确实去掉了一条反序列化依赖。优先作为案例，不单独主张研究创新 |

**反事实。** 只将模型构造与 CUDA 初始化并行，依然要创建模型。Ember 在 [TP4 同归档消融](../experiments/2026-12-15-execution-image.md)中将模型 Parameter 数降到 0，每 rank 仍绑定 515 个视图。这证明消除了对象构造，端到端收益正反序分别为慢 23 ms 和快 84 ms。

## 二、初始化依赖

| 具体问题 | 最接近的公开证据 | Ember 的增量与判断 |
|---|---|---|
| 图可用必须在线 Capture、执行预热前向吗？ | [Medusa](https://minhui-xie.github.io/papers/asplos25-medusa.pdf) 物化图和 KV 初始化，剩余预热与传输重叠。[Foundry §4.1](https://arxiv.org/html/2604.06664#S4.SS1) 明确以免预热为目标，恢复模块、地址和捕获期分配。[SGLang 集成](https://github.com/foundry-org/foundry/blob/main/docs/sglang/overview.md)明确说明合格 LOAD 跳过前向 | **已有先例。** Ember 自己的[常规分支](../../ember/graphs/graph_manager.py#L173)仍执行预热，不能据此外推 Foundry 的能力上限 |
| 如何替代捕获窗口以外的预热副作用？ | [Foundry §5.1](https://arxiv.org/html/2604.06664#S5.SS1) 能记录并重放选定区间的分配事件。[vLLM 集成](https://github.com/foundry-org/foundry/blob/main/docs/vllm/overview.md)取消会扰动地址的预热，保存显存分析结果，另行初始化特定通信模块 | **部分重合，值得重点写。** Ember 把后端初始化拆成必须本地建立、可以重放及必须重置的状态。由 [Framework](../../ember/execution/execution_backend.py#L31)规定步骤，[Runtime](../../runtime/native_restore/apply.py#L28)调用 Foundry 的事件机制并核对起止游标。创新候选是这套跨层分工与使用条件 |
| 通信资源必须靠真实集合通信试跑才能进入目标状态吗？ | [Foundry](https://arxiv.org/html/2604.06664#S5.SS2)记录设备模块初始化需求。[SwiftReboot §5.1.3](https://arxiv.org/html/2612.16000v3#S5.SS1.SSS3)校验通信组代次并复用仍存活的通信器 | **部分重合，具体做法有辨识度。** Ember 在[合格打包通信路径](../../ember/distributed/collective.py#L135)新建组与 peer 映射，复现三个临时输出的分配生命周期，核对路由、指针和游标，省去预热归约与汇集。真实通信依赖仍保留 |
| 图外算子和 Prefill 计划必须逐个重新发现吗？ | [TIDAL §5.1](https://arxiv.org/html/2503.06421v1#S5.SS1) 提前加载所需内核。[Foundry 的 SGLang 集成](https://github.com/foundry-org/foundry/blob/main/docs/sglang/overview.md)跳过逐批次注意力元数据准备。[FlashInfer](https://docs.flashinfer.ai/api/attention)支持一次规划多次调用 | **部分重合。** [图外算子二进制](../../ember/execution/image_startup.py#L52)和[每槽布局复核](../../ember/graphs/prefill_graphs.py#L104)是具体适配。计划调用 [66 → 22](../experiments/2026-12-15-graph-handover.md)，本进程仍需创建计划 |

**最重要的对照。** [同归档 TP4](../experiments/2026-12-14-startup-counterfactual.md)保留异步传输、AOT 和图恢复，首条正确 32 token 完成时间从精简预热 6.283 s 降至 InitPlan 5.696 s。简单连续区间预留为 5.642 s。证据支持替代真实前向的价值，尚不能证明逐事件重放优于简单预留。

## 三、资源依赖

| 具体问题 | 最接近的公开证据 | Ember 的增量与判断 |
|---|---|---|
| 权重地址和内容必须同时就绪吗？ | [TIDAL §5.2](https://arxiv.org/html/2503.06421v1#S5.SS2) 先分配地址、异步填入数据，按读者插入事件。[Cairn §4.2](https://arxiv.org/html/2611.16180v1#S4.SS2) 明确把形状、地址与数值分开，编译、分析、在线 Capture 与权重加载并行 | **已有直接先例。** Ember 将这一原则用于恢复已嵌入旧地址的持久化图，并对图外执行使用相同视图 |
| 持久化执行环境与权重能否分别恢复？ | [Dynamo §3.3、§5](https://arxiv.org/html/2609.25451v1#S3.SS3) 的 Snapshot + cold GMS 把权重移出快照，保留虚拟地址，权重重新装入与进程恢复并行，之后重新接合 | **已有直接先例。** Dynamo 以主机进程和 CUDA 快照恢复运行时。Ember 从执行镜像、资源计划与 Foundry 归档在新进程内重建。论文可比较所需的状态、准备成本和兼容条件 |
| 资源依赖和生命周期能否统一描述？ | [InstantInfer §3–4](https://arxiv.org/html/2607.18957v1#S3) 用组件状态转换表达依赖，张量区分 Alloc 和 Loaded。[SwiftReboot §3–5](https://arxiv.org/html/2612.16000v3#S5) 将资源身份与实际绑定分开，追踪图引用的分配、偏移、函数和通信器 | **已有直接先例。** Ember 的[资源 Schema](../../ember/resources/resource_schema.py#L53)服务于从归档建立新实例。[图绑定和 Worker 就绪](../../ember/resources/execution_resources.py#L110)分别核对。SwiftReboot 重点是常驻服务对存活对象的复用、修复与重建 |
| 图外准备可否在图恢复中安全执行？ | [PyTorch](https://docs.pytorch.org/docs/main/notes/cuda.html#sharing-memory-across-captures)约束共享池的执行顺序与并发。[Foundry 的 vLLM 集成](https://github.com/foundry-org/foundry/blob/main/docs/vllm/overview.md)已识别临时分配破坏游标的问题，SGLang 集成也限制图池借用 | **部分重合，值得重点写。** Ember 同时考虑数据读取和分配轨迹，用[合成输入及空闲工作区](../../ember/execution/prefill_prime.py#L4)准备图外入口，按[布局决定时机](../../ember/distributed/worker_runtime.py#L698)。[TP4](../experiments/2026-12-14-startup-prime.md)和[DP4](../experiments/2026-12-13-parallel-capabilities.md)分别有 20 MiB 和 2 MiB 的游标冲突反例 |
| 图地址固定就必须让所有物理页常驻吗？ | [vAttention](https://arxiv.org/html/2405.04437v1#S5) 按需提交 KV 物理页。[vLLM Sleep Mode](https://docs.vllm.ai/en/v0.35.0/features/sleep_mode/) 可卸载并原位恢复图池。[Dynamo §3.4](https://arxiv.org/html/2609.25451v1#S3.SS4) 保留图与 KV 地址预留 | **已有先例。** Ember 把 KV、权重和部分工作区的驻留条件分别处理。[TP2 预恢复](../experiments/2026-12-15-prepared-image.md)给出无权重恢复的直接证据 |
| 交接一张图必须等整批构建完成吗？ | [Foundry 的 vLLM 集成](https://github.com/foundry-org/foundry/blob/main/docs/vllm/overview.md)已经逐张调用交接接口。[IgniteServe 作者介绍](https://grid.hust.edu.cn/info/1053/3069.htm)明确按需物化 CUDA Graph | **部分重合。** [Ember Runtime 补丁](../../runtime/native_restore/apply.py#L111)把单图接口对整批构建的等待改为等待该图的完成通知，[框架](../../ember/graphs/graph_manager.py#L427)仍按 SAVE 顺序取图。逐张调用、逐图完成和按需物化是三个不同问题。此处只确认相对补丁基版的差异 |
| 首请求必须等待整模型传完吗？ | [TIDAL](https://arxiv.org/html/2503.06421v1#S5.SS2) 追踪内核所需数据，[Poppins §4.3](https://arxiv.org/html/2612.15109v1#S4.SS3)按层就绪推进 Prefill | **已有先例。** [Ember 渐进式加载](../experiments/2026-12-20-progressive-weight.md)按层组和跨卡完成条件推进，单列为暂停且默认关闭的扩展 |

## 四、论文主张怎么收敛

**建议的研究问题**　有一份持久化图和一组未加载的权重。新进程能否只根据归档和现场资源，确定哪些状态可以先绑定，哪些副作用可以替代，哪些操作必须延后，从而在没有完整模型构造和真实预热前向的情况下恢复可服务的引擎？

三个最重要的区分如下。

1. **相对启动编排。** [IgniteServe](https://grid.hust.edu.cn/info/1053/3069.htm)已经拆分状态屏障、复用编译结果并按需物化图。[InstantInfer](https://arxiv.org/html/2607.18957v1#S4)已经跨组件重构状态。Ember 应具体展示哪些状态可以由另一种方式产生，例如用初始化记录替代预热前向。
2. **相对图持久化。** [Foundry](https://arxiv.org/html/2604.06664#S4.SS1)已经处理地址与模块的隐式初始化。Ember 要解释如何让图外执行、权重传输和当前进程通信遵守相同的地址、内容和生命周期要求。一个有力反例是图外算子不读取权重，仍能因改变分配顺序而破坏恢复。
3. **相对快照和常驻复用。** [Dynamo](https://arxiv.org/html/2609.25451v1#S3.SS3)已能并行恢复，[SwiftReboot](https://arxiv.org/html/2612.16000v3#S5)已能检查对象依赖。Ember 的主要研究场景是从声明和归档恢复新进程。[TP4 新进程测量](../experiments/2026-12-18-package-layout.md)验证这些机制能组合运行，[MiniCPM3](../experiments/2026-12-17-portable-startup.md)提供跨模型复用证据。常驻预恢复只用来验证特定依赖能否解除。

**最能检验系统贡献的对照**是保留同一份图、异步传输、AOT 和主机并行，分别检验取消模型构造、替代真实预热、改变图外准备位置带来的影响。现有证据最强的是免前向，以及资源冲突的失败与修复。镜像独立收益仍有波动，独立异步内存池也能[实现相近的并行窗口](../experiments/2026-12-14-startup-prime.md)。[SGLang 移植实验](../experiments/2026-12-14-sglang-port.md)已验证部分调度优化可移植。跨引擎总时差无法直接归给协同设计。

**范围。** 本文根据公开论文、官方文档和仓库做机制对照，未复现实验或裁定首创权。SwiftReboot、Cairn 等以公开预印本为据。[IgniteServe（ATC 2026）](https://atc.sigops.org/2026/schedule.html)的论文全文本次未能核对，[作者仓库](https://github.com/CGCL-codes/IgniteServe)仅有说明，具体对象与资源机制仍待核实。Foundry 仓库 main 的集成文档与 Ember 实验中的历史 Runtime、框架版本分开引用。Ember 按合格归档和配置启用各条路径，尚未实现从 Schema 自动推导整个启动调度。
