# Ember 的 SAVE 归档里有什么

**Ember 把一份部署所需的执行结构、资源布局、数据搬运方式、初始化步骤和 GPU 程序保存下来。** 新进程按同一套地址和形状恢复图内、图外两条执行路径。权重数值来自外部 checkpoint，CUDA 上下文、设备映射和通信连接由当前进程创建。

核对对象为 [12 月 24 日启动时间线](../experiments/2026-12-24-startup-timeline.md) 使用的 Qwen3-32B BF16、H20 TP4、`archive-p17a`。4 个 rank 共 **329 个文件，443,429,326 字节，422.89 MiB**。[逐文件清单](../figures/2026-12-26-archive-inventory.csv) 包含相对路径、字节数、读取组件、用途及图模板归属。

## 一、先看一个真实权重怎样贯穿归档

取 rank 0 第 0 层的融合 QKV 投影。传输器、图外前向和 CUDA Graph 最后要使用同一块权重。

| 查哪里 | 归档中的实际内容 | LOAD 如何使用 |
| --- | --- | --- |
| `execution-image.json → blocks[0]` | 第 2 个权重是 `model.layers.0.self_attn.qkv_proj.weight`，第 1 个输出是 `activation.0.qkv` | 确定这一层读哪个权重、把投影结果写到哪里 |
| `weight-index.json` | 第 1 个 safetensors 分片中的三段，从目标相对偏移 0、20 MiB、22.5 MiB 写入 | 表达 Q、K、V 三段如何拼成当前 rank 的一个矩阵 |
| `ember.json → execution_resources.contracts.weight_layout` | BF16，形状 `[2560, 5120]`，共 25 MiB。根地址 `0x500000000000`，偏移 409,928,192 字节 | 目标地址为 `0x5000186f0200`，与 `resources` 里记录的固定地址相同 |
| `weight-transfer.bin` | 从 1 开始计数，第 11–13 条记录按目标顺序搬 20、2.5、2.5 MiB，第 14 条才结束这个 64 MiB 传输块 | 这三段和相邻权重共用第 7 次 H2D，不必逐个张量提交 |
| `execution_resources.contracts.activation_arena` 及 `execution_resources.views` | QKV 输出最大形状 `[2048, 2560]`。主执行流的输出地址 `0x400009600000`，独立 Prefill 流为 `0x40005a600000` | 两条流共享权重，各用自己的中间结果缓冲区 |
| `graph_0_decode_1.json` 和 `graph_10_prefill_128_1_0.json` | 节点 ID 9 和 11 的启动参数区都包含上面的权重地址字节 | 图内核从相同地址读权重。图外执行通过 [Stack](../../ember/execution/image_ops.py#L60) 把同一个权重视图绑定到算子 |

这解释了为什么权重传输、模型绑定和图恢复可以分开推进。**传输需要可写目标，图恢复需要稳定地址，推理读取权重时才需要数值已经就绪。**

## 二、完整文件清单与容量

根目录只有 `complete.json` 和四个 `rank_N/`。每个 rank 目录含 82 个文件，包含子目录。下表按四卡合计，MiB 按 1,048,576 字节换算。

| 归档路径，省略 `rank_N/` | 文件数 | MiB | 持久化内容与消费方 |
| --- | ---: | ---: | --- |
| 根 `complete.json` | 1 | 0.171 | 全组身份、部署计划、各 rank 的摘要和 SAVE 回执，协调器读取 |
| `execution-image.json` | 4 | 0.126 | 分片后的模型结构、操作数、通信恢复计划、图外内核入口，Worker 直绑 |
| `weight-index.json` | 4 | 0.454 | checkpoint 到本地张量的逻辑切片，索引加载器使用 |
| `weight-transfer.bin` | 4 | 0.477 | 可直接执行的文件读取和 H2D 分块计划，Native LOAD 使用 |
| `ember.json` | 4 | 14.803 | 运行库身份、设备地址、资源计划、算子约定和 InitPlan |
| `graph_manifest.json` | 4 | 1.083 | 同一 rank 内的拓扑分组、模板及成员 |
| `graph_*.json` | 128 | 244.612 | 可读表示，包含节点、参数、分配事件、输出描述等。成员可复用模板的依赖边 |
| `graph_*.cugraph` | 128 | 89.665 | 对应图的 v3 二进制表示，Foundry 优先读取 |
| `fatbin_image_packed.img`、`fatbin_entrypoint_packed.txt` | 8 | 54.587 | 图内 GPU 代码和函数入口目录，供新进程重载模块、解析函数 |
| `flashinfer-aot/libraries.json` 和 `flashinfer-aot/*/*.so` | 16 | 16.206 | 每卡两种 Prefill 注意力变体和一个 SiLU 乘法库，以及版本、目标与摘要 |
| `prefill-norm.json`、`prefill-rms.o`、`prefill-add.o` | 12 | 0.296 | 图外归一化与残差融合对象，附 CuTe、TVM FFI、类型和源码约束 |
| `qkv.cubin`、`kv.cubin`、`candidate.cubin`、`select.cubin` | 16 | 0.408 | 图外 QKV、仅写 KV、局部词表候选与跨 rank 选择 |
| **总计** | **329** | **422.887** | **128 张逻辑图，每张两种磁盘表示** |

**图及其内核占 92.21%**，包括拓扑清单、两种图表示和 fatbin 包。仅图 JSON 就占 57.84%。另有 16.91 MiB 是图外算子产物，16.03 MiB 是根清单、执行镜像、权重描述和 `ember.json`。容量占比与启动耗时是两个指标。

两处容易高估 LOAD 读取量的地方如下。

- [图管理器](../../ember/graphs/graph_manager.py#L419)传入 JSON 文件名。核对 h20 Runtime v4 的 `CUDAGraphParallel.cpp:2340–2377`，它先尝试同名 `.cugraph`，对无有效二进制的图才尝试解析 JSON。启动时还会用 JSON 文件名枚举图。两个文件属于同一张图。
- [NativeLoad](../../ember/weights/native_load.py#L32) 走 [prepare_host](../../ember/weights/weight_index.py#L136)，直接从传输计划取记录及文件表。镜像核对索引的摘要引用，[按参数绑定的路径](../../ember/weights/weight_index.py#L178)才会解析 `weight-index.json` 的逐项内容。

## 三、Framework 如何恢复模型与资源

### 全组计划与执行镜像

1. **全组发布。** [commit_archive](../../ember/distributed/config.py#L503) 收齐 rank 回执并检查各自的 `ember.json`，再原子发布 `complete.json`。该样本格式是 `ember-tp-v2`。`identity` 保存模型配置和执行配置，`ranks` 留下图数、地址、资源与阶段计时等 SAVE 证据。计时记录不参与重演。
2. **静态策略。** [GroupPlan](../../ember/execution/planning.py#L119) 将并行布局、通信算法与容量、专家选项、注意力模式、启动能力，以及每个 rank 的镜像和权重计划摘要写入 `execution_plan`。该样本为 v3，使用 TP4、multimem、`shared-compact-tc`。LOAD 校验配置和计划摘要，继承已保存的选择。
3. **模型结构。** [SAVE](../../ember/execution/image.py#L37) 从真实对象读出词嵌入、词表起点、首个输入缓冲区、64 个残差块、末层归一化和输出头。每块记录 8 个权重和 4 个输出引用。执行次序由 `ember-dense-tp-v1` 的块语义与块列表共同确定。LOAD 仍运行 Ember 的算子实现，跳过完整 Module 树和 Parameter 的重建。
4. **镜像的引用关系。** [ExecutionImage](../../ember/execution/image.py#L87) 通过 `manifest` 引用本 rank 的 `ember.json` 摘要，`index`、`transfer` 对应权重索引与传输计划。静态布局分散在这些文件中。镜像的 `startup.decode/prefill` 记录两条流的通信布局、路由、目标地址及分配前后位置，`kernels/signature` 记录图外内核符号、warps、共享内存和适用条件。
5. **通信初始化。** [打包通信路径](../../ember/distributed/collective.py#L135) 重新建立本进程的 peer 映射与信号区，模拟三个临时输出的分配和释放，检查路由、地址、分配位置。此处每条流都推进 2 MiB。这段记录属于执行镜像，和模型预热 InitPlan 各自对应不同的初始化步骤。

### 权重布局、索引和传输计划

| 产物 | 每 rank 保存的内容 | 节省的在线工作 |
| --- | --- | --- |
| [WeightLayout](../../ember/weights/weight_layout.py#L68) | 1 个 16,382,076,928 字节的权重根存储、256 字节对齐、515 个视图的形状、类型、偏移和 VMM 地址 | 直接得知所需大小和目标位置，避免等模型对象建立后再逐个发现 |
| [WeightIndex](../../ember/weights/weight_index.py#L14) | 17 个外部源文件的身份描述、参数模式、707 条切片描述。记录源偏移、行数、行宽、跨距、目标偏移、补零及可选配对 | 避免从 safetensors 重新推导分片、拼接及目标切片 |
| [Transfer Plan](../../ember/weights/weight_transfer.py#L53) | JSON 头后跟二进制记录，每条用 9 个小端 uint64 描述目标偏移、长度、行宽、跨距、源文件编号与偏移、配对文件编号与偏移、提交字节数。按目标地址排序，把 707 段拆成 951 个读取片段，按 64 MiB 槽组织成 245 次 H2D，其中 16 次跨源文件 | LOAD 打开源文件、绑定根地址后可直接执行。读取片段数与 DMA 提交次数不同 |

所用源身份包括 `config.json` 摘要，以及各 safetensors 文件名、大小和修改时间。完整权重数值由 17 个源分片提供。这里的权重打包指 GPU 目标存储布局，另有可选的磁盘权重打包模式，见末节。

### `ember.json` 的 9 个顶层字段

[写入入口](../../ember/graphs/graph_manager.py#L372) · [运行库校验](../../ember/graphs/persistence.py#L49) · [恢复前检查](../../ember/graphs/graph_manager.py#L388)

| 字段 | 用途和可核对的样本内容 |
| --- | --- |
| `format_version` | 本例为 2，选择兼容的元数据格式 |
| `runtime_identity` | Foundry 版本与 8 个 Runtime 文件的 SHA-256，包含 Python 入口、原生扩展和 CUDA hook。用于识别同版本号的不同构建 |
| `compatibility` | 模型、执行配置、rank、Torch、CUDA、设备能力、FlashInfer、通信、KV 几何与容量、资源计划摘要 |
| `final_alloc_offset` | Foundry 分配区在 SAVE 结束时的游标，本例为 1,802 MiB。LOAD 据此预映射剩余区间 |
| `buffers` | 10 个 Decode 桶各 11 项固定地址，包括 token、position、写入槽、上下文、页表及注意力工作区 |
| `resources` | 1,572 个命名地址，涉及权重、KV、通信、激活和 Prefill 等对象。恢复图前和现场指针逐项比较 |
| `resource_plan` | 主执行路径共享工作区。12 个逻辑资源、56 个操作，绑定到 1 个 128 MiB 存储槽，含各 Decode 桶、Prefill、BLAS 的使用关系 |
| `execution_resources` | 完整资源计划 `plan`、视图表 `views`、后端与算子约定 `contracts`，详见下表 |
| `restore_init_plan` | 模型预热的后端约定、分配事件和起止游标。LOAD 复现分配并重置可变状态 |

**资源表里能直接看出“地址”和“内容”的区别。** 每 rank 的 `execution_resources.plan` 有 1,805 条资源声明，其中 1,798 条存储绑定映射到 221 个根存储槽，另 7 个是外部句柄。`views` 有 1,584 项，包含张量视图和句柄相关描述。`resources` 数的是具名地址，一个句柄可对应多个地址，主机视图也不必有固定 GPU 地址。

- `graph.bind` 的 1,805 项要求只检查地址或已绑定对象。权重视图在这一步就能与图绑定。
- `worker.ready` 在其后还有 520 项内容要求和 7 项组或外部绑定要求。520 项包括 515 个权重视图和 5 个通信缓冲区或标志。
- [执行资源表](../../ember/resources/execution_resources.py#L84) 复用持久化的槽和偏移，并根据当前对象重建、检查要求。权重完成由 [传输汇合](../../ember/graphs/graph_manager.py#L280) 保证，[协调器](../../ember/engine/coordinator.py#L309)还要等全组就绪。资源表记录的是检查条件，调度顺序由启动代码实现。

### `execution_resources.contracts` 的 17 项约定

| 字段 | 持久化内容与用途 |
| --- | --- |
| `weight_layout` | 权重完整布局及根地址，供 Native LOAD 和图外模型共用 |
| `activation_arena` | [激活区](../../ember/resources/activation_arena.py#L98)按 641 个操作的生命周期，将 385 个输出绑定到 3 个可复用槽，容量分别为 50、25、1 MiB。记录每个输出对应算子、参数、形状和类型。独立 Prefill 流有自己的缓冲区 |
| `operator_resources` | 385 个输出的写入约定、原地和不透明操作，以及 workspace、Decode 和 Prefill 元数据绑定 |
| `step_resources` | Decode 与 Prefill 的逐步输入布局、主机与设备暂存区、元数据计划。实际 token、位置和请求页表由请求产生 |
| `decode_attention` | FlashInfer FA2、Tensor Core、split-KV 策略、最大上下文 4096 等约束 |
| `prefill_graphs` | 11 种形状、每种 2 个槽、22 份布局。SAVE 用短、长、短上下文确认参数稳定，LOAD 每槽仍做一次现场 plan 并核对。由 66 次降至 22 次。[实现](../../ember/graphs/prefill_graphs.py#L104) |
| `kv_residency` | KV 维度、地址寿命、物理页组与清零策略。`compatibility.kv_capacity` 提供 16,385 个虚拟块，每块 16 token，每 32 块一组。实际映射受本次预算和使用量约束 |
| `decode_qkv_prepare`、`prefill_qkv_prepare` | Q/K RMSNorm、RoPE、KV 写入及步幅约束。Prefill 还描述末层仅写 KV 的出口 |
| `norm_dispatch` | CuTe 调用方式、精度、设备能力、源码摘要和函数选择规则 |
| `decode_reduce_norm` | 跨卡归约与归一化后端、工作区大小、当前对端绑定和通信标志重置 |
| `prefill_row_output` | 行并行输出借用哪块 TP 缓冲区、写入者、读取者及可复用时刻 |
| `blas_workspace`、`prefill:blas` | 两条执行流的 BLAS 工作区约定、容量和实现身份，进程内建立实际句柄 |
| `graph_memory` | 捕获池的共享范围、图地址的生存期和临时结果的有效期 |
| `decode_scores`、`model_output` | 词表分片上的分数布局、候选格式、排除填充项、平分取较小全局 ID，以及最终 token ID 的类型与有效期 |

## 四、Runtime 复现的两段分配历史

**预热与 Capture 有独立记录。** 四个 rank 的归档都能由以下事件串接到相同的最终偏移。数字是相对于 Foundry 分配区基址的 MiB。

```text
1696 ── InitPlan 预热分配，20 + 20 + 20 ──→ 1756
1756 ── graph_0_decode_1，2 + 2 ──────────→ 1760
1760 ── graph_10_prefill_128_1_0，2 + 20 ─→ 1782
1782 ── graph_22_prefill_2048_16_0，20 ───→ 1802
```

1. **模型预热的 60 MiB。** [SAVE](../../ember/graphs/restore_init.py#L15) 在 `_warmup` 前后单独记录。`restore_init_plan.contract` 保存后端 `bf16-paged-tp`、修订号 2 和 6 项有序要求。模块从 fatbin 恢复，模型和 KV 绑定稳定存储，通信建立现场连接，显式准备 cuBLAS 工作区，Runtime 重放惰性分配，最后清理 KV 和通信状态。[后端定义](../../ember/execution/execution_backend.py#L31) · [事件与游标校验](../../runtime/native_restore/apply.py#L28)
2. **各图捕获的 46 MiB。** `graph_*.json → allocator_events` 各自记录起始地址和事件。32 张图里仅上面 3 张新增了分配，合计 5 次。沿归档顺序检查全部 32 张的起点和每个事件的目标地址，终点恰好等于 `ember.json.final_alloc_offset`。这些字节数描述分配轨迹，磁盘上存储事件参数。
3. **图与内核。** 10 个 Decode 桶为 1、2、4、8、16、24、32、40、48、64。22 张 Prefill 图对应 11 组“行数、批量”与双槽。`graph_manifest.json` 分出 19 个同 rank 拓扑组。13 个成员 JSON 省去显式依赖边，例如 Decode 48 共享 Decode 40 的拓扑。各图仍保存自己的节点与参数。
4. **节点如何变回可执行图。** 每 rank 的图 JSON 共 26,666 个 Kernel 节点、68 个 Memcpy 和 946 个 Memset 节点。记录了核函数标识、网格与线程块、共享内存、属性、参数字节、输出 Tensor 的地址与形状等。样本的 generator 列表为空。fatbin 目录含 84 条模块记录、3,339 个函数入口条目。按模块散列与函数名匹配，图里实际引用的 92 个不同组合均可查到。LOAD [重载模块](../../ember/graphs/persistence.py#L144)，[重建并交接图](../../ember/graphs/graph_manager.py#L427)，在本进程取得可调用的 CUDA 对象。

**图恢复完成和服务就绪仍是两个时刻。** 跳过模型预热前向后，图可以在权重传输结束前交接。也可能权重先到齐。[同配置的两次实测](2026-12-23-startup-composition.md)中两种顺序都出现过。

## 五、已恢复 CUDA Graph，为什么还归档图外算子

图回放通过捕获的节点调用内核。图外 Prefill、混合前向及选择候选等路径还要从框架直接发起调用，需要额外的调用入口和专用参数。

| 技术 | 保存和恢复方式 |
| --- | --- |
| [FlashInfer](../../ember/execution/flashinfer_aot.py#L34) | SAVE 从进程实际映射中选出本配置的两种批量 Prefill 库和 `silu_and_mul`。LOAD 校验版本、目标 `90a` 和文件摘要，设置 AOT 目录，检查库是否实际映射 |
| [CuTe](../../ember/models/exact_cute_norm.py#L88) | SAVE 导出隐藏宽度 5120 的 RMSNorm、Fused Add RMSNorm。LOAD 装载对象，绑定首层输入、残差路径，调用时再传实际行数与张量 |
| [Triton](../../ember/execution/image_startup.py#L52) | SAVE 按本地头数、KV 步幅、RoPE 参数和词表分片编译四个 cubin。LOAD 用镜像里的签名、符号与启动参数创建函数，调用时传当前流和地址。四个 rank 的 `candidate.cubin` 内容各异，另三个同名 cubin 在样本中各自相同 |

## 六、哪些内容随配置改变

以下为源码支持的其他组织方式，单独列出以区分此次 329 个文件的实际构成。

| 启用条件 | 归档或关联文件 |
| --- | --- |
| [其他部署入口](../../ember/entrypoints/deployment.py#L181) | 新版 `complete.json` 可带 `launch`，保存模型路径、固定权重与部分调度默认值。本例根清单只有 `format`、`identity`、`ranks`、`execution_plan` |
| [磁盘权重打包](../../ember/weights/packed_weights.py#L25) | `rank-weights.bin` 实际存本 rank 的权重字节，`rank-weights.json` 描述切片、偏移和来源。与本例的 `weight-transfer.bin` 性质不同 |
| [DP 归档](../../ember/engine/dp_engine.py#L163) | 独立归档在外层增加 `ember-dp-v1` 清单、各 `dp_N/` 的路径与清单摘要。共享模式可让多个副本复用一份组归档 |
| [MoE / EP](../../ember/execution/moe_aot.py#L58) | 按配置增加 `moe-prefill.json`、专家 gather / finalize 特化键及 `.o`，路由可用 `moe_utils.so`。组计划还可记录专家布局和归并策略 |
| [分离式 MLA](../../ember/execution/mla_startup.py#L40) | `mla_startup.json`、`mla.cubin`、候选和选择内核。对应的[镜像](../../ember/execution/split_image.py)使用本模型的操作数顺序 |
| [LoRA](../../ember/graphs/graph_manager.py#L304)、混合与验证图 | 可能增加 adapter 或其他图桶及资源约定。适配器因子和 [plan.json](../../ember/weights/lora.py#L88) 由独立准备流程产生，图中固定槽位可以绑定不同内容 |
| [常驻 Worker](../experiments/2026-12-15-prepared-image.md) | 增加可释放工作区的布局约定。已实例化的图、运行进程和当前物理页属于内存中的运行状态 |
| 额外的传输实验 | [层组里程碑](../../ember/weights/progressive.py#L61)、[跨 rank 协同读](../../ember/weights/tp_read.py#L16)、[映射读计划](../../ember/weights/mapped_transfer.py#L88)可从既有产物派生到指定路径。层组方案已暂停，均未计入本样本 |

## 七、怎样归因到启动优化

| 机制 | 从在线阶段移走的工作 | 在线仍须满足的条件 |
| --- | --- | --- |
| 执行镜像 | 实例化完整模型来发现执行结构和操作数 | 读取镜像，绑定当前张量和算子 |
| 资源规划 | 反复分析激活生命周期、槽位复用、工作区和稳定的注意力布局 | 映射真实存储，建立设备计划，核对固定地址 |
| 权重计划 | 从模型发现目标，重新推导分片、排序和传输边界 | 读取实际权重并完成 DMA |
| InitPlan 与通信计划 | 用真实模型前向和部分试跑通信复现初始化状态 | 建立新的通信与工作区，重放事件、复位可变状态 |
| CUDA Graph 与 fatbin | 重新 Capture、用模型前向触发内核加载 | 加载模块，实例化并交接可执行图 |
| 图外算子 AOT | 选定算子的在线编译和首次特化 | 绑定本进程的函数入口，按实际请求传参 |

**证据与范围。** h20 `/home/kanascale/Ember/experiments/runs/service-20261217/archive-p17a`，核对时仓库 `0d2268b5a0`，有未提交改动。该提交标识核对时的源码，归档身份按 [complete.json 的 SHA-256](../../experiments/results/image-depth-20261226/measured/identity.txt#L21) `871db63ceddd5769e07f6864a343f2b8d7f349495ff9188364d1fec15e23115e` 确定。只读核对前后摘要一致。检查了四个 rank 的组计划与镜像引用、资源计划摘要、权重地址与传输描述、AOT 摘要、图分组与二进制文件头、分配事件和内核目录。归档记录的 8 个运行库文件摘要均与 [Runtime v4](../../runtime/native_restore/README.md) 一致。CSV 的图统计只填在 JSON 行，避免重复计数。字节按文件逻辑长度统计，未测实际磁盘 I/O，未解码全部二进制节点或核验外部权重内容。本次未运行 GPU。服务还需提供匹配的运行环境、传输库、模型目录与分词器资源。归档不保留运行中的 CUDA 上下文、进程句柄、请求队列、历史 KV 数值或实际推理结果。
