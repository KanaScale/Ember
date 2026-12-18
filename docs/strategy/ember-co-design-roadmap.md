# Ember：核心 Co-design 原则与原型开发路线

2026-12-17 后续建设见[架构差距与 P36 起建设计划](2026-12-17-architecture-gaps.md)。P34 暂停进一步优化。

2026-12-16 建设更新见[功能扩展与启动成本](../team/project.md#功能扩展与启动成本)，约定按需依赖、SAVE 规划、LOAD 绑定与功能开关对照。

2026-12-05 执行更新：后续采用[自主 infra 与轻量执行原则](../../AGENTS.md#项目执行原则2026-12-05-用户确定)。下文保留早期路线讨论，其中优先复用成熟框架核心组件的建议作为历史记录。

> 文档性质：初步架构设计与研究路线。本文整理自关于 Ember 原型开发及核心 Co-design 的两轮讨论。所提出的机制和性能目标属于待验证的设计假设，而非已经实现或实验确认的结论。

## 1. 研究定位

Ember 是一个面向 CUDA Graph Persistence & Restore 的原生持久化 LLM 推理系统（Persistence-native LLM Inference System）。

现有推理框架通常并未将 CUDA Graph 的跨进程持久化作为基础设计约束。因此，当 Foundry 等 Persistence Runtime 与现有框架集成时，可能需要通过额外的 Hook、初始化流程调整或关闭部分优化来保证正确性。

Ember 的目标不是简单地重新实现 Foundry，也不是逐个修复已有算子的兼容性问题，而是探索：

> 通过 Framework + Runtime Co-design，减少跨进程持久化引入的兼容性约束，在保留 CUDA Graph Restore 启动加速收益的同时，尽可能保留推理框架原有的高性能优化能力。

其中，**资源生命周期管理（Resource Lifecycle Management）是 Ember 最核心的设计原则**。显存管理、执行模型、通信资源重建及优化状态管理等机制都应围绕这一原则展开。

最终的研究贡献需要由原型和实验决定，不宜在开发前预设所有机制都有效或具有创新性。

## 2. 开发策略：最小架构与增量 Co-design

Ember 采用 Minimal Architecture + Incremental Co-design 的开发路线。

不需要在开始实现之前确定所有 Co-design 的具体方案。当前已有足够的研究动机，但部分兼容性分析仍属于理论推断。继续进行纯理论分析的边际收益有限，应该尽早建立可运行的原型。

基本策略是：**提前确定架构边界和关键不变量，将具体优化机制留给真实问题驱动。**

- 提前确定 Framework 与 Runtime 的职责边界、资源生命周期、基本内存管理模型、Graph 管理方式及 SAVE / LOAD / Serving 流程。
- 初期复用 Foundry 的持久化能力、现有高性能算子，并系统借鉴或复用 vLLM、SGLang 等成熟框架的调度、KV 管理与模型执行机制；Ember 只实现验证持久化问题所需的适配与边界。
- 遇到真实兼容性问题后，先验证原因和最小解决方案，再考虑将其抽象为可复用的机制。
- 通过多个案例验证抽象的通用性，避免将逐算子适配包装成 Co-design。

研究迭代过程：

```mermaid
flowchart LR
    A[实现基础功能] --> B[发现实际兼容性问题或瓶颈]
    B --> C[设计最小解决方案]
    C --> D[抽象共性机制]
    D --> E[验证正确性、性能与通用性]
    E --> A
```

## 3. 核心 Co-design 概览

| Co-design | 核心问题 | 初期优先级 |
| --- | --- | --- |
| Resource Lifecycle | 资源何时创建、初始化、使用、恢复和销毁？ | P0 |
| Memory Management | 如何管理资源身份、所有权、地址和显存布局？ | P0 |
| Execution Model | 如何划分初始化、Capture、Restore 与 Serving 的行为边界？ | P0 |
| Graph Management | 如何描述 Graph、管理其资源依赖并选择兼容的 Graph？ | P0 |
| Distributed Execution | 如何管理跨 Rank 的资源依赖与执行一致性？ | P1 |
| Optimization State | 如何保存、恢复和验证 Autotune、JIT 等优化状态？ | P1 |

P0 表示需要从原型开始就考虑；P1 表示需要预留架构空间，但不要求在第一版实现完整机制。这些方向并非六个彼此独立的研究模块，而是围绕资源生命周期形成的一套资源与执行模型。

## 4. Resource Lifecycle Co-design

### 4.1 核心思想

传统推理框架中的资源通常遵循 Create → Initialize → Use → Destroy 的生命周期，并默认资源只需要在当前进程内有效。

Ember 需要从一开始考虑跨进程重建。SAVE 与 LOAD 是两条正式的执行路径，而非普通推理流程之外的临时补丁。

```mermaid
flowchart TD
    A[Resource Declaration] --> B[SAVE: Create / Initialize]
    A --> C[LOAD: Reconstruct / Initialize / Rebind]
    B --> D[Graph Capture]
    D --> E[Persist Graph and Required State]
    C --> F[Graph Restore / Validate]
    E --> G[Serving]
    F --> G
    G --> H[Destroy]
```

图中的 SAVE 与 LOAD 分支描述两种模式，不表示必须在同一进程中依次执行。

### 4.2 资源分类与恢复策略

| 资源类型 | 示例 | LOAD 时的处理方式 |
| --- | --- | --- |
| Immutable Resource | Model Weights、Kernel Binary | 重新加载 |
| Persistent Resource | Graph Workspace、Static Buffer | 恢复兼容的地址与布局 |
| Reconstructable Resource | Communicator、Peer Mapping | 重新构建或绑定 |
| Optimization State | Autotune Tactics、Kernel Config | 恢复兼容的优化决策 |
| Dynamic Resource | Request、Attention Metadata | 根据运行时请求更新 |
| Temporary Resource | 临时计算 Buffer | 按需分配与回收；Graph 依赖的临时资源须满足相应恢复约束 |

以上是初步分类，并非互斥的资源类型系统。例如，Workspace 的地址可能需要稳定，而其中的数据可能需要重新初始化。第一版不必实现完整的通用 Resource Manager。

### 4.3 从一开始遵守的原则

每个模块应明确自己拥有或依赖哪些资源、何时创建和初始化这些资源、资源何时失效，以及 LOAD 时如何恢复。

应尽可能避免将持久化资源的创建、通信注册、JIT 和 Autotune 隐藏在第一次 Forward 或 Capture 的副作用中。对于现有第三方算子无法避免的隐式行为，可以先利用 Foundry 的记录与恢复机制处理，再根据实际问题决定是否扩展。

## 5. Memory Management Co-design

### 5.1 逻辑资源与物理显存分离

Foundry 利用 VMM 与确定性显存分配重建 Graph 所依赖的虚拟地址。Ember 初期复用这套能力，但 Framework 可以显式管理自己拥有的资源语义。

长期可以探索基于逻辑资源身份的管理方式，使资源的身份不完全取决于它是第几次显存分配。

```python
# 概念性接口，非已实现 API
workspace = memory_manager.allocate(
    resource_id="attention.decode.workspace",
    size=workspace_size,
    lifetime="engine",
)
```

资源身份、大小、所有权及生命周期等信息可以由 Framework 提供，具体的地址预留、分配、映射与恢复由 Runtime 负责。

第三方算子内部的 Allocation 未必能获得逻辑身份。因此，基于资源身份的恢复机制属于后续研究方向，不能假定可以立即替代 Foundry 的分配记录机制。

### 5.2 显存生命周期和复用

需要区分 Graph 直接引用的固定地址 Buffer、Request 生命周期内的动态数据、多张 Graph 共享的 Workspace，以及必须独占的资源。

**地址稳定不等于所有资源都必须永久驻留。** 显存复用和回收必须考虑 Graph 依赖、资源生命周期与执行顺序，避免为持久化付出不必要的显存开销。

第一版只需明确资源所有权、固定 Buffer 与动态数据的边界，并复用 Foundry 的底层内存管理能力。

## 6. Execution Model Co-design

### 6.1 显式划分执行阶段

Ember 不应仅拥有 SAVE 和 LOAD 两个配置选项，而应拥有明确的执行生命周期模型。

| 阶段 | 主要职责 |
| --- | --- |
| Prepare | 模型加载、JIT、Autotune、资源需求确定 |
| Materialize | 建立兼容的显存布局、通信资源、Static Buffer |
| Capture / Restore | 捕获新 Graph 或恢复已有 Graph |
| Plan | 根据运行时 Batch 更新调度元数据 |
| Execute | Graph Replay 或 Eager Execution |

这些是逻辑阶段，而非要求所有操作严格串行完成。例如，模型加载本身需要内存分配；必要的 Capture 内分配也可以由 Runtime 记录。

### 6.2 阶段约束

| 行为 | Prepare / Materialize | Capture | Serving |
| --- | --- | --- | --- |
| JIT Compilation | 允许 | 原则上提前完成 | 非 Graph 路径可按需允许 |
| Autotune Benchmark | 允许 | 禁止不兼容的 Benchmark 行为 | 非 Graph 路径可按需允许 |
| 持久化资源创建 | 允许 | 必要时记录 | 受 Graph 资源依赖约束 |
| GPU Synchronization | 允许 | 受 CUDA Capture 约束 | 按需 |
| 动态 Metadata 更新 | 初始化 | 初始化或记录兼容操作 | 允许 |
| Graph Replay | 非主要职责 | 非主要职责 | 允许 |

此前讨论的 FlashInfer Issue #25 与 Triton Autotune PR #50 都说明了明确阶段边界的价值：前者涉及调优过程对 SAVE / LOAD 分配一致性的影响；后者涉及在 Capture 期间意外进行 Benchmark 和 GPU Synchronization。

Ember 应尽可能将不确定性较强的优化与资源准备过程和静态执行图的 Capture / Restore 解耦。但具体实现仍需验证，不能假设阶段划分本身就解决全部兼容性问题。

## 7. Graph Management Co-design

CUDA Graph 在 Ember 中应当是一等执行对象，而不是可有可无的性能优化选项。

第一版可以简单地按 Decode Batch Size 管理 Graph，但不应让整个框架永久依赖 `graphs[batch_size]` 这一假设。

```python
# 概念性描述，非已实现 API
GraphSpec(
    execution_mode="decode",
    num_tokens=32,
    attention_backend="flashinfer",
    parallel_config=...,
    resource_layout=...,
)
```

GraphSpec 的字段用于描述执行兼容性，不意味着每个字段都必须成为独立的索引维度。

Graph Manager 从一开始应回答三个问题：

1. 一张 Graph 对应什么执行任务？
2. Graph 依赖哪些资源？
3. 当前 Batch 与运行环境是否满足该 Graph 的兼容性约束？

初期只需实现基本 Decode Graph Registry、Capture / Restore / Replay 与必要的输入适配。Mixed Prefill/Decode Graph、Graph-aware Scheduling、Graph Specialization、Padding 策略等后续再研究。

## 8. Distributed Execution Co-design

第一版可以是单 GPU，但不应在架构上假定系统永远只有一个进程和一个 GPU。通信资源恢复可能成为后续重要的研究方向。

可以将单 GPU 视为 `world_size=1` 的 Execution Group，提前明确：

- Engine 与 Worker 的职责边界。
- Resource ID 的 Rank / Group 命名空间。
- 各 Rank 的 Graph 是否需要作为一组分布式执行对象进行管理。
- LOAD 完成与 Ready 状态如何定义；涉及通信时，需要考虑所有相关 Rank 的资源与执行一致性。

Distributed VMM、IPC Reconstruction、NCCL、Custom AllReduce 以及融合通信算子的具体恢复机制不需要立即实现。

后续应先验证真实的通信资源恢复障碍，再抽象通用机制，避免为每种通信 Kernel 单独设计持久化方案。

**2026-11-29 进展与当前架构候选：**TP2/TP4 已完成原生通信优化的恢复验收；这不等于跨 rank Graph Template。新的[模板可行性评估](cross-rank-graph-template-feasibility.md)将共享程序描述、rank 资源绑定和全组 Ready 分开：TP4 现有 256 图可离线无损分解，但尚不能省去非代表 rank 的 capture。下一步围绕显式 `GraphTemplate` / `RankBinding` / `DistributedGraphPlan` 建立有限原型，目标是减少重复捕获依赖，而非扩充局部补丁。现有 Foundry 进程内模板与各 rank 本地 CUDA 实例继续复用；不把归档压缩或已有上游能力当作新执行收益。

## 9. Optimization State Co-design

从架构上区分四类状态及其持久化策略：

| 状态 | 内容 |
| --- | --- |
| Execution State | CUDA Graph、Kernel Launch、Graph Topology |
| Resource State | Memory Layout、Workspace、Communication Resources |
| Optimization State | Autotune Winner、Tactics、Kernel Config、Compiler Cache |
| Runtime State | Request、KV Cache 内容、Scheduling Metadata |

Graph Archive 不应仅被理解为 Graph 文件的集合，而应包含或关联重建高性能执行环境所需要的状态和兼容性约束。普通实例启动场景不要求持久化活跃请求或 KV Cache 内容。

未来 Archive 可以采用如下逻辑组织：

```text
archive/
├── manifest
├── graphs/
├── kernels/
├── resources/
├── optimization/
└── compatibility/
```

第一版无需改变 Foundry Archive 的实际格式，也无需实现统一 Autotune Manager；只需要保留优化状态独立管理的边界。

## 10. 总体架构

```mermaid
flowchart TD
    subgraph F[Framework]
        S[Scheduler]
        M[Model Runner]
        G[Graph Dispatcher / Manager]
        K[KV Cache Manager]
    end
    subgraph C[Framework + Runtime Co-design]
        L[Resource Lifecycle]
        MM[Memory Management]
        E[Execution Model]
        GM[Graph Management]
        D[Distributed Execution]
        O[Optimization State]
        V[Compatibility Contract]
        L --- MM & E & GM & D & O & V
    end
    subgraph R[Persistence Runtime]
        A[VMM / Allocator]
        B[Kernel Registry]
        P[Graph Restore]
        Q[Communication Resources]
    end
    F <--> C
    C <--> R
    R --> H[Existing GPU Kernels: FlashInfer / Triton / cuBLAS / Collectives]
```

资源生命周期是贯穿整个架构的核心原则；Compatibility Contract 作为横切约束，描述资源、执行图和运行环境的兼容条件。该架构为设计设想，不要求初期实现所有方框对应的独立模块。

## 11. 原型范围与组件选择

### 11.1 最小功能范围

初期目标是建立一个足够简单、能够独立运行、具有 CUDA Graph Persistence 原生执行路径的 LLM 推理框架。

- 单 GPU、Qwen3 Dense Model。
- 基本 Prefill / Decode、Paged KV Cache、基础 Continuous Batching。
- Decode Graph Capture、Dispatch、Replay、Restore。
- 完整 SAVE → Process Exit → LOAD → Serving 流程。

初期暂不要求 TP / EP、MoE、Chunked Prefill、Prefix Caching、Speculative Decoding、自定义通信 Kernel 或复杂算子融合。

### 11.2 优先复用已有组件

| 组件 | 初期策略 |
| --- | --- |
| Model Runner、Scheduler、KV Cache Manager | 已有轻量原型用于验证生命周期；后续先对照 vLLM、SGLang，能稳定复用的组件优先复用，其余按已验证机制适配 |
| Attention | 复用 FlashInfer |
| GEMM / Normalization | 复用 PyTorch 等已有实现 |
| CUDA API Hook、VMM Allocator | 复用 Foundry |
| Graph Serialization / Reconstruction | 复用 Foundry |
| Communication Runtime | 依据实际问题逐步扩展 |

将 [vLLM](https://github.com/vllm-project/vllm)、[SGLang](https://github.com/sgl-project/sglang) 作为实现与性能基线；[nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) 可作为轻量级组织方式参考。具体的版本、复用候选和验收门槛见[成熟框架复用计划](framework-reuse-plan.md)。Persistence 的资源生命周期与 Graph 恢复仍需显式验证。

### 11.3 建议目录结构

```text
Ember/
├── ember/
│   ├── engine.py
│   ├── scheduler.py
│   ├── model_runner.py
│   ├── kv_cache.py
│   ├── graph_manager.py
│   ├── models/
│   │   └── qwen3.py
│   ├── operators/
│   │   └── attention.py
│   └── runtime/
│       ├── memory.py
│       ├── persistence.py
│       └── communication.py
├── tests/
├── benchmarks/
└── docs/
```

初期 `runtime/` 可以只是 Foundry 的轻量封装。只有当 Foundry 的现有机制限制了 Ember 的研究目标时，才扩展或修改 Runtime。目录为建议，不代表已经存在的代码结构。

## 12. 阶段性开发路线

| 阶段 | 目标 | 验收条件 |
| --- | --- | --- |
| V0 — Minimal Inference Engine | 单 GPU、Qwen3、FlashInfer、KV Cache、基础 Scheduler | 正确完成文本生成 |
| V1 — Persistence-native Execution | 资源生命周期、显存管理、Graph 生命周期、SAVE / LOAD | 新进程无需重新 Capture 已保存的 Graph 即可完成推理 |
| V2 — Distributed Persistence | TP=2、共享显存、通信资源重建、高性能 AllReduce | 验证通信 Graph 恢复，尽可能保留原生通信优化 |
| V3 — Optimization-preserving Persistence | Autotune State、JIT Cache、Workspace、Operator Fusion | 通过对照实验验证原生优化收益能否保留 |
| V4 — Advanced Co-design | 根据原型问题决定是否研究 Graph-aware Scheduling、Graph Specialization、MoE / EP 等 | 由实际研究问题决定 |

版本顺序是建议，不是固定计划。若某项问题提前出现，可提前研究对应机制。

**第一个综合 Milestone（V0 + V1）：** 在单张 GPU 上，组合必要的轻量框架代码、成熟推理组件、FlashInfer 和 Foundry Runtime，实现 Qwen3 的完整 SAVE → Process Exit → LOAD → Serving 流程。先保证正确性与可恢复性，不追求初期性能领先或架构完美。已有原型完成该纵向切片；后续扩展应优先评估成熟框架复用与增量集成。

## 13. 初期必须确定与可以延后的设计

| 设计方向 | 初期必须确定或实现 | 后续扩展 |
| --- | --- | --- |
| Resource Lifecycle | 创建、初始化、恢复、销毁边界 | 通用资源依赖图 |
| Memory Management | 固定 Buffer 与动态 Buffer 分离、资源所有权 | 基于资源身份的恢复 |
| Execution Model | Prepare / Capture / Restore / Serving 分离 | 自动状态管理 |
| Graph Management | Decode Graph Registry、兼容性边界 | Mixed Graph、Graph-aware Scheduling |
| Distributed Execution | Worker 抽象、预留 Rank / Group 信息 | TP、通信资源恢复 |
| Optimization State | 独立状态管理边界 | 统一 Autotune 与 Compiler Cache 管理 |

## 14. 三个不可妥协的架构原则

1. **资源生命周期显式化（Explicit Resource Lifecycle）**：资源的创建和初始化不应无意间成为 Model Forward 的副作用。
2. **资源管理与计算执行解耦（Resource–Execution Decoupling）**：Kernel 尽可能依赖已经建立的资源，计算执行不负责资源生命周期管理。
3. **持久化执行原生化（Persistence-native Execution）**：Capture 与 Restore 从一开始就是正式执行路径，而不是先实现普通推理框架，再额外添加 SAVE / LOAD Patch。

这三个原则是初期设计方向，不代表现有第三方算子已经全部满足这些约束。

## 15. 研究验证与开放问题

后续应由实际兼容性问题决定扩展方向。对于每个新增机制，需要区分：它解决的是 CUDA Graph 本身的约束，还是跨进程 Persistence 额外引入的兼容性约束；它是否能够推广到其他算子；其性能收益和维护成本如何。

评价应关注正确性、启动时间、稳态 TPOT / Throughput、通用性及适配成本，而不是仅统计支持的算子数量。

当前尚未确定最终的研究贡献是 Distributed Resource Management、Persistent Execution Model，还是其他由原型发现的机制。统一的 Persistence-native Resource and Execution Model 是一个候选研究方向，需要通过实现和实验检验。

## 16. 相关资料

- [Foundry](https://github.com/foundry-org/foundry)
- [Foundry Issue #25：FlashInfer MoE Autotune](https://github.com/foundry-org/foundry/issues/25)
- [Foundry PR #50：vLLM TP=2 SAVE/LOAD 与 Triton Autotune](https://github.com/foundry-org/foundry/pull/50)
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer)
- [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm)

---

**结论：先建立以资源生命周期为中心的最小可运行系统，再让 Co-design 从真实问题中逐步演进。不要为了提前覆盖所有可能的算子和通信机制而延迟原型实现。**
