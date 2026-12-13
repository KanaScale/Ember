# Ember 统一资源生命周期 API 实现方案

2026-12-07状态：用户暂停资源管理schema方向，保留已有实现和验证结果。下文作为设计与历史路线记录，未完成条目不作为当前待办；待用户明确恢复后再继续。

后续执行采用[2026-12-05 轻量原则](../../AGENTS.md#项目执行原则2026-12-05-用户确定)：默认特定模型/配置，每组一次，异常再重测。下文多轮消融与完整验收设计保留为本次已完成实验的历史方案。

日期：2026-12-05。本文保留实施前的设计与验收条件；用户随后授权实施。资源 schema、CPU planner、运行时绑定和 attention workspace 切片已实现，实际版本、验证结果、失败及适用范围以[实施报告](../experiments/2026-12-05-resource-schema.md)和[当前状态](../team/status.md)为准。设计基线为本地 `main` 的 `c3b2d94`，调查开始时工作区干净；实施使用独立冻结源码，未覆盖服务器 dirty 主工作树。

目标是把 Framework 已知的资源语义交给 Runtime，用于安全的存储规划、绑定与执行，恢复或解锁 Foundry 因框架兼容性受限的收益。建议先建立可验证的资源使用合同，接入现有执行路径，再以通用 FlashInfer attention workspace 共享完成第一个优化闭环。统一命名本身只算架构整理；显存、容量和性能分别验收。

本次依据[共享讨论](https://chatgpt.com/s/t_6b13b9f5715c8191ab19b18ba094130f)、[项目定位](Ember_研究定位与Co-design核心共识.md)、[现行接口](../team/interfaces.md)及下列源码制定方案。共享页展示一条完整助手回复，核心建议为“资源描述、使用关系、运行时绑定”分离，区分五种生命周期，并用原实现、仅 schema、schema 加优化三组验证。此前截图及其未展示的对话不作为额外事实依据。

进一步图恢复加速和在线跨 rank 模板重建仍暂停。当前方案保留现有恢复时序；初始化依赖可以进入 schema，但不据此自动启动重排、重叠或模板研究。

## 现有架构与缺口

| 当前入口 | 已有能力 | 统一合同需要补足的内容 |
| --- | --- | --- |
| [init_contract.py](../../ember/graphs/init_contract.py)、[execution_backend.py](../../ember/execution/execution_backend.py) | `InitResource(name, policy, requires)`、有序依赖检查；`BoundInitPlan` 持有 prepare/reset 回调 | 依赖目前是资源名称，缺少地址、内容、通信就绪等条件；没有资源范围、访问关系和完成凭据；声明没有逐项驱动执行 |
| [execution_plan.py](../../ember/execution/execution_plan.py) | ExecutionPlan 拥有输入和 attention，GraphEntry 持有图输入、workspace、输出；provider 汇总权重/KV/通信地址 | 缺少统一容量、别名、读写范围、内容版本和图引用约束；地址字典不能直接供规划器证明复用 |
| [graph_manager.py](../../ember/graphs/graph_manager.py) | 集中 capture/SAVE/LOAD/replay；恢复核对地址；逐图交接 | 构造阶段直接分配 bucket 资源；缺少先声明需求、后物化的接缝；图对资源的保活关系依赖对象引用和关闭顺序 |
| [resource_manifest.py](../../ember/resources/resource_manifest.py)、[binding_identity.py](../../ember/bindings/binding_identity.py) | 历史绑定路径已有 `StorageSpec`、显式 alias、范围/对齐检查、lease、回滚、generation/context 校验 | CPU catalog 不跟踪 GPU 访问，close 要求调用方先 drain；未进入原生 TP 主线；`initialized` 是单一状态，不足以表达异步和多种就绪条件 |
| [tp_collective.py](../../ember/distributed/collective.py)、[tp_worker.py](../../ember/distributed/worker.py) | 当前 peer/signal 表、owned stream、全组 Ready、先销毁图再释放通信；部分输出可借用到下一次 collective | 远端访问、借用内容有效期与地址保活缺少共同表示；不能仅凭本 rank event 判断 peer 可释放 |
| [weight_pipeline.py](../../ember/weights/weight_pipeline.py)、[restore_init.py](../../ember/graphs/restore_init.py) | 双缓冲 pinned host slot、H2D 完成后归还、真实分配事件记录重放 | 可接入共同的完成条件与资源描述；已有时序不能因 schema 拓扑排序而改变 |
| [kv_cache.py](../../ember/cache/kv_cache.py)、[scheduler.py](../../ember/scheduling/scheduler.py) | 固定物理 KV、逻辑页增长、prefix 引用、COW copy pin、压力重算 | 应暴露池容量和执行所需页租约；分页与缓存算法继续由原模块负责，不将每个 token 变成全局 catalog 操作 |
| [tp_engine.py](../../ember/distributed/engine.py)、[prefill_attention.py](../../ember/execution/prefill_attention.py) | 同一迭代先完成 decode，再执行 batched prefill；prefill wrapper 在图存储冻结后创建 | 可以声明阶段互斥与 workspace 需求；需要覆盖 plan、warmup、capture、诊断等访问，而非只分析正式 replay |

历史 `ResourceCatalog` 的 `resolve(access=...)` 校验单个 view，尚不是跨操作读写或别名冲突分析。它的 CPU 测试也不能证明真实 GPU 生命周期安全。复用其已验证的声明、身份和 lease 规则，避免将历史全图绑定 pipeline 整体迁入原生引擎。

## 统一合同的结构

推荐使用 Python 冻结 dataclass 和受限枚举定义语义，生成规范 JSON 作为可持久化描述。暂不增加服务协议或通用 DSL，也不引入 MLIR 依赖。schema 校验既包括字段格式，也包括引用、范围、依赖环、读写冲突和后端能力；JSON Schema 单独不能完成这些检查。

```mermaid
flowchart TD
    A[ModelAdapter 与执行和通信后端] --> B[ResourceSpec 与 ResourceUse]
    B --> C[准备阶段校验和规划]
    C --> D[ResourcePlan 存储槽位与依赖]
    D --> E[当前 rank providers 物化和绑定]
    E --> F[BoundResourceSet 当前 owner 与完成凭据]
    F --> G[现有 GraphManager 和执行计划]
    G --> H[紧凑执行句柄与 KV 页租约]
```

### 资源描述

`ResourceSpec` 描述逻辑资源，不含本进程指针、CUDA handle 或 Python 回调。

| 字段组 | 第一版语义 |
| --- | --- |
| `id / kind / scope / owner_key` | 稳定逻辑名；storage、external_handle、graph_exec 等带类型描述；模型/rank/bucket/请求作用域；负责实现的 provider |
| `layout` | storage 才有 bytes、alignment、dtype、shape/stride、设备和分片约束；不为 communicator 伪造字节大小 |
| `alias` | 明确 root、offset、extent；没有声明的重叠不被接受；计划产生的共享槽位也必须显式化 |
| `address_policy` | 生命周期内固定、允许指定间接表重绑定、或无地址要求；“可重绑定”必须由后端能力支持 |
| `restore` | 分开表达存储重建、内容恢复、外部状态重建；例如权重是稳定 storage 加 checkpoint reload，通信是当前进程重建加 peer 表填充 |
| `reuse_policy / capability_key` | 默认不可复用；只有使用关系完整且后端允许时才能规划；关联精确后端/版本/算法能力 |

资源 ID 与物理 slot ID 分开。多个逻辑 scratch 可以在证明安全后映射到同一个 slot；权重、KV 和通信存储第一版继续独占。逻辑资源相同并不意味着不同 rank 应有相同物理地址。

### 使用关系与阶段操作

`ResourceUse` 属于操作或执行阶段，至少包含 `operation_id`、资源/view、字节范围、`read/write/readwrite/discard_write`、输入内容版本、产生内容版本、执行域及完成条件。范围未知时按整个资源冲突处理；`discard_write` 只允许用于证明不读取旧内容的实际覆盖范围。

`OperationSpec` 描述 prepare、plan、capture、replay、copy、reset、close 等动作的依赖和效果。第一版粒度为 wrapper 调用或完整图，不重建逐 kernel 图 IR。覆盖不了的第三方内部操作作为 opaque 边界，禁止跨边界复用或重排。

就绪条件使用 `Requirement(resource_id, facet, generation)`，facet 至少区分地址已绑定、内容已就绪、后端状态已就绪和组通信已就绪。不要把这些条件做成一条线性的枚举状态链：某个地址可以长期有效，内容却每次迭代更新；某个 GPU event 可以已提交，但尚未完成。

第一版在准备阶段生成固定的执行句柄。稳态只携带必要的 epoch、页租约和预编译检查，不逐 token 扫描资源目录、解析 JSON、重建依赖图或取得全局锁。

### 当前进程绑定

`BoundResourceSet` 保存当前 `BindingScope`、provider 的强 owner/lease、storage/view、外部 handle、完成凭据和 generation。`CompletionToken` 绑定设备、context、stream、epoch；同一 event 再次 record 时不得让旧 epoch 获得新语义。跨 rank 资源由通信后端提供组完成契约，本地 event 不自动升级为远端完成。

`ResourcePlan` 保存确定性的 slot assignment、操作依赖、图引用及布局摘要；不包含 live handle。先采用保持原策略的计划，再增加共享槽位规划。归档中的预期虚拟地址布局仍由现有 Foundry 层保存和核验，逻辑 schema 不替代这一机制。

以下是接口形状示意，不是当前可调用 API：

```python
specs, operations = execution.describe_resources(config)
plan = planner.compile(specs, operations, backend_capabilities)
bound = providers.materialize(plan, current_scope)
execution.bind_resources(bound)
graphs.materialize(compatibility, weight_pipeline=weights)
# graph/execute handles 已持有所需 lease 和使用合同。
# 请求路径仍只提交现有 StepPlan / IterationPlan。
```

providers 保留各自的分配与销毁实现。planner 只产生其能力范围内的决策，Runtime adapter 执行计划；第一版不要求 Foundry C++ 理解整个 Python schema。必要的 native owner/event 能力经证据确认不足后再扩展，不能用 Python 的描述替代实际保活。

## 生命周期与必须维持的不变量

| 生命周期 | 表达与约束 |
| --- | --- |
| 逻辑资源 | spec 与 generation；失效后不能再提交使用，重建产生新 generation |
| 内容 | value epoch 与读写关系；消费者结束前不能覆盖，借用输出不能仅靠 storage 保活来保护值 |
| 地址 | graph 引用 lease；图存活期间不得搬移、替换 storage 或解绑其实际依赖 |
| 访问 | CUDA stream 顺序、完成 event、外部/远端使用者；CPU 返回和 Python GC 均不能独立证明访问结束 |
| 驻留 | 第一版 slot 在执行会话期间固定驻留；暂不实现 VMM remap、按步卸载或物理页换入换出 |

第一版依赖现有同步串行执行的资格，不主动减少 barrier 或新增计算通信重叠。后续引入并发时，必须重新证明每个共享 slot 的互斥条件。

关闭顺序固定为：停止新提交 → 等待相关本地及远端访问完成 → 销毁 graph exec/graph → 释放 workspace/模块/通信 lease → provider 释放 backing。失败回滚按反向依赖进行，只处理已成功取得的 lease；异步任务未完成时不得直接释放。运行中 rank 失败沿用整组失败退出，不增加单侧 communicator 恢复。

需要特别保留的约束：

- `InitContract` 的 driver-event-replay 区域仍视为固定有序的 opaque 操作。schema 不擅自重排内部 allocation；新布局必须在 SAVE 与 LOAD 成对重现。
- 权重地址已准备只足以满足经验证的构图条件；真实 replay 必须同时满足权重内容、KV 初始化、当前通信及全组 Ready。
- 共享存储不共享各 wrapper 的 plan 状态。int workspace、page metadata、输出 logits、通信 signal/epoch 和 COW 源页默认独占。
- prefix 内容不进入启动图归档；KV 的 pool 描述可持久化，活跃请求恢复不属于本轮范围。

## 第一个优化切片

### 可证伪假设

对于通用 FlashInfer decode、七个 bucket `1/2/4/8/16/32/64` 且启用 prefill 的原生 TP 配置，若 wrapper 的 float workspace 在各阶段之间不要求保留内容，当前串行执行合同允许在图建立前把它们绑定到共享固定 storage，从而减少非 KV 显存，并在固定显存预算下增加可用 KV 容量或减少重算，而不降低模型正确性和稳态性能。

源码显示 decode 每 bucket 显式申请 128 MiB，prefill 另申请 128 MiB。八份变一份的算术上限是每 rank 减少 896 MiB；只共享七个 decode bucket 的上限是 768 MiB。它们只是显式申请量的候选差额，尚未核实实际 allocator backing、峰值驻留、隐藏资源和 wrapper 的内容要求，不是测量结果。

`native_decode=True` 会跳过这些 decode wrapper，当前 Qwen3 fused 路径因此不适用上述估算。优先用已经具有真实权重资格的 TinyLlama 通用 FlashInfer 路径验证；实施前重新确认具体配置、算法与七 bucket 资格。Qwen3 fused 作为不应被改变的回归配置，第二个实际受益配置另行取得资格。

### 先做有限后端审计

1. 在 h20 读取实际导入的 FlashInfer 包、源码/JIT/二进制身份，和当前 archive 来源一起冻结。网页 `v0.7.4` 源码只提供 API 线索，不能代替服务器安装内容。
2. 核对 float workspace 在 constructor、plan、warmup、capture、run、LOAD 以及 wrapper 切换时的读写；检查是否存在需要跨调用保留的状态、额外 stream、隐藏指针或首次使用初始化。名字里有 workspace 不代表可丢弃内容。
3. 把“所有 bucket 提前 plan 后逐图 warmup/capture”的现行行为纳入审计。若 plan 结果依赖 float 内容，不能仅保证 run 串行就共用；需保持独占或另立重 plan 实验，不能混入本轮。
4. 分别检查 Torch allocator、Foundry VMM 区域与图内部 allocation 的实际驻留。共享的 storage 必须真实降低 backing，不能只减少 Python Tensor 数量。

最小资格只覆盖经审计的后端和参数。若不可证明内容独立，第一版保留专用槽位；不得通过关闭现有算法或改变精度来迁就复用。

### 分两步实施共享

先为七个 decode wrapper 提供同一 rank 内固定的 float workspace，所有 graph 在 capture/SAVE 前绑定它。各 bucket 输入、int workspace、plan 状态和输出继续独立。共享槽位使用已有合法 allocation provider，并在同配置 SAVE/LOAD 中采用完全一致的分配顺序。

通过该步骤后，再让 `PagedChunkAttention` 接受外部 workspace。prefill wrapper 仍在 decode 图存储冻结后创建，只接入早已存在的 arena；不提前执行它的 constructor、plan 或隐式分配。若共享容量需增长，必须在 SAVE 之前决策，不能在加载后扩容或移动 graph 引用的 storage。

第一版共享粒度是完整 float workspace。只有后续证据显示整块方案不足时才考虑 suballocation；不复用通信 buffer、int workspace、KV 页、logits 或 cuBLAS 隐藏 workspace。已有 row collective 借用实验减少了 memcpy，却没有取得启动时间收益，应作为反例保留，见 [ADR-023](../team/decisions.md#adr-023以模型中间值生命周期消除row归约输出clone)。

### 如何证明与项目目标相关

workspace 共享也可能只是一般性的框架内存优化。首先证明同一存储计划在 native 与跨进程 SAVE/LOAD 下都成立，且 LOAD 零 capture、图地址合同和高性能 kernel 保留。再调查原始 SGLang + Foundry 是否确实因生命周期不透明或持久化约束无法保留等价复用。

若没有后一个证据，只能报告“统一资源合同支持了可持久化 workspace 规划及模型资源收益”，不能声称已经拿回某一项 Foundry 兼容性损失。旧基线关闭 Custom AllReduce 是另一条已观察到的约束，不可用来替代 attention workspace 的因果证据。

## 分阶段实施与交付

| 阶段 | 改动范围 | 验收与继续条件 |
| --- | --- | --- |
| P0 资源清单和资格 | 新增有界 inventory/审计入口；复用现有计时与身份记录 | 列出资源、真实 owner、allocation/backing、plan 状态和所有访问阶段；识别至少一组安全且足够大的共享候选，否则停止 workspace 切片 |
| P1 纯 CPU 合同 | 新增 `ember/resource_schema.py`；复用 `StorageSpec`、`BindingScope` 的规则；新增 `ember/resource_plan.py` 的校验和独占计划 | schema 序列化确定；引用/范围/别名/依赖/epoch 错误被拒；同输入计划稳定；不创建 CUDA 对象 |
| P2 等价接入 | 在 `execution_plan.py` 增加 declare/bind 接缝；`graph_manager.py` 使用准备好的资源；`init_contract.py` 提供向新描述的适配；新增薄 `resource_runtime.py` 适配器 | 分配顺序、warmup、graph 和 Ready 时序保持基线；现有 provider 真正消费描述而非维护第二份失配清单；CPU 和模型 SAVE/LOAD 回归通过 |
| P3 单项规划 | `resource_plan.py` 增共享槽位；`execution_plan.py` 与 `prefill_attention.py` 接收外部分配；更新归档身份 | 先 bucket 内、再 decode/prefill 跨组件共享；每步新 SAVE，独立对照和实际显存验收；内容或时间回归则停止相应步骤 |
| P4 模型收益 | 实验 runner 在固定显存预算下调整 KV 容量；保持模型、kernel、调度策略和请求集一致 | 检验并发容量、重算数、吞吐与尾延迟，确认没有用更多同步换取显存；有净收益才进入默认合格路径 |

P2 的 `resource_runtime.py` 只协调 rank 本地绑定、完成凭据和关闭顺序；storage 的范围、alias、lease 校验继续复用 `resource_manifest.py`。若需要“已绑定但内容未完成”，应显式扩展并测试其两阶段接口，不能把现有同步 `initialized=True` 当作异步 ready。旧调用者保留同步接口，历史 pipeline 不改名搬家。

第一版不会实现任意 GPU DAG 调度器。`OperationSpec` 是描述，P2 仍执行现有有序流程；planner 在 P3 只依据这些顺序证明互斥并选择 slot。现有 `GraphManager` 保留图生命周期，KV、通信和权重继续由专用模块实现。

初始工作包以 P0 和 P1 为界。P0 无合格候选时，不为完成 API 而继续扩大实现；P2 必须先证明原策略等价，P3 才能改变资源布局。本轮请求只形成方案，尚未执行这些工作包。

## 归档与迁移

新计划至少记录 `resource_schema_version`、确定性逻辑描述摘要、`resource_plan_version`、storage layout 摘要、后端能力身份和执行串行性合同。描述摘要不包含本地指针、context handle 或临时 generation；本地 BindingScope 在每次启动重新建立。跨 rank 只比较应该相同的公共合同，rank 分片/layout 分开校验。

P1 无归档改动。P2 若只是观测侧清单，明确标记非权威；一旦 schema 参与 LOAD 校验或决定布局，就提升执行/归档身份并新 SAVE。不能给旧归档回填 schema 后宣称已受新合同保护。

P3 的 arena 布局会改变实际分配轨迹，必须成套新 SAVE/LOAD。保留原 `ember.json` 的地址核对和 Runtime 身份约束；schema 校验成功不允许跳过它们。新 schema 失败时清晰报错，不静默 capture、不退回旧布局。开发消融策略由实验入口和冻结源码选择，避免增加永久 CLI 恢复开关。

## 验证和收益判定

### CPU 与合同测试

新增测试只针对真实合同风险：重复 ID、缺失引用、依赖环、alias 越界、范围重叠、读前未初始化、内容尚被消费就覆盖、跨 stream 缺失顺序、旧 epoch/generation/context、graph 仍引用时释放、provider 部分失败和反向回滚。计划测试使用小规模穷举访问序列作独立 oracle，避免仅复制实现断言。

复用并扩展 [resource manifest 测试](../../tests/test_resource_manifest.py)、[恢复流水线测试](../../tests/test_restore_pipeline.py)、[动态调度测试](../../tests/test_dynamic_scheduling.py)、[TP 契约测试](../../tests/test_tp_contract.py)、[decode fastpath 测试](../../tests/test_decode_fastpath.py)及 [batched prefill 测试](../../tests/test_batched_prefill.py)。核对旧恢复顺序和 backend capability 不被放宽。CPU fake event 只检验逻辑，不替代 GPU 完成条件。

### GPU 正确性

使用有效 scheduler 分配，仅用 GPU4–7；作业结束清理本任务并释放 claim，保留 reserve。冻结模型、依赖、源码、Runtime、archive 和 JIT 身份，沿用 h20 `/home/kanascale/Ember`。

先验 TinyLlama TP4 全 bucket eager/native/SAVE/LOAD；同配置 SAVE/LOAD logits 与 token 按原逐位一致要求。共享存储本身不改变计算，原策略与共享策略也应逐位一致；不以 BF16 容差掩盖内存覆盖。既有独立 FP32 数值门槛继续保留。

覆盖 bucket 交替、所有 bucket plan 后 warmup/capture、prefill/decode 交替、冷/热 prefix、COW、C16 压力与重算、非采样 rank、诊断路径、关闭时有未完成访问等。审计阶段可在合法失效窗口填充 scratch 特征值来发现跨调用内容依赖；正式性能测量移除审计操作。保持 LOAD capture=0，完整 rank 归档和全组 Ready。

### 三组消融与模型实验

| 组 | 策略 | 要回答的问题 |
| --- | --- | --- |
| A | 当前冻结实现 | 原始模型和资源表现 |
| B | 新 schema 加原有独占存储和时序 | 抽象自身是否引入开销或行为变化 |
| C | 新 schema 加唯一一项共享槽位策略 | 规划是否减少真实 backing，并保留正确性和性能 |

A/B/C 均先固定相同 KV 容量、batch、请求集和缓存状态。先比较 B−A，再比较 C−B；C 的两个子步骤分别测量，不能一次加入其他 kernel、同步或调度优化。容量实验另设 C 在相同总显存预算下增加 KV，是后续独立变量，不与第一轮时间差混算。

记录每 rank 的非 KV live/reserved/峰值显存和 provider 分配量、Foundry 区域实际 backing、host pinned memory、KV 容量及重算数。不要将 Torch allocator 的 allocated/reserved 与 driver/VMM 数据相加重复计数；报告测量定义及彼此覆盖关系。容量按最紧张 rank 判断，不把四 rank 求和当模型可用容量。

时间在 h20 脚本用单调时钟记录 Popen→全组 Ready、首请求完成、TTFT、TPOT、吞吐和 p95 延迟；GPU 阶段明确 stream/event 或同步边界。使用预先固定顺序的交错 A/B/C 重复轮次，建议至少五个完整轮次，并报告各轮和中位数；尾延迟需要足够的请求样本。缓存和 JIT 条件一致，不挑最好一轮，也不把局部图耗时改善当端到端收益。

建议预注册继续门槛：正确性全部通过；B 对 A 的吞吐/TPOT 变化在预设 3% 容忍带内，否则先定位抽象成本；C 在同 KV 配置减少至少一个 128 MiB 槽位的实际非 KV backing，并无超出容忍带的性能回退。3% 是待实验前冻结的工程门槛，不是统计显著性承诺；噪声过大时结论为不确定。进入默认路径还需固定预算下可用 KV、重算、可承载负载或延迟至少一项有可解释改善。只有显存下降则记录为资源收益。

任一正确性失败即停止性能结论；同一假设连续两次失败且没有新信息，停止该切片。若当前负载没有内存压力，不能为了得到吞吐增益反复调参；保留资源结果，并判断是否值得验证一个预先定义的压力场景。

## 后续扩展的条件

| 方向 | 可以复用的基础 | 启动条件 |
| --- | --- | --- |
| 资源感知 admission | 每个执行变体的 slot 需求、KV 页租约、共享冲突 | P4 已显示容量/重算瓶颈，先输出紧凑需求摘要，再改调度策略 |
| 通信输出借用与副本消除 | 内容 epoch、最后消费者、远端完成合同 | 重新证明实际模型瓶颈；ADR-023 的无时间收益不能被节点数量改善覆盖 |
| 编译与 autotune 状态 | 外部状态 spec、后端能力和恢复策略 | 找到明确因持久化被禁用或重复的优化，单独验证可恢复性与净收益 |
| 初始化和恢复重排 | 地址/内容/模块/组就绪依赖 | 用户恢复该研究后再做；既有 InitPlan/权重流水线结果不能计为新 schema 的收益 |
| VMM 物理驻留管理 | 地址 lease、访问完成与 slot 计划 | 静态复用已不足且有实际压力，能够量化映射、peer 和同步代价后再设计 |
| 跨 rank 模板 | 逻辑资源和当前 rank binding 分离 | 用户明确恢复原路径，并沿用非代表 rank 免完整 capture/归档及端到端门槛 |

## 外部机制参考

- [MLIR Bufferization](https://mlir.llvm.org/docs/Bufferization/)：通过操作接口暴露读写与别名信息，先分析再决定复用。借鉴其语义和分析/执行分离，不把 Ember 阶段描述等同于完整 SSA 编译器，也不在第一版引入编译器依赖。
- [CUDA Graphs 的资源管理说明](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)：隐藏的非固定指针和资源管理会影响图兼容性；显式资源与 graph 所持有的引用值得借鉴。CUDA user object 本身不解决跨进程 SAVE/LOAD。
- [CUDA Stream Ordered Memory Allocator](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html)：释放必须位于所有访问之后，跨 stream 需相应依赖。这支持完成凭据的设计，不意味着要替换现有 Foundry allocator。
- [FlashInfer decode 源码](https://raw.githubusercontent.com/flashinfer-ai/flashinfer/v0.7.4/flashinfer/decode.py)与 [prefill 源码](https://raw.githubusercontent.com/flashinfer-ai/flashinfer/v0.7.4/flashinfer/prefill.py)：wrapper 接收外部 float workspace，并另有内部状态。API 可注入 buffer 不等于多个 wrapper 共享已安全；最终审计以服务器实际版本为准。
