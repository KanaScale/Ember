# 历史跨 rank 模板与绑定契约

本页保存已暂停研究路径的接口约束，不代表当前原生 TP 引擎使用这些恢复机制。当前接口见[模块契约](interfaces.md)，暂停状态见[当前状态](status.md)。恢复该研究前须重新核对源码、后端及资格。

## 已有接口

| 边界 | 入口 | 输入 / 输出及责任 |
| --- | --- | --- |
| 请求 → 执行 | [Engine](../../ember/legacy/engine.py)、[Scheduler](../../ember/scheduling/scheduler.py) | Scheduler 生成 StepPlan，Engine 驱动执行及完成请求；调度策略不下沉到模板绑定器 |
| 计划 → 图执行 | [GraphManager.materialize(compatibility)](../../ember/graphs/graph_manager.py)、`execute(plan, *, use_graph)` | 物化/恢复图；execute 消费 StepPlan 并返回 request 到 token 的映射。每步动态元数据必须按实际路径填入/plan，静态地址一致不代表资源已初始化 |
| 显式模板 → rank 图 | [bind(template, binding)](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/graph_template.py) | GraphTemplate + RankBinding → BoundGraph；检查 ABI、兼容身份、资源范围/归属及 variant。`DistributedGraphPlan.validate_ready(graphs)` 检查各 rank 集合一致性；不是通信 barrier 或完整运行时生命周期管理器 |
| 算子配方 → 本地资源 | [GemmCall / CopyCall / OperatorCall.resolve](../../ember/bindings/gemm_calls.py) | 输入 resources、rank、generation，验证 call view dtype、owner、generation、strided extent；旧资源字典不提供完整 storage dtype/layout 校验。配方来自调用语义，不从疑似地址字节猜 ABI |
| 当前参数 → 直接模板 | [gemm_binding](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/gemm_binding.py)、[direct_template](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/direct_template.py)、[reader](../../experiments/direct_template_reader.inc) | 参数生成/检查后写入 rank binding；共享结构 `.ets`、rank 参数 `.erb`、描述 `.ert` 由当前实现读取，不能重新展开完整旧归档冒充直接消费 |
| 框架 → Foundry | [persistence](../../ember/graphs/persistence.py)、[通信契约](../experiments/sglang-communication-resource-contract.md) | 确保 hook 初始化顺序、运行时身份、SAVE/LOAD、通信资源与 restore 注册；成熟框架 fork/overlay 的适配不等于单卡 Engine 已支持 TP |

## 2026-11-30 新增 CPU provider 契约

详见 [契约及实现边界](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s0-s1-cpu-binding/contracts.md) 和 [整合验收](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s0-s1-cpu-binding/integration-result.md)。以下已实现并通过 CPU 验证，未接通完整模型或 Foundry/CUDA 后端，旧默认执行路径保持不变。

| 接口 | 责任 / 拒绝行为 |
| --- | --- |
| `BindingScope`，[binding_identity](../../ember/bindings/binding_identity.py) | 当前 rank/world_size/group/generation/device/context/compatibility；资源重建产生新代次，不以 PID 代替 |
| `ResourceCatalog.materialize/resolve/close`，[resource_manifest](../../ember/resources/resource_manifest.py) | 声明 storage/alias，注入 allocate/initialize/release；初始化成功后原子发布；typed view 范围/别名/写入重叠检查；失败释放可重试 |
| `KernelRegistry.load/register/resolve/close`，[kernel_registry](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/kernel_registry.py) | 当前函数与模块 lease；核对 rank variant、ABI、compiler、属性、scope；真实 loader 提供身份，目录不独立证明 CUDA handle 有效 |
| `identify_current_binary`，[foundry_binary_identity](../../ember/bindings/foundry_binary_identity.py) | 对同一当前 binary 字节核对 SHA256 与固定 Foundry hook 使用的 CRC64/XZ；只提供可检查身份，不执行 CUDA module 加载或 symbol/ABI 验证 |
| `CollectiveBinding.prepare/pack/close`，[collective_binding](../../ember/bindings/collective_binding.py) | 固定 BF16 TP4 push/pull ABI；从当前 TensorView 生成注册输入，经 registrar 验证全 peer 回执后打包；pull 首版要求新表，错误/取消保留待撤销状态 |
| `ProgramTemplate` / `bind_program`，[binding_pipeline](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/binding_pipeline.py) | CPU 公共配方格式；消费上述 provider，构造计算、通信、内存、事件和输出计划；参数不从旧 rank binding 透传 |
| `LocalMaterialization` / `require_group_ready` | 注入 backend 的创建/销毁事务；全组比较模板、资源代次、完整 collective 配方与 mode；CPU Ready 不能冒充 CUDA Ready；网络超时/abort 不在本接口内 |
| `validate_sources`，[binding_provenance](../../ember/bindings/binding_provenance.py) | 验证声明的来源 DAG 与模板 identity；不是系统调用/capture 监控，不认证 provider 声明 |

provider 的成功返回是初始化/注册/加载回执，真实 GPU 状态由对应后端负责。release/rollback/destroy 在失败后必须支持安全重试；调用方在销毁 graph 和最后 GPU 使用完成前不能关闭模块/内存/通信 lease。`close(drained=True)` 是调用方的同步确认，不会自动同步 CUDA。初版目录拒绝原地重物化，重建需新目录与 generation。

`ember-cpu-binding-program` v1 与 `.ert` v1/v2 是不同协议。新 CPU 序列化不声明与 Foundry 的 allocator_events、generators、output JSON 等完整 ABI 等价，不能送进当前 C++ reader。

## S1 单图当前来源切片（CPU 已审查，真实后端未接）

| 接口 | 输入、责任与限制 |
| --- | --- |
| `CurrentTensorResources`，[current_tensor_resources](../../ember/bindings/current_tensor_resources.py) | 从当前 model/pool accessor 读取 tensor 与 storage token、基址、容量、offset、shape/stride/dtype/device；显式根与 alias 交给 `ResourceCatalog`。公开的 guarded `.catalog` 在裸 `resource/resolve` 也重查换代，适合现有 `bind_program` 的目录接缝；调用方须在资源真正稳定时初始化、持有至 graph drain，并在重建时换 generation。未覆盖 activation、attention plan、VMM 或 GPU 初始化。全量重查每次查询的成本待优化和同机量测 |
| `read_representative_graph(path, representative_rank=...)`，[representative_graph_source](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/representative_graph_source.py) | 只读取显式指定的代表 `.cugraph` v2，检查完整属性、节点、section、DAG/PDL，输出无 rank-local 捕获绑定值的公共结构及缺项清单。已在 h20 只读 CPU 解析代表 rank 的四张真实图；未覆盖全部 64 图或生成 Foundry 可执行图 |
| `GroupRegistration`，[group_registration](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/group_registration.py) | 四 rank 当前资源和新表的 CPU 预检、当前 pending 行、显式回执和整组 Ready/abort；不调用 native registrar、transport/barrier、rollback 或 communicator close。原生失败后整组废弃并由真实后端清理；不能把声明式 receipt 当 device 表观测 |

固定 Foundry `hook.cpp` 对当前 binary 字节使用 CRC64/XZ，以 `(crc64, symbol)` 查 module；当前 SHA256 与 CRC64 的同源校验工具已实现，但真实 module loader 仍需证明 symbol/ABI/function handle 和租约。S1 具体契约、失效策略和证据见 [S1 任务](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-real-providers/s1-contract.md)与[独立审查](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-real-providers/reviewer-report.md)。

`Graph63FrameworkResources.require_live(scope)` 把受外部 pin 守护的目录作为 Runtime 可持有的 owner 协议暴露。[rank 本地准备入口](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/graph63_rank_preparation.py)从当前 Framework tensor 构造目录及固定 logits output，再调用 `CurrentV2SingleGraph.produce()` 校验完整当前节点、函数、事件、generator、allocator 与独立 output schema；成功返回同时持有资源与 11 sections 的 `PreparedGraph63Rank`，失败关闭本入口取得的 tensor lease。通用 `CurrentTensorResources` 不宣称具备真实排他 pin。[四 rank CPU 合成接缝](../experiments/2026-11-30-four-rank-current-parameters-cpu.md)已改为调用这个入口；它仍要求调用方提供真实 Framework pin 和各当前 provider，不能证明真实 graph 63 的 attention、通信或 native Ready。

本轮新增 [首次 plan 一次性 owner](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/graph63_first_plan_owner.py)：在调用方提供同步无请求/无结构性写入门禁的前提下，固定 fork 可通过 `ModelRunner.prepare_graph63_first_plan(binding_scope=..., no_active_work=...)` 调用已有 first-plan/fast-replan probe，返回 `graph_ready=False` 诊断且 lease 可被 `Graph63FrameworkResources` 消费。它不在正常 startup 自动执行，现有 mutator 未全部接入同一前置 gate，不能作为 graph/replay 全生命周期 pin。[CUDA module provider](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/cuda_module_provider.py)把当前 binary 的本 rank SHA256/context/device/symbol 与 `KernelRegistry` 接通；当前编译器 bytes 来源和 Foundry 独立 registrar 仍缺。[push 当前资源](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/graph63_push_resources.py)消费固定 fork 在零化、同步和 peer barrier 后记录的 symmetric workspace 回执及当前 phase，再交给既有四 rank `PushGroupReady`；真实 peer 可见性和全组设备 Ready 仍待 GPU 验证。具体版本、改动与证据见[实现记录](../experiments/2026-11-30-explicit-rank-preparation-implementation.md)。

首个代表图 oracle 和 h20 合格 `foundry-operator-runtime-20261130b` 使用 `.cugraph` v2；构建身份（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-foundry-v2-build.json`）核对了同目录 header 的版本与 so SHA256。本地较新的 `foundry-main-fixed` 是 v3 only（generator 记录为 48 字节）；不得把 v2 结构源直接交给 v3 reader。目标构建变更须单独迁移格式与验收。

## graph 63 push-only gate 与严格 v2 单图入口

`PushGroupReady` [CPU 实现](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/push_group_ready.py)针对固定 BF16 TP4 graph 63 的 129 次 push，要求四 rank 相同 group/generation/compatibility、完整当前 recipe/prepared call/pack、空 pull table、live communicator/catalog、workspace/epoch 回执及四份 graph build 回执，才发布一次性 Ready。初始 `cpu-test`/`cuda` mode 与 template identity 冻结；任何阶段配方、owner、epoch 声明或 graph 回执失效应 abort。`close` 只接收调用者 drain/销毁图/关闭 communicator 声明，不执行 CUDA 清理。22 项相关 CPU 测试及 [独立修复审查](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-graph63-live-bridge/reviewer-report.md)通过；真实 provider 回执、跨进程 transport/barrier、native graph/exec 与 peer 可见性**尚未接入**，CPU 构造 `cuda` 回执不证明设备就绪。

[ADR-006](decisions.md)确定首个候选固定合格 Foundry v2：代表图只供公共 DAG/PDL/属性；各 rank 当前函数、参数、事件、output、generator、allocator/VMM 与 owner 逐字段生成严格 11-section 单图内存视图。[受限 CPU producer](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/current_v2_sections.py)已可为合成 kernel+event 图生成并回读 11 sections，真实 graph 63 缺当前逐节点 provider 时拒绝；它拒绝 peer 参数、非空 allocator events 与其他未限定类型。[Framework 来源适配器](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/graph63_framework_resources.py)消费显式已准备的模型/池/buffers 与外部真实 pin，output 固定 `[1,151936]`；[rank 准备入口](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/graph63_rank_preparation.py)现已接好这一 output 及独立 schema 校验，但调用方尚需真正准备 attention、当前函数、通信和其他元数据。见 [独立审查](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-graph63-current-producer/reviewer-report.md)，该审查早于本次入口改动。新的 native 入口仍须绕开 `start_graph_builds_impl(json_paths)` 的 `.ert`/`.cugraph` 查找和 JSON fallback，在可能 `abort()` 的旧 hook 前 fail closed。实际 callback `from_blob` 借用 output 内存，LOAD 只读 7 字段；producer 校验 `numel/element_size` 与 storage extent，但真实 owner 必须在 Python tensor 使用期间保持有效。**native 入口尚未实现。**

[合格 v2 原生入口设计审查](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-v2-native-entry/reviewer-report.md)进一步要求：无路径 Python 调用点与拥有者持有的 section directory/views/逐节点当前 hash，native 从 11 sections 重算结构/PDL；同步首版在同一 OS 线程绑定 TLS VMM region、current device/context 与非空 graph pool owner，safe function lookup 不得进入旧 `abort()`；generator 在 finish 延后注册，空 allocator 事件跳过旧 replay，graph/exec/event 与借出 output 分别管理生命周期。函数属性高水位是不可回滚的进程级副作用。此合同尚未落地。graph 63 的 129 次 push 不需 pull 式 graph-input table 行，但需要当前 symmetric push workspace/peer slab/epoch 和全组 Ready 回执。

[ADR-007](decisions.md)补充真实 owner 合同：Framework 在 TP 全组一致写前决议后以不可复用 group generation/rank nonce 持有排他 lease，所有结构性 mutation、checkpoint 裸权重 callback 的实际调用和 teardown 在副作用前受同一 gate；C++ 持 native 强 lease 至实际 replay stream 全部完成并 graph/exec/event 销毁。output backing 借用到 Python tensor 最后引用，值可能被共享 logits 下一请求覆盖，需消费/复制策略。现有 `Graph63FrameworkResources.pin` 是消费口，不是 manager 实现；`PushGroupReady.current_packed` 的全组重查成本亦未因设计消失。见[独立审查](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-graph63-owner-pin/reviewer-report.md)。

`ValidatedCurrentV2Graph` 的 [CPU host 预检/句柄原型](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/current_v2_native_host_preflight.h)只验证 v2 内存格式/局部 DAG/逐节点 hash 自洽，尚未认证当前 module、公共结构 SHA 或 CUDA 资源。首审发现的先验证再复制 TOCTOU、symbol 起点和重复边误接受已修复；随后收起公开可变 `.file`，两工厂只返回私有、move-only 句柄，11 项 MinGW CPU 测试与[句柄独立审查](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-v2-opaque-handle/reviewer-report.md)通过。跨语言输入在复制期间仍必须由调用方强 pin 且不可并发写，之后只验证/发布私有 owner 副本；后续 native builder 的形参必须只接该 validated handle，不再开放泛用 mutable `BinaryGraphFile`。此原型不能直接接旧有 `abort()` 的函数查询或 allocator replay。

[合格 v2 当前函数合同](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-v2-safe-function-contract/reviewer-report.md)经只读独立复核：普通 CUDA driver load 即使不跳过 fatbin 处理，也只登记 metadata/handle→hash，旧 `binary_hash_to_handles` 的写点是归档 loader；LOAD 默认还跳过处理。新严格入口需要从当前 binary bytes/handle/symbol/ABI 建独立 registrar，强 module lease 与登记、checked 查询、close/unload 处于同一排他域，拒绝 CRC64 相同但 SHA/context/epoch 不同的替换。全图函数须在任何属性/图副作用前预解析；严格 binary prepare/prewarm 不能再调用缺项即 `abort()` 的旧查询。以上仍是设计合同，未实现、编译或 GPU 验证。

[首次 FlashInfer plan 的 Framework 合同](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-first-plan-framework-contract/framework-report.md)只覆盖固定 0.7.4 和 graph 63 batch1：当前 runner 播种并独占共享输入、有效 padding row0、首次 workspace 零初始化回执、真实 owner lease，在实际 `torch.cuda.graph` 外沿 graph stream/context 调 `init_forward_metadata_out_graph(...,in_capture=True)`；每 wrapper 首次 plan 与 fast replan 必须在同一排他 `ForwardContext`/stream/owner 内完成，外层 context 退出后确认 pending 注册仍为空，再记录最终完成事件、核 storage 并发布候选 `AttentionPlanReceipt`。首次 plan 异常可能留下 FlashInfer 模块全局 indptr override，必须用 `finally` 清理或废弃 worker，不能直接 eager fallback。[独立审查](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-first-plan-framework-contract/reviewer-report.md)指出上述两项 P1 和 workspace 零化/退出副作用两项 P2。外层 `graph_capture` 不是实际 CUDA 图捕获；现有 static marker/wrapper 非空均不构成回执。CPU 候选和 GPU 设备行为未验，正常 startup 暂不调用。

固定 fork 的 [opt-in 静态准备](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-graph63-capture-free-prep/integration-result.md)可在 `DecodeCudaGraphRunner` 构造末尾跳过完整 `capture()`，只发布 `graph63_static_prepared` 和构造时 owner 身份快照；未捕获对象拒绝普通 replay。[正常 startup 接线](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-graph63-startup-smoke-entry/reviewer-report.md)现以显式实验开关先建 EagerRunner 并 warmup，再构造独立静态 owner，返回 `GraphCapture.runner=None` 使普通 decode 走 eager；默认路径仍完整 capture。固定 Qwen3 BF16 TP4、精确 1..64 bucket 与基础 model/KV/req/output、FlashInfer graph state buffer 有 CPU gate。逐 rank marker 的计数仅涵盖 decode `capture()` Python 入口，通信 workspace 实际状态、真实 plan、任何额外 forward 和排他 owner pin 均未验；此标志不等于图或模型输出可用。

[push pack CPU 接线](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-graph63-push-producer/integration-result.md)提供 `PushGroupReady.current_scope/current_packed` 与 `CurrentPushNode`：后一者仅用 gate 当前 80B pack 写入 v2 per-param section，且需独立 node↔call spec、同 scope、固定 push symbol/ABI、正确 DAG 顺序；普通 kernel 冒用 push symbol 或 peer 字段拒绝。`CurrentV2SingleGraph.required_output_view` 必须独立传入，并与 CurrentOutput 的全部 view 字段一致；真实 graph 63 应由 Framework 的 `output_view(scope)` 提供而非从旧归档或 output 自身复制。真实 129 node 语义映射、native lease/Ready 仍缺；CPU gate 每次取 pack 全组重查，已有本地 fake 单次成本线索但无模型墙钟结论。

2026-12-01 固定图诊断补充：[`DistributedPushReady`](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/graph63_distributed_push.py)在无请求的独占 TP4 worker 内由各 rank 保持当前 `CollectiveBinding`/communicator/workspace，四进程只交换公共配方与代次摘要，并在 `current_packed` 时重取本地 80B 包。`CurrentV2SingleGraph` 接受该 gate 生产本 rank 的 129 个 push；[`graph63_current_full_graph`](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/graph63_current_full_graph.py)拼合当前 965 个 compute handle、一个 event、当前 output/allocator，生成 11-section v2 单图，隔离 Foundry native 入口已在固定 graph 63 四 rank build/replay 且与 eager 输出一致。此 gate 只适用于一次性诊断，不提供正常 serving 的结构性 mutation 排他、跨 stream drain 或可重入注册；不能把它当作 ADR-007 的通用 owner pin。[版本与原始证据](../experiments/2026-12-01-graph63-current-native.md)。本段之前的“仍缺”是 11 月 30 日 CPU 阶段事实。

## 所有实现必须遵守的资源边界

graph 63 新增的 [`offline_source_matrix` / `bind_trace`](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/graph63_missing_calls.py) 仅是代表图取证接口：前者将旧 705-node trace 的 390 个缺口按 node ID、家族与当前来源责任枚举；后者须先经 [`build_graph63_missing_recipes.py`](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/build_graph63_missing_recipes.py) 的新旧图边/PDL、函数、launch 与 ABI 比对，再接受代表 rank 0 的现场调用作用域。输出 `semantic_source_recipe_only` 不能送入 native builder，也不允许充当目标 rank 参数。push 的 80B pack 可走 `PushGroupReady.current_packed(rank, sequence, call_id)`；其余 ABI 槽必须由当前 binary 对应的 decoder 和当前 Framework provider 补齐。详见[实验记录](../experiments/2026-11-30-graph63-missing-call-recipes.md)。

新增 [`build_current_parameter_block`](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/graph63_current_parameters.py) 消费**现场**语义配方、当前 rank 资源目录/函数目录与 `CurrentCompiledCall`（同 scope、binary、完整 typed ABI/标量、owner lease）；对 embedding、all-gather、softcap 的固定源码指针槽，以及固定 FlashInfer 0.7.4 的 RMSNorm/fused RMSNorm 完整 CuTe 描述符、权重、行数与 epsilon，从当前资源/标量生成字节，校验固定源码 hash 声明、尺寸、ABI hash、binary 身份及 lease。其他槽强制由当前编译器提供。返回 `CurrentParameterBlock` 和可交给 `CurrentV2SingleGraph` 的 `CurrentKernelNode`；使用前 `require_live()` 重新核当前资源与函数。push/event 仍用专属 provider。此入口的[CPU 验证](../experiments/2026-11-30-graph63-current-parameter-generator.md)不代表真实模型当前 compiler/activation/attention provider 已接入。

固定 graph 63 attention 另有 [`CurrentGraph63AttentionPacket`](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/graph63_attention_packet.py)：从当前 Framework 首次 plan、KV、workspace、alibi 和已映射公共 activation 偏移生成 384B；使用前重验 owner 并用同一固定 packer 重建字节。[`CurrentAttentionNode`](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/current_v2_sections.py) 仅在当前函数 registry 的 binary、launch 与固定 FA2 paged-prefill ABI 均吻合时，将该包作为一个参数 section 写入内存单图产物，之后由 section owner 复核。此新增分支只有 CPU 合成图测试；四 rank GPU [当前参数准备回执](../experiments/2026-11-30-graph63-live-owner-probe.md)发生在该分支加入前。当前 JIT 函数 registrar 与完整 native 图仍缺。

- Framework / 算子适配器声明资源名称、形状、dtype、layout/stride、读写与别名关系；当前进程持有模型权重、KV、workspace、plan、communicator 等实际资源。
- Runtime 验证资源范围、owner/generation、ABI、内核身份及执行属性。模板共享的是结构/语义，进程地址、句柄、rank-local workspace 和 epoch 需按当前进程绑定。
- Integration 协调跨 rank 的初始化、通信顺序和资源注册。GPU 使用结束前不能释放绑定资源；错误路径负责撤销本次注册/句柄。生命周期完整性必须由后端和框架保证，Python 模板校验不自动提供这一能力。
- 未知 ABI、缺失字段、过期资源、错误 rank、不同内核变体或不支持的图属性明确拒绝；不能静默保留旧指针、丢弃属性或按不保证的节点枚举顺序猜测。
- `.ert` 格式 2 的 rank-local memset 与单卡 Ember 持久化归档的格式版本是不同协议；不能因为数字相同而混用。格式变动需同步 Python/C++ reader、版本拒绝逻辑和相关 CPU 检查。

## 待实现契约，不能当作现成功能

真实模型/VMM 资源 provider、attention 全调用与 plan、当前 CUDA 编译/函数 loader、原生 IPC/VMM registrar、完整算子/优化状态、Foundry 可执行生产器与事件后端仍需实现/接入及模型验证。上方 CPU 机制不代表这些真实后端已完成。Framework 提供语义，Runtime 定义绑定/校验，Integration 负责恢复时序。

S1 的收窄实现契约见 [当前资源与单图接缝](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-real-providers/s1-contract.md)，其审计明确代表二进制结构与目标 rank 当前绑定值的分界，以及原生通信缺少逐事务撤销 API 时的整组失败策略。CPU 结构读取和身份校验即使通过，也不等于可执行的 `.ert`/CUDA graph。

接口提案至少写明：调用时序、输入输出、资源所有者/生命周期、同步边界、错误行为、兼容策略、测试和迁移调用方。改变这些边界写 ADR；仅函数内部重构不强制新增 ADR。

## 2026-12-01 多图 CPU 扩展边界

[`CurrentV2GraphSet`](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/current_v2_graph_set.py) 接收同一 `BindingScope`、已经物化的 `ResourceCatalog`、已注册的 `KernelRegistry` 和显式 batch 集合；每个 `CurrentBucketGraph` 必须持有自己的结构、当前 kernel 参数、attention plan、通信、event、output 和 allocator provider。入口检查所有 batch 齐全、拓扑 key 唯一且 catalog/registry 为同一对象后才生产多个 11-section 图；它不执行 VMM 映射、CUDA native build 或模型 replay，也未证明该共享方式有启动收益。当前函数注册辅助入口增加 `graph_index` 命名空间，使不同图的相同 node ID 不撞 registry key。

[`CurrentMemsetNode`](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/current_v2_sections.py) 为 v2 kind 1 提供当前 rank 存储名称、偏移、element size、宽高、pitch、value、scope 与 owner；producer 检查目标范围/对齐/几何，并在 section owner 使用前重查来源。batch 8 的[合格来源适配器](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/graph8_current_memsets.py)只从经四 rank 核对的代表相对 VMM 偏移取得节点位置和几何，调用当前 rank `arena.resolve()` 取得地址；调用者须把返回的 `StorageSpec` 与地址加入共享 catalog 并持有 arena/owner 到图 drain。其他 shape 的 memset 不自动套用该固定来源。pull symbol 当前被显式拒绝，直到独立的当前 peer table 注册、104B 参数与四 rank Ready provider 接入；普通捕获参数不能绕过此门禁。见[实施与取证](../experiments/2026-12-01-all-graph-call-trace.md)。


## 2026-12-02 当前多图绑定接缝

- `CurrentRegisteredPullNode` 是当前局部调用生成的104B pull参数节点；Runtime生产时要求与当前模板和 `registration_owner.require_registered_pull(scope, template, node_id, blob)` 对应。普通未注册的pull符号仍拒绝。owner持有当前communicator/workspace/peer表、局部capture与借用tensor；注册区间可追加，禁止表owner替换或已用区间缩短。该接缝只在无请求的disposable启动窗口验证。
- 多图可共用同rank的权重、VMM activation arena、KernelRegistry及通信对象；每图的当前调用参数、plan、函数key和pull表行区间仍按图隔离。push资源不依赖pull行；`allow_registered_pull=True` 仅在当前多图路径允许已注册pull表存在，不把其行解释成push参数。
- `current_graph_sources.py` 的opt-in合格manifest固定为 `92a1a3af17b70d3a7431ef8ddec5e6efe2bf0f66cc8d36cba59a85ae70a940c6`。代表结构/调用语义/相对偏移通过逐文件SHA验证；实际指针、参数、函数、模块和通信表来自当前rank。manifest不是目标rank的可执行图。
- FlashInfer的out-of-graph replan与eager使用的 `forward_metadata` 选择是不同动作；切图后验证eager须显式选择对应cached wrapper。`in_capture=True` 在这里调用metadata准备接口，不执行完整模型capture；完整capture入口计数仍必须为0。
- 已验证：batch2/8/39/64各自独立启动全图输出；batch64/39同一启动共用准备、同时持有与交替replay。五图混合与全64图以最新实验回执为准，尚不能外推正常serving或性能收益。


### 2026-12-02 多图正常请求接缝

`graph_multi_current_serving.py` 在共享准备/逐图输出通过后发布已持有的native图集合；Framework的static.load_batch仍更新当前请求、KV和attention元数据，exact batch选择对应图，输出取公共logits storage前bs行。当前804bff74 Runtime只使用实际存在的replay接口，owner检查在桥接层，不能套用旧ad71版本的replay_fast/set_replay_guard。独占worker动态模型更新限制沿用owner manager，整个图集合、各shape plan及通信注册区间保留。

全64图已通过四rank逐图logits、最终边界切换及308请求/18,100token的正常服务，完整capture=0。请求覆盖38/39/64，其他shape的证据为固定输入单步输出与所选边界切换。跳过重复section扫描为显式实验选项，结构与native参数校验仍保留；全检查旧候选也通过全部图输出。CRC64查表+不可变内容缓存已在全64图及请求中验证，仅复用内容身份结果，不能作为当前CUDA module/function或owner存活凭证。

### 显式准备阶段（2026-12-02）

`owner_validation_batch()` 仅在同步、无模型更新的准备阶段合并共同capture owner检查，键包含validator、owner身份和scope；成功后才缓存，逐节点参数检查保留，阶段退出必清空。嵌套阶段共享当前字典，默认调用仍完整检查；下一图重新验证，不复用成replay安全凭证。

`allocation_preparation_batch(runtime)` 将同线程嵌套的allocation_region_suspended合并：阶段前停止VMM分配，所有当前局部调用、参数构建及native图仍由强owner持有；最后执行一次原有GC/empty_cache并恢复VMM，随后才发布服务。其他线程仍走原context。已验证一次跨64图的区外阶段及阶段结束后的切换/正常请求；该约定只针对独占disposable启动，不支持准备时并发模型变更。异常由整worker退出清理，不宣称可原地恢复部分成功状态。

性能实验可显式设置 `EMBER_CURRENT_DEFER_OUTPUT_VALIDATION=1`，生产图后跳过启动诊断replay/eager，记录built-output-deferred并在服务请求验输出；该标记不能被解释为本次逐图logits验证成功。同入口性能桥只服务batch1，但持有全部64图；需要分别报告图覆盖与请求覆盖。

### 稳定描述准备与当前push函数（2026-12-02）

`binding_identity` 与 `kernel_registry` 只按完整不可变字段值复用scope/variant的语法校验，缓存有界；新generation、ABI或symbol必有不同键，失败结果不入缓存。该缓存不持有CUDA句柄，不缓存owner存活、参数或通信注册。算子来源覆盖检查返回已经解析的调用对象，绑定消费同一份对象，不再次反序列化；原有身份和节点覆盖检查保留。`MappedRangeIndex` 是合并相邻区间后的不可变地址范围索引；arena每次resolve仍检查当前lease。

opt-in `EMBER_CURRENT_CAPTURED_PUSH_FUNCTION=1` 让Framework每rank通过当前comm的一次局部push调用取得实际函数，强持有局部CUDA graph、tensor、comm workspace。当前函数owner按准备阶段验证，跨图复用；每图129个push节点的参数仍来自该图的DistributedPushReady，不复用局部调用的参数。局部capture不允许新增pull行；workspace换代或ABI/属性改变拒绝。六边界、全64图逐图logits、切换及308请求已通过；此实现仍限固定独占worker，未泛化为任意module卸载/动态换权重支持。

### 当前调用批量绑定（2026-12-02）

`CurrentCaptureBatch` 持有当前局部调用的capture owner和节点记录；`produce_batch_current` 一次消费各类记录，校验节点覆盖、当前binary身份、launch/ABI、通信注册与本rank资源，生成原有v2的不可变参数字节和当前函数表。省去每节点KernelVariant/Requirement/注册表查找的往返。native ABI和804bff74二进制保持不变，原始captures、comm/gate、output、allocator随图存活。push用完整当前packet tuple，顺序由一次DAG遍历核验；pull仍要求当前注册区间。

`current_binary_catalog(scope)` 仅在同步、无module卸载/重载的独占准备阶段共享模块image；key含ops对象、当前模块handle及library类型，来源必须为当前capture，保留来源graph，退出不跨阶段复用handle映射。内容SHA/CRC可按不可变bytes有界复用。不是当前CUDA函数或模块生命周期的替代凭证。

合格配方字节先核对固定manifest的文件SHA，再解析几何/ABI与当前资源；不重复序列化每个call验证嵌套hash。非合格来源默认仍逐call核身份。结构摘要仅在每图禁止mutation阶段复用；细粒度view/extent/call验证缓存因无收益已撤回。动态资源边界和generation不由静态摘要缓存替代。

上述组合已通过四rank全部64图逐图logits、切换与308请求；纯性能结果见[批量绑定实验](../experiments/2026-12-02-batch-current-binding.md)。适用范围仍为当前固定模型独占worker，异常整组退出；未验证任意并发module变更或热换权重。

### 当前后端执行描述（2026-12-03，实验分支）

`LaunchDescriptor`接收后端实际dispatch导出的当前函数身份、几何、标量ABI字节与资源槽角色。Framework只绑定当前资源地址，不能从旧archive填充标量或指针；当前ABI跨度由native查询核对。首个producer是隔离FlashInfer CUDA norm模块，正常执行与描述出口共用kernel选择和参数构造，owner持有模块、arena、模型权重及当前epsilon。

新增实验性 `StructuredLaunchDescriptor` 支持完整结构参数中的显式指针字段：后端给出每个字段所在参数、字节偏移、资源角色和有符号地址偏移，Runtime只改写该字段，核对当前函数参数跨度并拒绝缺失/重叠槽。隔离SGLang JIT的QKNorm producer在原 `LaunchKernel` dispatch上切换为不执行的描述模式，使用源码 `offsetof(QKNormParams, ...)` 声明四槽；每rank各64图与受控服务已验收。此契约目前只覆盖QKNorm，默认关闭；PyTorch `mm`/`copy_` 及 attention 不具备这一同源出口，不能将当前结构泛称为全模型完整ABI。

`produce_batch_current`的owner默认保留旧launch完全匹配要求；显式`current_launch=True`允许后端提供当前geometry/function attributes，Runtime核合法范围并写入当前native节点，原节点ID、依赖与节点属性保持不变。此标志是受信producer的契约，不意味着任意后端替换都语义等价；新producer必须验ABI、资源作用和全模型输出。流launch的PDL开关不能直接等同于captured图节点的扩展位，当前路径保留模板的PDL边。

实验入口为`--norm-descriptor-module <so>`，显式选择CUDA norm；加`--explicit-norm --batch-binding`后使用直接描述符，默认不开启。源码、后端选择修正、验收与性能边界见[实验记录](../experiments/2026-12-03-explicit-norm-descriptors.md)。该接口尚未替代其余算子的局部capture，也不支持准备期内并发卸载模块或热换权重。

CUDA norm切换候选未通过原CuTe参考的token验收。后续`EMBER_CUTE_NORM_DESCRIPTOR=1`保留原CuTe内核：从当前编译对象的host IR核compact ABI，使用实际backend配置对象生成launch；直接调用编译器`cuda_init`/`cuda_load_to_device`物化private library并按该library取得kernel，避免全局函数扫描。owner持有编译对象、library及当前模型资源，当前launch仍需与模板匹配。该CuTe v2已通过四rank全部64图、逐图logits、六边界及308请求；三组启动中位数47.024秒，原重建46.782秒，未取得新增净收益，保留opt-in。16项相关CPU检查包含library生命周期和资源换代拒绝；当前compact ABI、cluster=1及固定模型适配边界不变。

## Attention 当前资源批次（2026-12-03）

`experiments/current_attention_resources.py`的`prepare_attention_batch`由当前Framework held plan、activation arena和语义offset生成资源批次：common部分持有wrapper/module/plan及workspace/alibi快照；layer部分持有64层对象、KV storage和标量。不可变call共享资源批次，Runtime capture和最终native owner链继续强持有。准备期只在明确的不可变窗口复用校验；阶段外重新检查，scope/plan/module/layer/KV/workspace失配拒绝。固定Qwen3-32B BF16 TP4全64图及受控输出已验收；`EMBER_ATTENTION_RESOURCE_BATCH=1`启用，默认关闭。该协议减少重复资源读取，不提供FlashInfer完整launch ABI，也不消除局部capture。性能见[报告](../experiments/2026-12-03-attention-resource-batch.md)。

## 离线ABI布局与当前节点直传（2026-12-03，opt-in）

`ember/offline_abi_program.py`编译64图的固定节点/参数跨度，manifest绑定结构摘要、布局与native库SHA。`produce_batch_current`在显式`EMBER_OFFLINE_ABI_PROGRAM`下使用native绑定入口：消费每节点完整当前参数及函数身份，返回原v2 sections与带强owner的当前函数表；原通信、事件、allocator/output资源所有权保持不变。

`EMBER_OFFLINE_ABI_DIRECT=1`允许operator provider用`native_parameter_node`替代Python逐参数bytes；需要该节点所属当前capture存活，准备窗口内禁止并发修改节点/卸载模块。Runtime读取当前`kernelParams`或`extra`，按当前函数参数跨度校验后复制完整参数，不解释opaque结构的内部资源字段。仅在当前batch binding与离线布局同时开启时使用；审计开关`EMBER_OFFLINE_ABI_VERIFY=1`额外产生Python参考并比对整图字节，不能用于净性能测量。

固定Qwen3-32B TP4各64图及受控输出已通过。该入口覆盖全图参数消费，未提供全算子的离线语义生产；opaque后端仍局部capture。默认关闭，当前实验未证明稳定显著启动收益，见[报告](../experiments/2026-12-03-offline-abi-program.md)。
