# S1 合格 Foundry v2 单图内存入口 / Integration 独立审计

- 状态：只读源码审计完成；Runtime 报告的**独立同步内存入口方向成立**，但新 API 尚未实现、编译或模型验收。
- 结论：现有 `start_graph_builds_impl(json_paths)` 和 Python `start_decode_graph_restore` 均以目标 rank 路径为输入，必须另设无路径入口。11-section `BinaryGraphFile.direct_owner` 可复用读取函数，但先要构造并验证完整 section directory/views 与每节点 rank hash；旧 header validator、旧 `abort()` hook 和旧 finish/output callback 均不能直接作为安全入口。
- 改动：仅本报告；未改 Runtime 报告、qualified v2 源、producer、fork 或 canonical 文档。
- 验证：逐行核对合格 v2 `BinaryGraphFormat.h`、`BinaryGraphIO.cpp`、`CUDAGraphInternal.h`、`CUDAGraphParallel.cpp`、`CUDAGraph.cpp`、`hook.cpp`、`binding.cpp`、`graph_ops.py` 与 `ember/current_v2_sections.py`。无编译、SSH、GPU/模型测试。
- 身份与证据：源码位于 `experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-v2-source/`；合格 build 清单（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-foundry-v2-build.json`）记录 v2 header/so SHA256（so `49df293aad18ba68e16fc9094babf0e8b221e8e38b76f43d8d335cdda0443310`）。这些是已取回的合格源，非当前服务器运行态再验证；本地 v3 only 源没有参与推断。
- 契约影响：主 Agent 下一实现任务应补下列 P1 合同，尤其无路径 Python 调用点、generator 延后注册、逐节点 hash 相等、可恢复函数 lookup 与资源/事件 owner；并把“零文件访问”缩窄为“零目标 rank 完整节点归档读取”。
- 计划复评：合格 v2 的二进制 prepare/build/exec 可作为首图内部积木，`PendingGraphLoads` 不是 current lease owner。建议先做 host validator 与 safe lookup 的可编译小切片及异常注入，再做同步单图 build/finish；任一项只能落到旧路径或旧 abort 时停止，不以 JSON/`.ert` fallback 过关。
- 独立核验：本审计直接对照上述原始源码与 producer。未核 CUDA 运行时/torch ABI、函数注册时序、真实 VMM cursor 并发和模块卸载；Runtime 报告已把这些列为未验证，方向可保留。
- 资源清理：未启动实验/进程/预约；共享工作区 dirty/untracked 均保留。

## 已确认的接口与时序

1. **无路径边界**：`graph_ops.py:913,922-929` 扫 `workspace_dir` 并把 graph 文件路径传 `FoundryCUDAGraph.start_graph_builds`；`:949-970` 还以 archive filename 查 output spec。C++ `CUDAGraphParallel.cpp:2235-2274,2555-2578` 接收 `json_paths`、有 binary/JSON fallback 且派生 detached 线程；`BinaryGraphIO.cpp:795-825` 先试 `.ert` 再读 `.cugraph`。Runtime 建议的新 C++ API 可以绕过它们，但**还缺明确的 Python/Framework 调用分支**：静态 graph63 路径不得调用 `start_decode_graph_restore`/`restore_next_decode_graph`，不能在错误时退回旧 archive，且要有独立 output spec 来源和关闭时序。仅给 pybind 新函数不能满足“目标 rank 不读自身完整节点归档”。
2. **11 sections 与 hash**：`BinaryGraphFormat.h:46-58` 固定 11 section；`:291-309` 的 `BinaryGraphFile` 在 `direct_owner` 非空时从 `direct_views[type]` 读 section，却从 `rank_binary_hashes[index]` 取内核 hash，`valid()` 在 `:333` 只查 owner 与 `sections` 非空，**不做数组长度/范围校验**。`current_v2_sections.py:285-315` 已按当前 binary bytes 算 SHA256/Foundry CRC64 并写 node table；`:390-403` 产出 11 个 bytes、header 和 Python owners，但没有 native rank hash array/directory。新 adapter 须为每个 `num_nodes` entry 生成稳定位址的 hash 数组，kernel 项与已验证 node table CRC64及同一当前 module bytes一致，非 kernel 项为 0；把数组、11 views、directory、header 一起归 `direct_owner` 持有，所有偏移/extent 在首次 `section_ptr` 前验完。只凭 header 的 `validate_header` 会接受 v1（`:278-280`），新入口必须严格 v2。内存 section 仍要与 `ValidatedCurrentV2Sections.require_live()` 的当前 owners 联动，不能把 Python 临时 bytes 指针当 C++ owner。
3. **start/build/finish**：`prepare_graph_shell` 在 `CUDAGraphParallel.cpp:204-243` 可建 shell，但 root 一旦含 `generators` 就在 `:221-235` 立即注册状态，违反旧分阶段路径在 `:2989-3015` 的**模型加载后**注册时点。新 API 应给 shell 一个明确不含 generator 键的最小 root，把 section 7 metadata 留到 finish，并在 `SuspendAllocationRegion` 下注册；不能把完整 11-section generator table 直接转入 shell root。`CUDAGraph.cpp:413` 的 `global_generator_state_registry` 是该 translation unit 的 `static`，新入口若放在 `CUDAGraphParallel.cpp` 不能直接取到；需由 `CUDAGraph.cpp` 暴露窄的内部调用或让静态 CUDAGraph 方法持有 registry，保持同一状态池。Runtime 的 prepare→build→instantiate→bind 次序与 `CUDAGraphParallel.cpp:2777-2802` 相符；`build_template_graph_binary:1745-1762` 一创建 CUgraph 就把 raw handle 放入无 RAII 的 `GraphTemplate`，中途异常须立刻由新 owner 接管。
4. **可恢复错误与副作用**：`prepare_on_demand_graph_binary:1469-1481` 调 `query_function_handle` 并设置函数属性；`hook.cpp:4570-4607` 缺 hash/symbol 直接 `abort()`。safe lookup 必须与 module pin/注册表稳定期结合，不能仅先查一次再让旧 lookup 在并发卸载后 abort。`CUDAGraphInternal.h:14-29` 明确函数 attribute 是**进程级、高水位只升不降**状态；若 prepare/build 后续失败，销毁本图和 event 也不会回滚该属性。因此“整组失败逆序清理”只覆盖本入口拥有的资源，不可宣称整个进程 CUDA 状态事务回滚；首图须先验该属性组合可接受并记录不可逆副作用。`hook.cpp:4450-4473` 的旧 allocator replay 在 cursor 倒退时 abort；producer `current_v2_sections.py:495-507` 只允许 `events=[]` 与声明 cursor 相等，native 必须在实际 TLS cursor 的稳定区间重查并对首图跳过旧 replay，不能靠 Python 回执避免 abort。
5. **event、output 和 lease**：`prepare_on_demand_graph_binary:1587-1609` 为 EventRecord/Wait 按 ID 新建 `CUevent`，把 handle 放入 `LoadedGraphResources.created_events`；`CUDAGraph.h:338-347` 仅声明 vector/map，`CUDAGraph.cpp:1190-1203` 的析构走 `reset()`，未见 graph 侧逐个 `cuEventDestroy`。新入口要定义 native event owner、失败中途和正常 graph/exec drain 后各销毁一次，并明确 Python `CurrentEventNode.owner` 只 pin 当前 event 元数据还是拥有实际 CUevent，避免重复释放。`CUDAGraph.cpp:1614-1641` 的旧 output `at::from_blob` 无 deleter、只消费 7 个 metadata 字段；`binding.cpp:452-484` 旧 pybind 只返回 `(graph,tensor)`。新 owner-aware output 必须校完整 extent/device/dtype 并让 backing storage lease 活到**最后一个 Python tensor 引用释放**，不能只活到 graph destroy。主 Agent 只读核对目标 torch `ATen/ops/from_blob.h` SHA256 `d89f1ac069eb539d4257b7fdaeb4ae964c5cdefedf1662374e12d19fe808cc90`，`:108-121` 存在可捕获 owner 的 deleter 重载；仍须目标构建编译及生命周期测试，且 deleter 不应捕获 tensor 自身形成引用环。

## 需收敛的最小验收

- **P1：**给出 Python/Framework 无路径调用点与“所有错误零目标 rank 完整节点归档读取”的可观测证明；`open/read` 全局计数为零过宽，模块/动态库加载可能合法访问文件。CPU fake 文件系统可专门拦截 `.cugraph`/`.ert`/rank JSON，未来真实进程记录具体路径。
- **P1：**safe lookup、同一 module 的 SHA256/CRC64 与 `rank_binary_hashes` 对 node table 的逐项相等，以及 owner 在整个 build/replay/teardown 的 pin；错误/缺项必须在旧 `abort()` 前拒绝。
- **P1：**shell root 无 generator、finish 延后注册并核真实 allocator TLS cursor；函数属性的进程级不可回滚状态要作为已接受副作用，不能写成完全事务清理。
- **P1：**CUgraph/exec/event 中途异常 RAII 和 output tensor 最后引用生命周期；单图 finish 一次性，失败后禁止 Ready/replay。
- **CPU 先行：**合成 11-section direct owner 的缺 hash/null view/长度/目录/PDL、错 scope、缺函数、构图中途失败与 event/graph handle 恰一次释放负例；真实 graph63 其余 provider 缺失应在 native 副作用前拒绝。GPU 正确性、输出和同机计时留给已预约后续实验。

## 最小安全实现顺序与真实 provider 门槛

1. 先在独立 host validator 消费 `ValidatedCurrentV2Sections`，构造拥有 11 bytes、header、directory、`num_nodes` 个 hash 的 C++ 强引用；在任何 `section_ptr`/CUDA 调用之前检查完整 section、固定 v2/首图节点与 DAG/PDL、node CRC 与当前 binary SHA/CRC、owner scope/generation。用合成 section 做纯 CPU 错误注入，且确认没有目标 rank `.ert/.cugraph`/完整 JSON 打开。
2. 在合格 v2 构建增非 abort 的函数 lookup 与 module pin/epoch；明确允许的函数属性高水位变化。假注册表先测缺 hash/symbol、卸载和并发替换均返回错误，再对固定构建做 CPU 编译/链接检查。不要让旧 `query_function_handle` 成为负例路径。
3. 增同步单图 C++ owner：无 generator 的 shell root，prepare 当前函数/参数/本图新 event，立即 RAII 接管 `cuGraphCreate`，build/instantiate/bind shared exec；每个失败点销毁本入口 handle 恰一次。CUDAGraph.cpp 的 TU-local registry 要在接口设计时解决，不能把别的状态池传入。
4. finish 在模型初始化和稳定 VMM owner 之后执行：`SuspendAllocationRegion` 内延后注册 section 7 的 generator，native 重新核实际 TLS cursor；graph63 `events=[]` 时跳过旧 abort replay；以 owner-aware from_blob 构造 output。graph/exec drain 与 output backing 最后引用是两个释放时点，分别验收。
5. 最后在 Framework/Foundry Python 层增加显式 opt-in 调用分支，彻底绕开 `graph_ops.py` 的 archive scan/filename output spec；错误只返回/abort 本组，不进入旧路径 fallback。仍须对目标 rank 的文件访问做进程内证据。

当前真实 graph63 缺其余 966 节点的当前函数/参数/attention/activation/VMM/output 等 provider、真实 communicator workspace/epoch 回执、跨进程同步及 owner pin；以上仅能以合成 section 验证新入口机制，不能构造全模型 Ready、证明非代表 rank 免 capture 或比较模型收益。

## push-only graph63 的跨报告事实纠正

[Framework live-readiness 报告](../2026-11-30-s1-graph63-live-readiness/framework-report.md)称 graph63 的 129 个 push 图输入须逐个 `_allocate_graph_row()` 并注册 peer 行；这与固定 fork 的实际分支不符。`custom_all_reduce_v2.py:125-146` 的 `choose_algo` 对 `ONE_SHOT_PUSH` 返回默认 `use_graph=False`，仅 one/two-shot **pull** 才在相应分支给 `use_graph=can_use_graph`；强制算法分支 `:499-503` 也以 `not algo.is_push()` 明确排除 push。`custom_all_reduce:516-523` 只在 `use_graph=True` 时调用 `_allocate_graph_row` 并把结果作为 `graph_params`；`capture():535-548` 退出捕获后调用 `_register_graph_inputs()`，但该函数 `:550-552` 在 pending 为空时直接返回。因此这 129 个已确认的 `all_reduce_1shot_push_kernel` **无需 graph-input peer table 行**，不应为其创建 129 行 sidecar。`custom_all_reduce.cuh:60-67,150-170` 的 push 参数是 input/output、rank、`PushWorkSpace`，不含 pull table 指针。`use_graph=False` 只描述 graph-input table/zero-copy 分支，不等于 push kernel 不能被 CUDA Graph 捕获。

所需的当前通信资源是 symmetric push peer slabs、slot stride、local epoch、multicast 配置（如启用）、owner 存活、组内初始化/相位与同步；固定 `symm_workspace.py:131-193` 在 capture 前分配/清零 peer slabs、同步/barrier 并创建 epoch。`PushGroupReady` 的 129 次当前 pack/四 rank Ready 只做 CPU 门禁，真实 native peer 可见性和 replay 顺序仍需 provider/transport 证明。后续若 graph25 等出现 pull，才按实际算法/use_graph 条件另建 table 注册合同。主 Agent 应修订 canonical 接缝，避免错误地把 graph63 push 阻塞在 129 行 pull 式注册上。
