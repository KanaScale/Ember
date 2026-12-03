# S1 合格 Foundry v2 单图内存入口 / 独立 Reviewer 结果

- 状态：只读设计审查完成；**建议修改合同后做 CPU 实现**。未实现、编译、SSH、GPU 或模型执行。
- 结论：Runtime 的独立同步内存入口方向与合格 v2 源一致，Integration 指出的 Python 无路径调用、generator 延后、函数属性副作用与 push-only 边界也成立。尚缺调用线程/TLS、ambient device 与 pool、跨 Python/C++ owner 的可执行合同；这些须在进入 native 构图前收紧。
- 改动：仅本 `reviewer-report.md`；被审报告、当前 producer、固定 fork、qualified 源及其他 dirty 文件只读。
- 验证：逐行核对本地 qualified v2 `BinaryGraphFormat.h`、`BinaryGraphIO.cpp`、`CUDAGraphInternal.h`、`CUDAGraphParallel.cpp`、`CUDAGraph.cpp`、`hook.cpp`、`binding.cpp`、`graph_ops.py` 的关键边界，并对照 `qualified-foundry-v2-build.json` 的源哈希；核对 `ember/current_v2_sections.py` 和固定 fork clean HEAD `b8eab` 的 `custom_all_reduce_v2.py`。无 CPU 编译/测试，因本任务只读设计。
- 证据：合格 v2 so SHA256 `49df293aad18ba68e16fc9094babf0e8b221e8e38b76f43d8d335cdda0443310`；`CUDAGraphInternal.h` 本地 SHA256 `1cf0504d0407ffaffcf340ab5dfe3fa3eef9c772432e451d8899ee518d048bad`；固定 fork Custom AllReduce 源 SHA256 `0411af65b3978402d2df48c3c53abbe7e85479b3a797bb9f51bb72a9110adff6`。前者是已取回 qualified 源，不等于当前服务器运行态再验证。
- 契约影响：新 API 必须独立于 `json_paths`、有直接 owner 的完整 11-section 和逐节点 hash、可恢复函数查询、same-thread TLS VMM 检查、显式 pool/context、延后 generator、output 最后引用 owner 与 event/graph RAII；主 Agent 后续需更新接口合同。
- 计划复评：先做小型 host validator 与 safe lookup/owner ABI CPU 切片，再判断 native build/finish；真实 graph 63 的其余逐节点 provider、通信回执和全模型输出仍缺。若只能回退旧归档或 abort hook，则停止该接缝；不能以合成 round-trip 宣称模型收益。
- 独立核验：证据链可确认源代码结构，但目标 torch 有 deleter 的 `from_blob` 重载、实际 module/ABI、VMM 并发、四 rank Ready 和模型效果仍待编译/GPU。替代解释是旧 loader 的内部 direct view 可复用，调用入口仍可能隐式扫描目标 rank archive。
- 资源清理：未启动进程、预约或临时实验资源；不适用。

## 已确认的合格 v2 事实

1. `BinaryGraphFormat.h:40-58,278-280,291-333` 是 magic `CUGRAPH\0`、v2 写出且允许 v1 读取、11 section。`BinaryGraphFile.valid()` 只查 owner/data 和非空目录；`direct_owner` 非空时 `kernel_binary_hash(index)` **无界地**读 `rank_binary_hashes[index]`，`section_ptr(type)` 按 type 直接索引 `direct_views` 与目录。新 adapter 必须先验证精确 v2、11 个按 type 排列的目录/大小/对齐、全部 views 和 `num_nodes` 个稳定 hash，再调用任何 accessor；kernel hash 必须逐节点等于当前 binary CRC64，非 kernel 可置 0。只有 `direct_owner` 非空不能证明安全。
2. `CUDAGraphParallel.cpp:2235-2410` 的旧 `start_graph_builds_impl(json_paths)` 在二进制缺失时转 JSON、并将后续构建交 detached thread；`graph_ops.py:913-929,949-970` 还按 workspace 文件名扫描图和 output spec。`PendingGraphLoads`（`CUDAGraphInternal.h:52-72`）只含 graph/meta/raw registry/future，不持当前 Tensor/Module/Output lease。新 Python 调用不能复用 `start_decode_graph_restore` 或错误时 fallback；文件访问断言应专指目标 rank 完整节点归档，合法 module 动态库读取不必禁用。
3. `prepare_graph_shell`（`CUDAGraphParallel.cpp:204-243`）只要 root 带 `generators` 就立即注册；旧 finish（`:2989-3022`）却在模型准备后、`SuspendAllocationRegion` 内先注册 generator，再 replay allocator、重建 output。新 shell root 必须没有 generator key，section 7 留到 finish；`CUDAGraph.cpp:413` 的 registry 是本 translation unit 的 `static`，不能另建一个假 registry。旧 `query_function_handle`（`hook.cpp:4570-4607`）查不到 hash/symbol 会 `abort()`；旧 allocator replay（`:4450-4472`）cursor 倒退也会 `abort()`。需新增 checked hook/预解析，并让构建路径不再调用旧 abort 查询；空 allocator events 的首图须在真实 cursor 检查后跳过旧 replay。
4. `CUDAGraphParallel.cpp:1587-1609` 创建 CUevent 并仅放入 `LoadedGraphResources.created_events`；本地 qualified `CUDAGraph.h/CUDAGraph.cpp` 未见逐个 destroy。`GraphTemplate.cuGraph` 是 raw handle（`CUDAGraph.h:133-137`），`SharedGraphExec` 仅在其 own lifetime 销毁 graph/exec（`CUDAGraph.cpp:1040-1049`）；build 中途抛错须在产生 handle 的函数内部就转 RAII。旧 output callback（`:1614-1641`）用无 deleter `at::from_blob` 且仅读七字段；旧 pybind（`binding.cpp:452-484`）不返回 owner。新 tensor 应在 `numel/element_size`、dtype/device/stride/extent 验证后，由 deleter 保持 backing storage 到最后一个 tensor 引用释放，独立于 graph drain。
5. 固定 fork `custom_all_reduce_v2.py:125-146,499-523,535-552` 在已确认的 one-shot push 路径 `use_graph=False`，`_allocate_graph_row()` 只在 `use_graph=True` 调用，pending 空时注册直接返回；graph 63 的 129 个 push 不应伪造 graph-input peer table 行。这里的 `use_graph` 是输入表分支，不等于 push kernel 不能作为 CUDA Graph 节点。仍须当前 symmetric peer slab、epoch、slot/owner 和跨 rank Ready 的真实回执。

## 实施前 P1 合同缺口

- **同线程 TLS 与 context/pool。** `hook.cpp:288` 的 `tls_storage` 是 `thread_local`；`replay_hook_events_from_json:4453-4472` 直接读当前线程 cursor。若 host/Python 在 A 线程预检而 finish 在 B 线程使用 `SuspendAllocationRegion` 或读取 TLS，scope/generation 相同也可能验证错 VMM region。`prepare_graph_shell:211-219` 还从 ambient `current_device()` 取 device，pool 为 `{0,0}` 时隐式创建新 pool。新合同应要求绑定同一 OS 线程及其 TLS region，或用可 pin 的显式 region handle；拒绝空 pool，校验当前 CUcontext/device、pool owner 与 `BindingScope`，并把 native cursor 检查与 finish 置于同一稳定区间。CPU fake 应覆盖换线程、错 device、空/换代 pool。
- **跨语言 owner 的具体类型与释放线程。** `ValidatedCurrentV2Sections`（`ember/current_v2_sections.py:128-157`）保存 immutable bytes 及 Python owner object，`require_live()` 仅重查声明，不等于 CUDA storage/module pin。新 pybind 应复制或以 C++ 强引用固定 11 section bytes、目录、hash 数组，并规定 Python object/GIL 与 C++ lease 析构线程；output tensor deleter 不应捕获 tensor 自身或在无 GIL 下直接销毁 Python owner。module、event、push peer slab 与 output storage 的最后使用点不同，不能都绑到单一 `CurrentSingleResult` 生命周期。
- **函数/ABI 与副作用。** 已验证 SHA256/CRC64 只证明 bytes 身份，不能证明注册表中的当前 handle/编译参数 ABI。新增 safe lookup 要在 module lease 与 registry 锁/epoch 下返回稳定 handle，构建不得再调用旧 `query_function_handle`。`apply_saved_function_attributes` 会改变进程级高水位（`CUDAGraphInternal.h:14-29`），失败清理不能声称事务回滚；需预检属性组合并记录不可逆副作用。Event/graph/exec 在每个异常点恰一次释放，graph drain 后再关 module/communicator，output backing 到 Python 最后引用。
- **当前语义来源与结构复核。** Python caller 必须从独立 Framework output spec、当前模块/函数/参数及已 Ready 的 push owner 接入，不能以 `CurrentOutput.view` 自证 required spec，也不能从旧 target `.ert/.cugraph` 回填缺失字段。native host validator 应从输入 11 sections **重算**批准的公共结构/节点顺序/DAG/PDL hash，而非只相信 producer 传来的 `structural_sha256` 字段。真实 graph 63 其余 provider 不齐时应在任何 native/CUDA 副作用前拒绝。

## 最小安全实现顺序

1. 先定无路径 Python→C++ API、显式 owner/scope/thread/context/pool 合同和失败状态机。合成 section host validator 逐项检查 v2、目录/views/hash、结构/PDL、output 与 owner；缺项负例断言零 CUDA 与零目标 rank 归档访问。
2. 在 qualified v2 build 增 checked function lookup 与 module pin/epoch、同线程 VMM cursor 查询；用 fake registry/TLS 测 missing symbol、错 rank/device/pool、换代与错误清理。若必须调用旧 abort 路径，停止。
3. 同步单图 build：无 generator shell，prepare 当前参数和事件，CUgraph 创建后立即 RAII，instantiate/bind shared exec；注入每个阶段失败并验证 graph/exec/event 只毁一次，确认函数属性高水位副作用的可接受范围。
4. 模型已准备且当前 TLS region 稳定时 finish：在 `SuspendAllocationRegion` 内延后 generator，核真实 cursor、空事件跳过旧 replay，构造带 storage lease 的 output tensor；分别测试 graph drain 与 Python tensor 最后引用的释放时点。
5. 最后接固定 Framework caller，严格单图 opt-in、全组错误 abort、绝无旧 archive fallback。只有真实逐节点 provider/peer owner 后才申请 GPU 做 graph 63 输出与无自身归档读取；并行墙钟和稳态收益更后验收。
