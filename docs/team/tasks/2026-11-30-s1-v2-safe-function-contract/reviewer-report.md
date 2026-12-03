# S1 v2 safe function contract / Reviewer 独立复核

- 状态：合格 v2 源码合同只读复核完成；**建议接受 Runtime 报告作为下一实现设计依据**，但 current registrar/checked lookup 尚未实现。
- 结论：旧 `query_function_handle` 缺 hash/symbol 会 `abort()`，命中只返回 raw `CUfunction/CUkernel`；不能作为严格内存入口的可恢复预检。普通 driver load 不会填充它查询的 hash→handles 表，LOAD 默认又跳过自动 fatbin 处理，因此新 current registrar 与强 module lease 是实质缺口，而非换一个查询包装即可解决。
- 改动：仅本 `reviewer-report.md`；未修改合格源码、实现者报告、canonical 文档或其他工作区文件。
- 验证：本地只读核 `qualified-v2-source/{hook.cpp,hook.h,CUDAGraphParallel.cpp,CUDAGraph.cpp,CUDAGraphInternal.h,binding.cpp}`，`hook.cpp` SHA256=`29300c4cf54fa425efee2d1d67481baa5f8d4423fb8fefe15251fd8137ba6281` 与 build JSON 相符；本地 `hook.h` SHA256=`afc3990a6187139c6acac25f327d46510389f254df925762ef9dd39e6dd72b64`。so 身份 `49df293a…` 仅沿已取回 build JSON，未重新读取服务器二进制。未编译新接口、SSH/GPU/模型。

## 证据与下阶段 P1 门槛

1. **P1：普通 LOAD 无 current 函数表。** `hook.cpp:2074-2085` 的构造器在 `FOUNDRY_MODE=load` 时设 `skip_fatbin_processing=true`；六个 `cuModuleLoad*`/`cuLibraryLoad*` interposer 在标志为真时直接调用 real driver (`:2094-2329`)，不做记录。即使此标志后来被公开 setter 改为 false，普通 hook 的 `dump_module_or_library_entrypoints` 只更新 `binary_hash_to_metadata` (`:1415-1420`) 并记录 handle→hash；**hash→handles 表的唯二写点**是归档 `setup_handles_for_module/library` 的 `insert_or_assign` (`:1666,1750`)。Runtime 报告关于自动登记缺失的方向正确，应进一步明确它并非仅由 LOAD skip 导致。下一 current registrar 必须从当前 bytes/hash、当前 CUmodule/CUlibrary、枚举 symbol/ABI 和 scope/context 建独立严格登记；不得调用 `load_cuda_modules_and_libraries(archive_dir)` 去补缺，因为这会重引目标 rank 文件和 `abort()`。固定进程是否后来切换 skip 状态仍需现场证据，不能把环境变量当不可变锁。
2. **P1：严格 prepare/prewarm 必须整体避开旧 abort 路径。** `hook.cpp:4570-4607` 的 `cvisit` 查询缺 symbol/hash 均直接 `abort()`；`CUDAGraphParallel.cpp:1469-1481` 在 binary prepare 中查完函数后立即设置 kernel params 和函数属性，`build_prewarm_graph:2003-2044` 在建图后再次旧查询。旧 JSON 分支另见 `CUDAGraphParallel.cpp:404,1104`、`CUDAGraph.cpp:2364`。下一 builder 须在任何属性/图副作用前**预解析全图** current 函数，并在严格分支以 pinned 结果替代两个 binary 旧查询点，或明确禁用 prewarm；用缺最后一个 symbol 的 CPU/native fake 验证返回错误而非进程退出、前面的属性/图没有已发生的部分副作用。不得把 `abort()` 包在 `try/catch` 中伪装为可恢复。
3. **P1：map 并发安全不等于 driver handle owner。** `binary_hash_to_handles.cvisit` (`hook.cpp:4575-4598`) 至多约束访问 map 项的回调期间；返回的 variant 没有 owner 或关闭屏障。`insert_or_assign` 允许相同 CRC64 key 的表项替换；已取回源码未证明目标作业实际发生碰撞/换代，`std::call_once`/`binary_loaded` 还限制旧 archive loader 的重复调用，但这不能赋予 raw handle 生命周期。`hook.cpp` 定向搜索未见 `cuModuleUnload`/`cuLibraryUnload` interposer、该表 erase/clear 或 per-module refcount；这**不证明永不卸载**，外部 CUDA runtime、context reset 或其他库仍可使 handle 失效。下一 owner registry 应把 current registration、collision/context/epoch 拒绝、checked lookup 和受控 close/unload 放在同一排他域；取出的强 lease 保留到 graph/exec 销毁及全部 replay stream drain。无法协调的外部 unload 必须使严格入口拒绝，不能以 `cvisit` 命中为 Ready。

- 替代解释与边界：旧归档一次性加载且不卸载时，raw handle 在特定进程内可能持续有效；这只说明旧实验为何能运行，不能证明新的当前模块换代、安全查询或 cross-rank owner 合同。CRC64 碰撞是必须拒绝的反例，不是已观察故障；可恢复 lookup、SHA256 同源、CUcontext/device、typed ABI/variant、NVSHMEM 成功与实际 driver unload 同步均未验证。`setup_handles_for_*` 的 NVSHMEM 初始化失败可仅警告后仍发布表项，严格 receipt 需单独成功条件。
- 契约影响：下一任务白名单应含 current registrar、不可伪造的 `ValidatedCurrentV2Graph` 窄读取、全图 checked 预解析、module/library 强 lease 与所有写者/close 统一 gate；旧 archive map 可保持隔离，不能无锁复用其 `insert_or_assign`。不得让新 builder 改收裸 `BinaryGraphFile` 或在缺当前函数时 fallback 到旧归档。
- 计划复评：源码证据支持继续有界 registrar/lookup CPU 设计与失败负例；尚无新函数覆盖率、可执行图、非代表 rank 免 capture 或模型净收益。若实际 module 卸载无法纳入同一 owner gate，应停止将 raw 函数接入 native graph 的路径。
- 独立核验：直接核实现与调用点，未把实现者自述当运行证明；本地 hook.h 的远端同源身份仅据既有取回说明，so/设备行为未复测。
- 资源清理：未启动服务器、GPU、预约或后台进程。
