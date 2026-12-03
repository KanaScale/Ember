# S1 v2 safe function contract / Runtime 只读审计

- 状态：完成合格 v2 `hook.cpp` 与 binary prepare 的只读审计；checked lookup/强 module owner 尚未实现、编译或 GPU 验证。
- 结论：旧 `query_function_handle(hash,symbol)` 不能作为严格内存入口的预检或最终解析：缺 hash/symbol 直接 `abort()`，命中只返回 raw `CUfunction/CUkernel`。并发 map 的一次 `cvisit` 保护 map 回调，却不证明回调后 module、context 或 handle 的生命周期；`insert_or_assign` 还允许相同 CRC64 的表项换代。严格入口必须新增可恢复、带强 lease 的当前函数解析，并让 binary prepare **不再调用旧查询**。
- 改动：仅本报告；未改合格源、host handle、固定 fork、测试、服务器或 canonical 文档。
- 验证：本地只读定向核对 `experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-v2-source/{hook.cpp,hook.h,CUDAGraphParallel.cpp,CUDAGraph.cpp,CUDAGraphInternal.h,binding.cpp}`、现有 `ember/{kernel_registry,foundry_binary_identity}.py` 及任务审查报告；无编译、SSH/GPU/模型执行。
- 身份：合格 h20 `foundry-operator-runtime-20261130b`，`hook.cpp` SHA256 `29300c4cf54fa425efee2d1d67481baa5f8d4423fb8fefe15251fd8137ba6281`，新增只读取回的 `hook.h` h20/local SHA256 同为 `afc3990a6187139c6acac25f327d46510389f254df925762ef9dd39e6dd72b64`，so SHA256 `49df293aad18ba68e16fc9094babf0e8b221e8e38b76f43d8d335cdda0443310`；本地 v3 only fork 不参与此结论。

## 实际注册、查找与生存期

| 环节 | 合格 v2 实现事实 | 对严格入口的影响 |
| --- | --- | --- |
| SAVE/普通 driver load | `hook.cpp:2094-2325` 的六种 `cuModuleLoad*`/`cuLibraryLoad*` interposer 在 `skip_fatbin_processing` 为真时直接调用 real driver，不执行 `dump_*` 或登记。`FOUNDRY_MODE=load` 在 `:2077-2083` 设此标志；未跳过时 `dump_*` 算 CRC64、`binary_hash_to_metadata.emplace`，成功 driver load 后把 handle→hash 放进 `module_or_library_handle_to_hash`。 | 当前进程里“已经加载了模块”不等于 hash→函数表已登记。`identify_current_binary` 的 SHA256/CRC64 只验 bytes，同样不能推出 CUDA handle 已注册。不能靠普通 LOAD-mode hook 自动供给当前函数。 |
| 归档 LOAD | `load_cuda_modules_and_libraries(archive_dir)`（`:4747-4850,约 5100-5440`）按 packed fatbin 文件、`std::call_once` 加载；`setup_handles_for_module/library`（`:1606-1751`）枚举名字、核预期集合，调用可延期 NVSHMEM init，随后 `binary_hash_to_handles.insert_or_assign(hash, tuple(handle, name→function))`。枚举缺项及多处 driver 失败也是 `abort()`。 | 这是旧归档路径和一次性全局加载，不是无目标 rank 归档的当前 module registrar；不能直接复用其失败语义。`insert_or_assign` 以单个 CRC64 为 key，没有 SHA256、context、generation 或 active lease 判别，同 CRC 不同 binary/新 context 会覆盖旧映射。LOAD 注册处未见同时更新 handle→hash 反向表，不能以 `query_binary_hash` 反证当前映射来源。 |
| 旧查询 | `hook.cpp:4570-4607` 用 `binary_hash_to_handles.cvisit(hash)` 访问 `ModuleHandles=(CUmodule, name→CUfunction)` 或 `LibraryHandles=(CUlibrary, name→CUkernel)`；缺 symbol/hash 直接 `abort()`，命中返回 `std::variant<CUfunction,CUkernel>` raw 值。 | `cvisit` 仅在回调期间稳定 map 项。返回后没有强引用或关闭屏障，也不校 hash 碰撞、同一当前 image 的 SHA256、scope、CUcontext/device、ABI/variant 或 NVSHMEM 完成。外部模块生命周期与 map 线程安全是不同问题。 |
| 卸载/替换 | 已取回 `hook.cpp` 中未找到 `cuModuleUnload`/`cuLibraryUnload` interposer、`binary_hash_to_handles.erase/clear` 或 per-module refcount；`insert_or_assign` 可替换 hash 项。合格 `hook.h:76-83` 仅公开 raw 查询、反向 hash 与 archive loader，无 checked/owner/unload API；其他库的模块释放路径不在此源码中。 | 不能由“未找到卸载代码”推断模块永不卸载。必须由当前 loader/Framework 将卸载、换代、context reset 接入同一 owner gate；无法拦截的外部 unload 使 strict path fail closed。目标 ABI 声明已核到，但新 checked API 的实际编译与运行仍未验证。 |

`maybe_init_nvshmem_for_module/library`（`hook.cpp:1435-1535`）在 auto init 关闭时把 raw handle 入 pending list，在初始化函数缺失/失败时只打印 warning；`setup_handles_for_*` 随后仍发布 hash 表。若当前函数声明依赖 NVSHMEM，checked receipt 应要求其独立成功初始化回执，不能以“已在表中”当 Ready。`CUDAGraphInternal.h:14-29` 的 `apply_saved_function_attributes` 是进程级高水位属性副作用，当前模块 lease 必须覆盖属性设置和后续图使用；失败不能宣称属性回滚。

合格 `hook.h:76-78` 的精确旧声明是 `std::variant<CUfunction, CUkernel> query_function_handle(uint64_t, const std::string&)` 和 `uint64_t query_binary_hash(std::variant<CUmodule, CUlibrary>)`；`:83` 的 loader 只接 `const std::string& archive_dir`。头中没有 owner token、错误结果或 context/generation 参数；新 checked 接口必须与此区别命名/签名，不能把旧函数的返回型包装成强 lease。

## 最小 checked 接口与精确替换点（设计，未实现）

建议由当前 binary/module loader 提供 `CurrentModuleLease`：同一**当前** binary bytes 的 SHA256+Foundry CRC64、非零大小、CUmodule/CUlibrary 及类型、CUcontext/device、scope generation/registration epoch、枚举过的 symbol/ABI/variant、必要的 NVSHMEM 状态，并持有真实 unload 权限。以单一 owner registry 的锁保护“登记/查找获取强 lease/标记关闭”，**同 CRC64 不同 SHA 或 context/epoch 不一致直接拒绝**，相同 hash 的活跃 owner 不得 `insert_or_assign` 覆盖。若重用旧 `binary_hash_to_handles`，`setup_handles_for_*` 等**全部写者**也须进同一 gate；仅给新 lookup 加 mutex 无效。更小的首版可建独立 strict current registry，让旧归档 map 不参加新入口。新 API 可写为：

```text
try_resolve_current_function(ValidatedCurrentV2Graph& graph,
    node_id, CurrentModuleLease& module, expected_sha256, expected_crc64,
    symbol, abi_identity, scope, CUcontext, CUdevice)
  -> Result<PinnedCurrentFunction{CUfunction|CUkernel, shared_module_lease,
                                  registration_epoch}, LookupError>
```

此签名是跨层合同，不是现有 v2 符号。`ValidatedCurrentV2Graph` 仅 host 格式句柄；未来受审的 builder 需在同一条窄访问路径取其 node/hash/symbol。checked API 不得调用旧 `query_function_handle` 再捕获错误；缺映射、缺 symbol、CRC 碰撞、owner closing、错误 context/scope、ABI/variant/属性不支持须在任何函数属性设置和 CUgraph 侧效应前返回可恢复错误。`PinnedCurrentFunction` 的强 lease 保留到图/exec 销毁且所有 replay stream drain，registry.close/unload 等待或拒绝活跃租约；只有同步完成后才调用 CUDA unload。Python `KernelRegistry` 现以 Python owner identity 管理释放，但不与 hook map/driver unload 共锁，不能直接充当该 native lease。

**必须替换的调用点：**严格单图若复用 `CUDAGraph::prepare_on_demand_graph_binary`，其 `CUDAGraphParallel.cpp:1469-1481` 在设置 `u.kernel_params.func/kern` 前调用旧查询；应改为消费预解析的 `PinnedCurrentFunction` 数组或仅在严格分支调用 checked 版本，并把 leases 留在 graph owner。`build_template_graph_binary:1745+` 使用已准备的 `updates`，可避免第二次旧查询。若启用 `build_prewarm_graph:2010-2040`，其中 `:2030` 也会查旧函数，首版严格入口应跳过 prewarm 或同样改为已 pin 函数。`CUDAGraphParallel.cpp:404,1104` 与 `CUDAGraph.cpp:2364` 属旧 JSON build 分支；不在严格路径时可保留，但代码审查/调用图必须证明严格入口不经过它们。旧 loader 的 `load_cuda_modules_and_libraries(archive_dir)` 和文件 fallback 亦不可成为新函数缺项时的补救。

## 可证伪的最小验证门槛

- CPU fake registry：正常 module/library 两种 handle；缺 hash/缺 symbol、同 CRC 不同 SHA、同 hash 新 context/epoch、重复 registration、closing/unloaded owner、未完成 NVSHMEM、错 ABI/variant/属性均返回明确错误且不调用 `abort()`；在另线程对同一 hash 替换/关闭时，已有 `PinnedCurrentFunction` 仍有效或关闭先被拒绝。注入 prepare 中途失败，断言强 lease 在 graph 资源完全释放前不被 unload、之后恰一次释放。fake 的 raw 句柄不能证明 CUDA 生存期。
- 构建检查：在已核 SHA 的合格 `hook.h` 与**同一 h20 v2 构建身份**下编译新增 checked 声明/定义和严格 prepare；检查新入口没有 `query_function_handle`、`load_cuda_modules_and_libraries(archive_dir)` 或旧路径 fallback 的可达调用。对 fake lookup 注入缺项运行 native host 路径，进程必须返回错误而非 SIGABRT；核同一当前 bytes 的 SHA256/CRC64、symbol/属性记录与 owner epoch。真实 CUDA module 上的 context/handle/ABI 和 unload 同步仍须 GPU 预约后验证。

- 契约影响：请主 Agent把“current module registrar 与 hook registry 共锁、collision/replace 拒绝、可恢复 lookup 强 lease、严格 prepare 预解析、graph drain 后 unload、NVSHMEM 成功回执”列为下一实现白名单。不得把现有 CPU `KernelRegistry.require_live` 或 `binary_hash_to_handles.cvisit` 当原生 owner。
- 计划复评：已有内存 host handle 切片可继续，但函数接缝尚差新注册与强 owner，不能只在旧查询外包一层 try/catch。若现有 hook map 无法与 unload 统一排他，先做受控 current loader/registry 或暂停 native 接线；此阶段没有 graph 63 当前函数覆盖率、免完整 capture 或模型收益结论。
- 独立核验：本报告从已取回 qualified `.cpp/.h` 核注册与查询声明/实现；Reviewer 应复核旧分支是否可从严格入口触达及外部卸载替代路径。运行态 current module 来源/ABI 仍未知，故未声称能编译新接口或稳定使用当前 CUfunction。
- 风险/未完成：CRC64 map 的 `insert_or_assign` 和 raw return 是已证实的静态风险；hash 碰撞、并发 unload、context reset 是否在目标作业发生未知。没有做 GPU 或失败实验，不重复尝试旧 abort 路径。
- 资源清理：未启动本任务进程、SSH/GPU 或预约；现有 dirty/untracked 保留。
