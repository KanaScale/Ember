# TP4 pull：由真实派发收窄恢复协议

这是固定 fork `b8eab207d843333be3a5a6739678dd59fe47e89a` 与 Foundry rc5 的源码分析，尚不是已实现的 TP4 恢复。前提证据是[原生四臂筛选和四 rank trace](2026-11-29-h20-sglang-tp4-native.md)。

## 具体依赖

原生 TP4 graph 在 batch 39–64 使用 `LoadStoreImpl<...,4,true>` 的 two-shot pull。`custom_all_reduce_v2.py::_allocate_graph_row` 将 `(input.data_ptr(), nbytes)` 按捕获顺序追加到 `_pending_graph_inputs`，返回 `_peer_ptr_table` 的对应行。C++ `AllReducePullParams` 保存这个行地址；kernel 通过行内四个地址读写各 rank 的输入，并使用独立 pull semaphore 同步。这条 two-shot graph 路径原地写回，`output` 就是本 rank 的输入地址。

表的地址、表的内容、被指向的 peer 映射是三项不同条件。仅核对表首地址不够；保存进程的 IPC/FABRIC handle 或 peer 虚拟地址也不能直接当作新进程仍有效的引用。

## 注册与恢复位置

`DecodeCudaGraphRunner.capture()` 的外层是 Foundry `capture_scope`，里面运行原生 `graph_capture()`，后者进入 communicator 的 `capture()`。全部 batch 的循环结束后，communicator 才调用 `_register_graph_inputs()`，而 Foundry 最后记录完整 region layout。

注册使用现成的两种实现：cudaMalloc 指针经 IPC handle 交换；VMM 指针经 `VmmGraphInputManager.register_graph_inputs()`，解析输入覆盖的 base allocation，重新导出/交换句柄、映射 peer，再按 rank 顺序写入表并同步。当前应复用它们，不重写另一套映射服务。

Foundry LOAD 替换的是 `capture_one()`：重新创建 metadata 和 Graph 对象，但不执行模型 forward。因此输入注册列表不会因模型调用重新填充。恢复候选应在**原生 communicator 注册发生的位置**重建这份列表，而不是提前在 capture scope 开始时分配临时 GPU tensor。这样才能保持注册分配与 Foundry allocation replay 的顺序。

## 下一步最小观察

1. 先完成 TP4 原生/Symm/SAVE/独立 LOAD 的真实替代路径对照，确认 Foundry active 和派发，保留严格输出差异。
2. 在另一份隔离的 Foundry Python 包中做 **SAVE-only** 观察：在原生注册调用前保存 rank、本地输入地址/尺寸/行顺序、表地址及 push/pull workspace 元数据；调用原生注册，记录结果。观察器只记录 CPU 已有数据，不能跳过注册或静默放宽 TP2 guard。
3. 只有 SAVE 正常完成，且归档确有匹配的表项 pull 节点，才实现 LOAD 重建。以同一资源注册点重新获取本进程句柄并复用原生注册；检查每一归档行地址、rank、输入尺寸、workspace 与新表内容，再允许首次 replay。失败时停止该配置。
4. 固定 prefill 的 batch 38/39/64 与 EOS 64→38 验收完整 token、结束原因、实际 Graph 形状；之后才在无诊断服务中比较吞吐。

## 不做的推断

TP4 eager 的 multicast 配置不能当作 graph 的配置。TP2 已恢复 push 不证明 pull 也能恢复；原生 pull 比 Symm 快也不证明已收回持久化损失。若现有 VMM 分配不能导出，问题先收窄到分配属性与共享协议；如果现成注册即可恢复，只保留最小集成，不据此扩建 Ember 核心。
