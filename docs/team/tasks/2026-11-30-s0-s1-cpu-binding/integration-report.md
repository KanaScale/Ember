# S0/S1 / Foundry Integration：通信配方与当前注册 CPU 实现

- 状态：完成指定 CPU 实现与测试；未接入真实 IPC registrar、模型初始化或 CUDA 执行。
- 结论：公共通信配方现在可以从当前 ResourceCatalog 解析输入，事务式注册 pull 输入表，再生成固定 BF16 TP4 的 80-byte push / 104-byte graph-table pull 参数。生产模块不读取旧归档、observation 或保存的输入地址列表。
- 改动：[collective_binding.py](../../../../ember/bindings/collective_binding.py)、[test_collective_binding.py](../../../../tests/test_collective_binding.py)；既有 GPU binder、probe 和合格归档保持原样。
- 验证：`python -m unittest tests.test_collective_binding tests.test_sglang_tp4_archive tests.test_sglang_tp4_observer -v`：20 项通过（新 11 项，既有 9 项）；Windows Python 3.13，纯 CPU，无 torch/CUDA 导入。
- 资源：无 SSH、GPU 查询/预约/作业；测试使用内存 provider，没有遗留临时文件或本任务服务进程。

## 1. 实际来源与版本边界

| 项目 | 本轮核对 / 身份 | 限制 |
| --- | --- | --- |
| Ember | `feature/cross-rank-graph-template`，HEAD `7d20f76` 加既有 dirty/未跟踪实现 | 本轮只写任务白名单，不用 HEAD 替代工作区 |
| 本地 SGLang 源码 | `experiments/runs/sglang-foundry-dep-b8eab`，HEAD `b8eab207d843333be3a5a6739678dd59fe47e89a`，本轮 `git status --short` 为空 | 属于固定 fork；未升级或核对当前上游最新代码 |
| communicator Python | `python/sglang/srt/distributed/device_communicators/custom_all_reduce_v2.py` SHA256 `0411af65b3978402d2df48c3c53abbe7e85479b3a797bb9f51bb72a9110adff6` | `COMMUNICATOR_SOURCE_SHA256` 指这一文件，不代表所有依赖或已加载二进制 |
| kernel ABI | `python/sglang/kernels/jit/csrc/distributed/custom_all_reduce.cuh` SHA256 `bbe48008bbf3ebce7a343c0626bbaeeadd6c9a8bec15bd822062f58ed387963b` | 明确 params 字段、BF16 对齐、push 输出分配和 graph pull in-place 语义 |
| workspace ABI | `python/sglang/kernels/jit/include/sgl_kernel/distributed/communicator.cuh` SHA256 `2c94ecdc01fa8686bcea63d1f6f37eec91f0814aaaed4b5e482d9ee90fbc1054` | 明确尾部 mc 指针、slot stride、epoch 8B、semaphore 128B |
| 历史真实集成 | 11 月 29 日 [direct preflight](../../../../experiments/results/h20-2026-11-29-direct-template/direct-preflight.json)：Foundry `0.1.0rc5`、torch `2.14.1+cu130`、FlashInfer `0.7.4`，direct overlay | 当前远端 overlay/build/driver、NCCL 与 operator 精确依赖本专家未重新查询；主 Agent 负责 S0 取证 |
| 真实参数 oracle | [fixture 说明](../../../../tests/fixtures/sglang-tp4-archive/README.md)：11 月 29 日 rank 0，batch 64 第一个 pull 与 batch 1 第一个 push | 两个真实节点，不是可执行 CUDA Graph；不能作为新模型正确性证明 |

实际固定源码提供足够的 ABI 依据，不需要猜未知字段或升级依赖。已有 observer/archive inspector 可复用作历史 oracle，但新生成入口不会调用它们恢复旧资源。是否有上游更好实现未重新联网调查；本任务不是升级集成，保持已验收基线。

## 2. 实现契约及调用顺序

- `CollectiveRecipe(call_id, sequence, algorithm, input, output, nbytes, row=None)`：逻辑 TensorView，不含实际地址；只支持 `push`、`pull`，BF16 contiguous view，16-byte vector 对齐。序列从 0 连续、call ID 唯一，pull row 从 0 连续。
- `PeerRegion(rank, address, nbytes)`：当前 communicator 在本进程可见的 peer 映射及范围，按 peer rank 排列。所在 CommunicatorResources 的 scope 和 lease 覆盖这些映射；不是保存的 IPC handle。
- `CommunicatorResources(scope, source_sha256, owner, initialized, ...)`：当前 push slots、local epoch、slot stride，pull table、semaphores/buffers 和 mc 指针。`owner.require_live(scope)` 必须检查仍有效的当前 lease；初始化、源码身份、rank/group/generation/device/context 由当前 provider 确认。
- `CollectiveBinding(recipes, catalog, comm, registrar=None).prepare()`：先解析/校验资源，再产生 `RegistrationInput(row, call_id, address, nbytes)`。push-only 无 table/registrar 依赖；pull 首版要求新表 `registered_rows == 0`，不支持追加到已有注册表。
- registrar 协议：`register(comm, entries) -> RegistrationReceipt(scope, table_address, rows, completed, visible)`；`rows` 是每个输入对应的四个 PeerRegion。provider 必须完成原生注册和同步可见性后才返回；receipt 验证当前 scope、table、全部 peer、范围和本 rank 实际输入地址。
- `pack(call_id)`：重新检查 lease/catalog liveness、当前地址及注册绑定，返回 CPU 参数字节。pull 必须 in-place；push 输入输出必须 disjoint，并满足 slot 容量。注册完成不代表全组服务 Ready，后续仍需 coordinator 检查一致性与实例化完成。
- `close(drained=True)`：caller 在实际同步后作出 drain 确认，再调用 registrar `unregister(comm, receipt)`；模块不执行 CUDA 同步，也不释放外部 catalog 或 communicator owner。

原生 `_register_graph_inputs()` 会按当前指针选择 IPC/VMM，`register_peer_mapped_inputs()` 写 device table 并同步后递增 row 数。未来真实 registrar 应复用这个原生路径，并实现事务失败撤销；本轮注入 CPU registrar 检查协议，没有伪造已经完成真实 IPC 适配。

## 3. ABI 字段核验与 oracle 边界

`AllReducePushParams<4>`：input/output 指针、num_vecs/rank、四个 push workspace 指针、epoch counter、mc_workspace、slot_bytes，末尾四字节为 C++ alignment padding；格式 `<QQII6QI4x`。

`AllReducePullParams<4>`：output、num_vecs/rank、graph_params 行地址、四个 semaphore、四个 workspace、mc_semaphore、mc_workspace；格式 `<QIIQ10Q`。graph-table two-shot pull 在当前源码中直接以 input 作为 output，参数 nbytes/16 为 num_vecs。

首次严格比较 push fixture 的 80 字节时发现末尾 padding 是 `ff7f0000` 栈残留；这不是缺失资源或必须恢复的语义字段。测试调整为全部 76 字节语义字段一致，新生成 padding 必须为零；104-byte pull 与 fixture 逐字节一致。未把这次断言修正当作 GPU 正确性结果。

## 4. 负例、失败清理和独立审查修复

- 测试真实两个 ABI 样本、同配方不同 rank/当前地址产生不同参数、push-only 无注册，以及 scope/epoch/source/owner/容量、row 次序、dtype、非连续 view、alias 错误。
- 检查 registrar 返回缺 peer、错误 owner/local 地址、范围不足、未完成、不可见、错误代次/table 时回滚；`.pack()` 在 prepare 前、失败后、catalog 关闭或 lease 失效后拒绝。
- `register()` 抛错也执行 rollback。若 rollback 再失败，保存 `_rollback_pending` 并同时报告原始错误和清理错误；后续 close 重试未完成清理，失败不能转 closed。这处 P2 已与 Reviewer 对齐并补回归，close 重试后的 rollback 次数为 2。
- Reviewer 补充的 cancellation 分支也已处理：捕获 `BaseException`，必要时使用 `BaseExceptionGroup` 保留双异常；KeyboardInterrupt 测试证明回滚并禁止重新 prepare/pack。
- unregister 失败时保留 receipt，禁止 pack，后续 close 可以重试；drain 确认不是模块自己同步的证明。

## 5. 复评与剩余工作

建议继续：已证明固定 ABI 和当前资源配方可以在 CPU 层分离，关键未知字段已从真实固定源码解释；应接入主 Agent 的来源/绑定/Ready 集成并独立审查，而非扩大通信算法数量。

尚未完成：真实 communicator extraction/lease adapter、原生 IPC/VMM registrar 及其跨 rank 失败撤销、CUDA table 内容独立读取、kernel/function 当前身份与模板 node 的集成、实际模型和性能。source hash、initialized 和 receipt 是 provider 契约输入，不是外部观测证据；后续 GPU 验收仍需独立观测。本轮不宣称全模型免 capture、IPC 已恢复或吞吐收益。

契约影响：主 Agent 可将 `registered_rows=0` 新表门槛、完整 registrar 三方法、owner.require_live、drain 和 padding 规范化写入 canonical 接口。未修改 canonical 文档；本轮 GPU 暂停保持。
