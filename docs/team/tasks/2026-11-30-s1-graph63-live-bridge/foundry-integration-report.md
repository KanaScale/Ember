# S1 graph 63 / Foundry Integration CPU gate

- 状态：graph 63 push-only TP4 one-use CPU preflight/Ready gate 已实现并通过本地测试；native workspace、四进程协调、CUDA 图和模型输出未验证。
- 结论：`PushGroupReady` 对 4 rank × 129 个 10,240-byte push 调用核对同一语义顺序、当前打包的 80-byte 参数、group/generation/compatibility、live owner、workspace/epoch 回执和空 graph table。只在四个本地图物化回执齐全且仍 live 时发布 Ready；`cpu-test` 与 `cuda` 模式标签必须匹配，CPU 构造的 `cuda` 回执仍不能证明 GPU 行为。
- 改动：`ember/push_group_ready.py` 新增 `PushWorkspaceReceipt`、`PushRank`、`PushGraphReceipt`、`PushGroupReady`；`tests/test_push_group_ready.py` 新增正反例。未改 `CollectiveBinding`、`GroupRegistration`、fork、overlay 或 canonical 文档。
- 验证：`python -m unittest tests.test_push_group_ready tests.test_collective_binding -q`，22 项通过（新增 11 项）；`python -m compileall -q ember/push_group_ready.py tests/test_push_group_ready.py` 通过。未运行 SSH/GPU/模型。
- 证据：固定 SGLang fork `b8eab207d843333be3a5a6739678dd59fe47e89a` 的 `python/sglang/srt/distributed/device_communicators/{custom_all_reduce_v2.py,symm_workspace.py}` 及 `python/sglang/kernels/jit/csrc/distributed/custom_all_reduce.cuh`，本地先前审计见 `docs/team/tasks/2026-11-30-s1-graph63-coverage/integration-report.md`；合格 Foundry v2 build 身份见 `experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-foundry-v2-build.json`。
- 契约影响：主 Agent 可在接口契约注明新 CPU gate 的 owner/source pin、回执及整体 abort/close 语义；它不是 native 注册或 Foundry producer API。本图无 pull，`GroupRegistration` 仍只用于含 pull 的切片。
- 计划复评：CPU 合同支持继续做当前 framework workspace/epoch provider 与四 rank coordinator；完整模型节点函数、attention、VMM/output/generator 与 Foundry 新 producer 缺口仍决定能否取得免 capture 模型收益。下一步由 Reviewer 独立检查 gate 假设，再由主 Agent 选择真实 provider 接缝。
- 独立核验：Reviewer 复现了 recipe 与 prepared `_calls` 脱节、`cpu-test` gate 被改成 `cuda` 的绕过；本轮按这两个复现修复并加负例，修复后尚待 Reviewer 复核。没有核验当前服务器安装态。真实 provider 可以自报虚假布尔，只有 native 观测、跨进程同步与 GPU 输出才能证实对应声明。
- 风险、失败尝试与已排除原因：preflight、begin_build、每次回执和 Ready 前会重查资源与打包，并拒绝对象身份被替换、closed owner、缺 rank、序列错位、pull、注册行/非空表回执、部分物化和错误模式。CPU 测试没有模拟进程崩溃/collective 超时；外部 coordinator 必须 fail closed、drain 后丢弃整组，用新 generation 重建。`close` 始终要求 communicator 已关闭；进入 build 后还要求 drain 和销毁图。布尔参数仅为调用者清理声明，不执行 CUDA 清理。
- 未完成 / 下一步：Framework 在固定 fork 的 `finalize_symm_workspaces()` 后导出有当前 owner/epoch 的真实回执；Runtime/Foundry 对每 rank 建图完成、函数/参数/metadata/output 实际物化给出回执；进程组协调在所有 rank 收齐前禁止 replay。随后按 GPU 预约流程做单图输出验证。
- 资源清理：未使用 GPU、SSH、实验作业或预约；仅本地 CPU 测试。共享工作区已有大量未提交/未跟踪文件，本任务没有清理、覆盖或提交。

## 集成身份与边界

| 组件 | 本轮依据 | 未核实项 |
| --- | --- | --- |
| Framework / 通信 | 固定 SGLang fork `b8eab207d843333be3a5a6739678dd59fe47e89a`，本地 fork 上轮 clean；`custom_all_reduce_v2.py` SHA256 `0411af65b3978402d2df48c3c53abbe7e85479b3a797bb9f51bb72a9110adff6` 为 `CommunicatorResources` 准入 | 服务器当前安装与 overlay dirty/哈希未重核；本轮未升级 |
| Foundry Runtime | 既有合格 `foundry-operator-runtime-20261130b`、`.cugraph` v2、so SHA256 `49df293aad18ba68e16fc9094babf0e8b221e8e38b76f43d8d335cdda0443310` | 当前进程 module/ABI、hook/producer 调用未核；build hash 只是身份线索 |
| PyTorch / CUDA | 先前服务器包清单：torch `2.14.1+cu130`、Python 3.12.16 | driver/toolkit/当前进程未重核 |
| Attention | 先前服务器包清单：FlashInfer 0.7.4 | 当前 plan/workspace、编译模块及 API 未重核 |
| 历史归档 | graph 63 rank 0 JSON/`.cugraph` 和 129×80-byte ABI 见 graph63 旧审计 | 旧归档、地址、epoch、函数句柄不作为目标 rank 的新输入 |

固定源码中 workspace finalize 在 capture 前完成 peer slab 创建、清零、同步/barrier、local epoch 创建；push kernel 使用 peer slots 和 epoch，不读 pull graph-input table。`use_graph` 控制 graph-input table 分支，不能据此推断 push kernel 不可捕获。旧 TP2 push 与 TP4 pull 的独立 LOAD 是不同 ABI/资源条件，不能外推到本图共享模板。当前 CPU gate 只消费 prepared `CollectiveBinding` 和 provider 回执，故不调用任何 SAVE/LOAD hook、IPC/VMM 注册或 CUDA 清理；实际 hook/图恢复顺序仍由后续 adapter/producer 验证。合格 v2 不可直接替换为本地 v3 only Foundry，未知归档或资源应拒绝。

## Reviewer 复现后的修复

Reviewer 的 P1/P2 复现指出：`CollectiveBinding.recipes` 在 prepare 后仍可被赋新 tuple，但 `pack(call_id)` 使用 prepare 时缓存的 `_calls`。旧 gate 只检查 call ID/序号/大小与 `pack` 参数，因此交换 `recipe.input`/`output`、保留 call ID 和大小时可误过检查。现在每次预检要求每个 `recipes` 元素与 prepared `_calls[call_id]` 为同一冻结 dataclass 对象，并从**当前 recipe** 的 `TensorView` 独立 resolve input/output 与打包指针对照；首次 preflight 冻结完整 `binding.sequence_identity`，之后每次重查。`_calls` 是唯一能确认 prepare 时保存的 recipe 对象的现有入口；公开 `ready`/`pack`/`sequence_identity` 无法区分所有同地址 alias 或 prepare 前的配方替换。此处只读访问固定本地 `CollectiveBinding` 的私有映射，若未来其实现变化则 fail closed；建议主 Agent 将只读 prepared recipe snapshot 纳入后续公共契约。

另一个复现可通过改写公开 `gate.mode` 将 CPU 回执升级为 `cuda`。`mode`、`template_identity` 现为只读属性，构造时另存冻结 header；preflight/建图/Ready 的 `_inspect` 还会拒绝私有字段被改写。新增负例覆盖 preflight 前后交换 views、同地址但形状不同的 view、公开字段赋值和私有 mode/template 篡改。此修复仍只是 CPU 身份一致性，不能把 `cuda` 字符串当作真实设备完成回执。
