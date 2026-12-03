# S1 graph 63 push producer / 独立 Reviewer 结果

- 状态：独立审查及一项绕过修复复核完成；**建议接受限定 CPU 接入**。未形成可执行 graph 63 图。
- 结论：`PushGroupReady.current_scope/current_packed` 在 build 开始后每次复查四 rank 的配方、scope、workspace/epoch/owner 与 graph receipt，错误即整组 abort。`CurrentPushNode` 只经该 gate 取得当前 80B push ABI，固定符号/ABI/独立 node 映射和 output view 均有 CPU 拒绝门禁。初审发现普通 kernel 可冒用 push 符号绕 gate，Runtime 已修复。
- 改动：仅本 `reviewer-report.md`；未修改被审代码、测试、固定 fork、其他专家报告或 canonical 文档。
- 验证：`python -m unittest tests.test_current_v2_sections tests.test_push_group_ready tests.test_collective_binding -q` 39 项通过；原 generic `PUSH_SYMBOL` 绕 gate 复现由成功变成 `ValueError: push symbol requires current PushGroupReady node`。未运行 SSH、GPU、native 或模型。
- 证据：`ember/{push_group_ready,current_v2_sections,collective_binding,binding_pipeline,graph63_framework_resources}.py`、对应定向测试、合格 v2 `CUDAGraphParallel.cpp`/`BinaryGraphFormat.h` 与本任务两份实现报告。旧 graph63 rank0 归档仅用于结构/80B ABI 识别，不作当前参数来源。
- 契约影响：下一层必须以当前语义 lowering 独立给出完整 129 node↔call 映射，将 Framework `output_view(scope)` 作为独立 output spec，并由真实 communicator/graph backend 认证 receipt；native 入口在使用 section 前须持续核对 mode、owner 与当前 bytes。
- 计划复评：继续真实 Framework workspace/epoch provider 和 native 严格单图入口前，先量测全组反复 recheck 的 CPU 启动成本；本切片仅堵住旧 push bytes 的一条路径。其余 966 节点、plan、VMM/generator 和完整输出仍缺，不能推断免完整 capture 或净收益。
- 独立核验：Reviewer 直接复现绕过、复跑测试并审查代码；替代解释是 CPU fake gate/owner 完全自洽，但实际 device peer visibility、barrier、module handle 与 graph exec 未建立。
- 资源清理：没有 GPU 预约、SSH 或残留作业；不适用。

## Gate 与 producer 的证据链

`PushGroupReady` 保存创建期 template/group/generation/mode，`begin_build()` 前 `current_scope/current_packed` 拒绝；build/Ready 中查询先检查 `_ever_aborted/_ever_closed`，再 `_inspect()` 四 rank、129 recipe 的 prepared `_calls` 身份、完整 recipe fingerprint、live catalog/comm owner、workspace receipt、epoch phase、当前 pack 与初始快照。`current_packed(rank,sequence,call_id)` 额外核对 rank/sequence 类型与范围、该序号 call ID，然后返回不可变 `bytes`。Ready 后还查四份 graph receipt/owner。定向测试覆盖错 rank、bool rank、错序号/ID、配方替换、owner 失效、epoch/模板/mode 换代、外部 abort/close 及 Ready 后 graph owner 失效；当前代码均 fail closed。

`CurrentV2SingleGraph.produce()` 要求 `required_push_nodes` 与 `CurrentPushNode` 集合完全一致、序号从 0 连续且每对相邻 push 沿代表 DAG 可达；每个 push 的 node ID、sequence、call ID 与独立 spec 相同。它核对自身 scope 与 gate `current_scope(rank)`、gate template SHA 与代表结构 SHA、`PUSH_SYMBOL` 和 `collective_abi_identity('push')`，随后从 `current_packed` 取当次 80B 作为**一个 per-param**写入 v2 section 3/4。合成两 push 图在 rank0/1 输出不同当前 bytes，旧手工 `packed=` 字段不能插入 dataclass；产物复用时 `ValidatedCurrentV2Sections.require_live()` 重查 gate scope 和 bytes，abort 后序列化失败。其他 peer `Field.owner != 'self'` 仍由普通 typed path 拒绝。

`required_output_view` 是单独必填的 `TensorView`，`_output` 比较它与 `CurrentOutput.view` 的全部 dataclass 字段，并分别由同 scope live catalog resolve；错 resource/offset/shape/stride/dtype 拒绝。合成测试只能证明相等/范围检查，不能证明 spec 的独立来源：真实 graph 63 须由 `Graph63FrameworkResources.output_view(scope)` 提供 `[1,151936]` float32、stride `(151936,1)`，并保持借用 output storage 到最后一个 Python tensor 用完。若调用方把 `output.view` 原样复用作 spec，CPU 合同无法识别同源自证。

## 初审发现：普通 kernel 冒用 push 符号绕 gate（已修复）

旧普通 `CurrentKernelNode` 分支只验证其声明的 typed ABI hash；把 `KernelVariant.symbol` 设为 `PUSH_SYMBOL`、ABI hash 设为普通 `Argument` digest，并设 `required_push_nodes=()` 时，合成图 `produce()` 曾成功输出 16B 参数而未访问 gate。最小复现已向主 Agent 提交，输出 `ACCEPTED_PUSH_SYMBOL_WITHOUT_GATE 16`。该行为破坏“push 符号只能经当前 gate”的 CPU 门槛，即使后续 native 也应核对 ABI。Runtime 在普通分支加入 `symbol == PUSH_SYMBOL` 的即时拒绝，新增 `test_generic_kernel_cannot_bypass_push_gate_or_bind_peer`。Reviewer 复跑同一复现，现报 `ValueError: push symbol requires current PushGroupReady node`，39 项定向 CPU 测试通过；此发现关闭。

## 尚未证明及下一步风险

- 代表二进制只有 node type/DAG/属性等结构，不含可信的当前调用语义。`required_push_nodes` 由上层传入，可对合成两节点作一致性检查；当前没有独立 lowering 证明真实 graph 63 恰好哪 129 个 node 对应 129 次 push。若按旧 rank 参数或历史 trace 推出生产映射，仍保留归档依赖。真实单图接入须审查映射来源、节点数/顺序及输出 spec 的当前语义来源。
- `PushWorkspaceReceipt`/`PushGraphReceipt` 仍是 Python 提供者声明；`mode='cuda'` 字符串不等于设备 workspace finalized、epoch quiescent 或 graph exec materialized。CPU producer 接受用于测试的 `cpu-test` gate 是合理的，但 native 入口必须拒绝这种 mode、检查当前 module/communicator/event/output/VMM lease，并在跨进程全组 Ready 前阻止 replay。
- 每次 `current_scope/current_packed` 均重扫四 rank × 129 packs；producer 对每个 push 各查一次 scope 与 bytes，产物 `require_live()` 再逐 push 重查。真实 129 push 时为 O(P×4×129) 次 pack，并叠加 catalog current tensor 重查；启动成本可能盖过免 capture 收益。当前没有同机计时，不能以本地 CPU unittest 时间外推。
- 正常 SGLang startup 在 decode capture 前构造 `EagerRunner(run_warmup=True)`，其中 warmup/finalize symmetric workspace；直接构造 opt-in decode runner 会绕开这条正常前置时序，不能以静态准备 flag 推断 workspace/plan ready。warmup 可能运行 autotune dummy forward，后续 GPU smoke 要记录真实 capture/forward 次数和资源回执，不能把“跳过 decode runner 尾部 capture”直接记作全模型零 forward 或已获净收益。
