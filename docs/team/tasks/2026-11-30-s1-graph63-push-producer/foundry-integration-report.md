# S1 graph 63 push producer / Foundry Integration

- 状态：`PushGroupReady.current_packed` 与 `current_scope` CPU 合同完成并验证；Runtime producer 接入由 Runtime 专家负责，native/CUDA/模型未验证。
- 结论：接口为 `current_packed(rank: int, sequence: int, call_id: str) -> bytes` 和 `current_scope(rank: int) -> BindingScope`。只在 `begin_build()` 后的 `building` 或 `ready` 状态可取该 rank 当前 80B push 参数或 scope。两者共用完整四 rank 当前快照检查：129 条 recipe、prepared call、catalog/communicator/workspace/epoch/owner、固定 group/generation/template/mode 及 pack；错 rank、序号、call ID 或任一失效即 abort。Ready 后还核对四份 graph 回执及其 owner。
- 改动：仅 `ember/push_group_ready.py`、`tests/test_push_group_ready.py` 和本报告。`current_scope` 的精确签名已通知主 Agent 与 Runtime，后者无需再读取 gate 私有 `_ranks`；没有修改 Runtime、固定 fork、overlay 或 canonical 文档。
- 验证：`python -m unittest tests.test_push_group_ready tests.test_collective_binding -q`，30 项通过（本模块本任务新增 8 项）；`python -m compileall -q ember/push_group_ready.py tests/test_push_group_ready.py` 通过。负例覆盖 preflight 前、错 rank/call/order、recipe/owner/epoch/mode/template 换代、外部 abort/close、Ready 后 graph owner 失效。未运行 SSH/GPU/模型。
- 证据：本地 `ember/collective_binding.py` 的固定 push `<QQII6QI4x` ABI 与 prepared `_calls`，前轮经独立审查的 `docs/team/tasks/2026-11-30-s1-graph63-live-bridge/integration-result.md`；本任务新测试。graph 63 rank0 旧归档仅作 129×80B 结构 oracle，不参与新 API 的返回值。
- 契约影响：Runtime 通过 gate 的 `current_scope(rank)` 获取当前 rank scope，通过 `current_packed(rank, sequence, call_id)` 查询每个 push 参数，不访问 `_ranks`，不接受任意旧 bytes 或未受 gate 约束的 peer `Field`。`begin_build()` 的整组快照是预检结果，不应作为后续 producer 的取值接口；两个公开查询均每次重新校验。当前 Python 合同与 native/跨进程 coordinator 仍需分别验收。
- 计划复评：该接口消除了 producer 手工塞旧 push payload 的一种路径，但每次查询重检 4×129，CPU 成本尚未量测，不能据此推断启动收益。建议 Runtime 完成受限 push section 接入后由 Reviewer 用旧字节、错序号及 owner 换代最小复现独立审查，再决定真实 provider/transport 的实现边界。
- 独立核验：本轮仅本地 CPU unittest，尚无新 Reviewer 复核；先前 gate 的配方和 mode 绕过已修复并经前轮独立审查。CPU 回执和 `cuda` 模式字符串仍是声明，不证明 native workspace、实际 graph build 或 GPU 输出。
- 风险、失败尝试与已排除原因：`current_packed` 会因任何调用期错误 abort 整组，不能在同一 gate 重试；单独改写公开 `state` 也不能绕过已 abort/close 的单调标记。须由外部 coordinator drain/销毁图/关闭 communicator 后以新 generation 重建。当前 `CollectiveBinding` 缺公开 prepared recipe 快照，gate 只读私有 `_calls` 作身份核对，固定版本下 fail closed；将来更换 binding 实现需提供等价公共契约并重新审查。Python 对象内可任意改写多个私有字段的敌意篡改不属于本合同的安全边界。
- 未完成 / 下一步：Runtime 接入 producer 的当前 push 参数和 output spec；Framework 仍需真实 workspace/epoch owner 回执；原生图和跨进程 Ready 需要独立后续任务。其余 966 节点当前参数/函数等缺口未由此解决。
- 资源清理：未使用 GPU、SSH、外部作业或预约；工作区已有 dirty/untracked 成果均保留，未提交、未清理。

## 集成身份

固定 Framework 为本地 SGLang fork `b8eab207d843333be3a5a6739678dd59fe47e89a`；历史服务器 Foundry 为 `foundry-core 0.1.0rc5`，合格 v2 `foundry-operator-runtime-20261130b` so SHA256 `49df293aad18ba68e16fc9094babf0e8b221e8e38b76f43d8d335cdda0443310`（`experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-foundry-v2-build.json`）；历史包清单为 torch `2.14.1+cu130`、FlashInfer `0.7.4`。本轮未重新核服务器安装/dirty overlay、driver、通信二进制或 attention module；未知部分继续标未知，不升级或覆盖合格基线。TP4 graph 63 为 push-only，无 pull/table 注册；`use_graph` 标志不等于 kernel 可捕获性。该新 CPU 接口不执行 SAVE/LOAD hook、native IPC/VMM、barrier 或通信生命周期清理。
