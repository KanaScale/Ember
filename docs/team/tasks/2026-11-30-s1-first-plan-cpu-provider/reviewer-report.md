# S1 first-plan CPU candidate / Reviewer 独立审查

- 状态：本地隔离候选审查完成；**建议修改，暂不接正常 startup 或服务器 GPU probe**。
- 结论：候选保留了未连接真实 owner manager/首次零化回执时的播种前拒绝；正常路径不调用新 probe，CPU fake 证明计划→重计划→外层 context 退出→最终 event 的预期顺序。但当前锁内 `require(...)` 复查对懒 context manager 无效，且独占 context 退出异常可绕过 worker poisoned 标志；真实 manager/worker 停用尚未实现，不能称 AttentionPlanReceipt 或 Ready。
- 改动：仅本 `reviewer-report.md`；未改隔离源码、测试、固定 fork、冻结 smoke、服务器或 canonical 文档。
- 验证：`python -m unittest tests.test_graph63_first_plan_provider -q` 11 项通过；候选补丁 SHA256 `b70f5591822cf2af0f441092d38ebf36195bf21d5739fad59ef4c8038f88971b`，startup 补丁 SHA256 `96b47ffc6dd62e6e2f321e0de752c0ac26c7ce0704bb2bae003c3c7143652de8`；固定 fork HEAD `b8eab207d843333be3a5a6739678dd59fe47e89a`。`identity.json` 的两份 source SHA 与实际字节相符，replay-check 与 source 规范化 CRLF 后逐字节一致；`git apply --reverse --check --whitespace=error` 通过。均为本地 Windows CPU/AST/fake；未 SSH/GPU/完整 SGLang import。
- 证据：`experiments/results/h20-2026-11-30-s1-first-plan-cpu-provider/{identity.json,first-plan-candidate.patch,source/,replay-check/}`、`tests/test_graph63_first_plan_provider.py`。补丁只含 `runner/decode_cuda_graph_runner.py` 与 `layers/attention/flashinfer_backend.py`；上述证明本地快照可重放，不证明服务器现态或 CUDA 可执行。

## 可行动发现

1. **P1：锁内 owner/zero token 复查可被正常的懒 context manager 绕过。** 候选 `decode_cuda_graph_runner.py:891-900` 把 `require_first_plan_resources` 定义成返回独占 context manager 的 factory，首调用以 `with exclusive` 真正进入；但 `:1012,1031` 的两次 `require(owner_lease,workspace_receipt,self)` 只创建 context 对象，没有进入。若 manager 用 `@contextmanager` 在 `__enter__` 才检查 scope/epoch/零化 token，两次复查都不执行。**确定性 CPU 复现**：复用现有 fake harness，以 `@contextmanager` manager 在 enter 检 epoch=7，fast replan 把 manager.current_epoch 改为 8；`probe()` 仍返回 `{'graph_ready': False,...}`，输出 `ACCEPTED_STALE_EPOCH False 8`。现有 `FakeManager` 在调用 factory 时同步检查，掩盖该情况。最小修订：接口明确分离 `exclusive(...)` 与锁内同步 `assert_current(...)`，或实际进入可安全重入的复查 context；用懒 manager 换代负例证实无 probe 返回、无 event 发布、worker 被 poison。纯布尔/强引用不能替代真实 pin/零化证据。
2. **P1：manager 退出异常绕过失败后 worker 停用标志。** `with exclusive` 位于外层方法 `:897-900`，而 `except BaseException` 仅包住 `_probe_graph63_first_decode_plan_locked` 的 `:949-1056`。独占 context 的 `__exit__` 若在 plan/replan 后抛错，locked 方法已成功返回且不执行该 except。**确定性 CPU 复现**：同一 fake harness 的 manager 在 `yield` 后 `raise RuntimeError('lease exit failed')`，观察 `first.plan=1, fast.replan=1`、异常外抛而 `model_runner.graph63_first_plan_poisoned` 仍不存在。修订：将整个 `with exclusive` 包在失败标记保护内，且仅在实际输入/plan 可能被触碰后 poison；调用方收到任何 probe 失败必须停用隔离 worker，禁止 eager fallback。目前正常 serving 没有读取 `graph63_first_plan_poisoned` 的门禁，Framework 报告承认这一缺口；接线前需实现并测试。

## 已核边界与剩余证据

- **前置拒绝**：`decode_cuda_graph_runner.py:859-896` 在 `seq_lens.fill_` 之前拒绝非固定 static owner/bucket、重复尝试、实际 CUDA capture、错误 FlashInfer wrapper、已有 batch1 plan、活动全局 override、缺 manager 或非 context 返回。当前固定 fork 没有真实 `graph63_owner_manager`，所以即使调用 probe 也在播种前拒绝。`FakeManager` 只用 Python 对象身份/epoch 假数据模拟，未证明活请求隔离、同 storage float workspace 首次零化或真实强 owner pin。
- **顺序**：在 fake 中，`in_capture=True` 首次 plan 和 `in_capture=False` replan 同处 `ForwardContext`；`graph_capture` 退出后先核 pending/注册计数，再 device sync、回原 stream 记 event 并等待。候选检查同一 wrapper/backend storage、捕获计数和实际 capture 标志；outer context 的注册副作用会拒绝。该顺序只证明 CPU 调用控制流，未证明 FlashInfer 0.7.4 native plan 不触发额外 forward/collective 或实际 stream 行为。
- **全局 override 修复**：隔离 FlashInfer `call_begin_forward` 在 `:2031-2096` 将局部 CPU indptr override 的建立和 `begin_forward` 都置于 `try/finally`，仅自己设置时恢复前值；异常注入 CPU 测试通过。probe 的异常处理还清两类全局 override，但必须以真实单 worker 排他为前提；manager 缺失时不会走该路径。
- **默认路径**：新 probe 没有从正常 startup 调用；第二文件的正常成功路径在局部 override 时仍恢复原 `None`，异常行为改为清理。未在真实 SGLang/模型上跑默认回归。补丁源于已取回快照 + startup opt-in，原固定 fork与 GPU smoke 未改。
- 契约影响：先实现真正持锁的 owner/zero token manager 和同步复查 API，覆盖 `with exclusive` 退出异常并在服务调度层强制 poisoned worker 停用；之后才考虑真实 receipt。Runtime 不得消费 `graph_ready=False` 诊断字典。
- 计划复评：本地 CPU 接缝方向仍可继续，但本候选不能作为 GPU 前置安全版本；修复两项 P1 后重跑懒 manager 与退出异常负例，再由指定实验负责人核服务器版本并做单变量 GPU 反证。若独占/零化只靠假声明，或需完整 forward/capture/目标 rank 旧归档才能 plan，应停止该接缝。
- 独立核验：重建本地来源哈希与真实 fake 执行；替代解释是实现者未来 manager 在方法调用时同步验证，然而当前接口要求 context manager，必须在契约层消除两种语义歧义。真实 workspace、module/FlashInfer native、四 rank 输出与启动/稳态收益均未验。
- 资源清理：未用服务器/GPU/预约；仅执行本地 CPU 命令，未清理共享工作区。

## 两项 P1 修复后独立复核（保留首审历史）

- 状态：**建议接受修订后的本地 CPU 候选控制流切片**；上文两项 P1 是旧补丁 `b70f…` 的首审历史，当前补丁 `2d9ad82a7fd5cd0e7b0f50593f8a94eac7e1eeebd8c2e9c4fde83c63dbcd7a53` 已修复。仍不建议接正常 startup、服务器或标 GPU/模型 Ready。
- 验证：`PYTHONDONTWRITEBYTECODE=1 python -m unittest tests.test_graph63_first_plan_provider -q`，13 项通过；单独重跑原懒 manager epoch 7→8、`__exit__` 异常，以及“同步检查误返回懒 context”三项，均通过。实际候选 patch SHA 与 `identity.json` 相等；两份 source SHA 符合记录，source/replay-check 规范化 CRLF 后逐字节相等；候选 patch 对 source 的 `git apply --reverse --check --whitespace=error` 通过。全部为本地 Windows CPU AST/fake，没有服务器重放、完整 SGLang import 或 GPU。
- 原 P1 换代复核：`decode_cuda_graph_runner.py:869-905` 现分开 `exclusive_first_plan(...)` 的独占 context 与同步 `assert_first_plan_current(...)`。后者必须返回 `None`，若返回懒 context 即拒绝；`:925,1033,1052` 在首次播种前、replan 后、最终 event 后实际调用。现有 fake manager 的独占入口刻意用 `@contextmanager` 懒执行；replan 把 epoch 7 改成 8 后，锁内同步检查抛错、无 event.record、worker 标记 poisoned。原确定性反例不再返回 probe。
- 原 P1 退出异常复核：外层 `try/except BaseException` 现包住整个 `with exclusive` (`:906-920`)，而 `graph63_first_plan_attempted` 在播种前置为真 (`:969`)。fake manager 在首次 plan 和 fast replan 后于 `__exit__` 抛错，测试观察异常传播、`graph63_first_plan_failed=True` 和 `model_runner.graph63_first_plan_poisoned=True`。旧“有计划副作用但未 poison”反例已被堵住。
- 剩余合同：真实 `graph63_owner_manager`、同 storage float workspace 首次零化 token、无活请求/共享输入独占和 scope/generation 前置 mutation gate 均未实现；默认 fork 因缺 manager 在播种前拒绝，CPU fake 不能证明设备资源。`ModelRunner` 普通 serving 尚不检查 poisoned 标志，未来接入时必须停用整 worker，不能 eager fallback。manager 的 `__enter__` 若在播种前失败且自己产生副作用，其回滚/停用也须由未来 manager 合同明确；当前 probe 只在 `graph63_first_plan_attempted` 后 poison。成功返回仍是 `graph_ready=False` 诊断字典，Runtime 不得当 receipt 消费。
- 计划复评：本地控制流修复支持继续设计真实 manager/zero token 和 worker 停用入口；只有上述前置条件可验，才允许指定实验负责人核服务器现态并做隔离 GPU 反证。该 CPU 结果不证明无隐藏 native forward/collective、四 rank 绑定、模型输出或净收益。
- 独立核验/资源：重新读取修订源码与真实 fake 执行，未发现这两项原路径的新绕过；未 SSH/GPU/预约，未修改共享源码或清理他人文件。
