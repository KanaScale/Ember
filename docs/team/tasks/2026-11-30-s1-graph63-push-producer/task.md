# S1 graph 63：push 当前参数与 output spec 接入 v2 CPU producer

- 状态：受限 CPU 接线经修复及独立审查通过；真实节点映射/native/GPU 未完成。
- 主 Agent / 实现 / 审查：当前主会话；本轮新建 Runtime 与 Foundry Integration Custom Agent；后续独立 Reviewer。专家不可再委派。
- 目标贡献：使 graph 63 的 129 个 push 节点可由当次 `PushGroupReady` 产生的当前 pack 供给 v2 producer，并把 Framework 当前 logits output view 与 producer metadata 对齐。仍未覆盖其余 kernel、真实 plan/VMM/generator/native，不能宣称 graph 63 完整绑定。
- 工作位置：`D:\Ember`，主仓 HEAD `7d20f76c7e342db1acba2304c2a3660bff3409ce` 与既有大量 dirty/untracked；不 reset/clean/覆盖。固定 SGLang fork commit `b8eab207d843333be3a5a6739678dd59fe47e89a` 本任务只读；合格 Foundry v2 build SHA 身份见 `qualified-foundry-v2-build.json`。
- 必读：`AGENTS.md`、`docs/team/{README,project,status,interfaces}.md`、上两任务的 integration-result、`ember/{push_group_ready,current_v2_sections,collective_binding,graph63_framework_resources,graph_template}.py` 及定向测试。旧 graph 63 rank0 样本只作结构/ABI oracle，不作为当前 rank 值输入。
- 共享契约：Integration 提供 `PushGroupReady.current_packed(rank, sequence, call_id)`（确切签名可提议后由主 Agent协调），仅在完成 preflight 且已 `begin_build`、尚未 abort/close 时返回该 rank 当前 pack；每次重查四 rank 129 recipe、owner、workspace/epoch，核对 sequence/call_id 与创建期 template/group/generation，返回不可变 80B。没有可自行传入 packed 旧字节的入口；CPU 回执仍不能证明 native 状态。Runtime 对明确标注的 push kernel 接收该 gate，核对同 rank/scope、`PUSH_SYMBOL`、typed 80B ABI、call ID/sequence，逐节点从 gate 取 bytes 并写入对应 v2 param/extra section；不能把任意 peer `Field` 或旧 rank payload 当已认证。producer 仍必须对非 push peer 字段拒绝。Runtime 增加外部独立 `required_output_view` / spec，要求与当前 `CurrentOutput.view` 的 shape/stride/dtype/resource/offset 完全一致并以 live catalog 解析；graph 63 接线必须传 `Graph63FrameworkResources.output_view(scope)`，合成小图测试也须显式 spec。
- 可写白名单：Integration 独占 `ember/push_group_ready.py`、`tests/test_push_group_ready.py`、本任务 `foundry-integration-report.md`；Runtime 独占 `ember/current_v2_sections.py`、`tests/test_current_v2_sections.py`、本任务 `runtime-report.md`。Reviewer 后续只写 `reviewer-report.md`，主 Agent 独占任务/canonical 文档。一文件同一时刻只一个写入者；共享目录不隔离，不撤销他人改动。
- 依赖/顺序：Integration 先交付 `current_packed` 接口和 CPU 负例，通知主 Agent/Runtime；Runtime 在此契约下接入。两者可先独立调查，但依赖的代码改动顺序执行。跨边界改动必须提议给主 Agent。
- 验收：gate 对错误 rank/call/order、preflight 前/Ready 后 abort、配方/owner/mode 换代拒绝；Runtime 用合成含两个 push 节点图证明不同 rank pack 写入对应 section、不接受手工旧 bytes、错 symbol/ABI/sequence/output spec 拒绝；真实 graph 63 缺其余 provider 仍拒绝。Reviewer 独立运行最小负例，主 Agent 整合回归。CPU pass 不代表 CUDA graph 或通信可执行。
- 实验假设：仅 CPU 合同，主要变量为当前 gate 的 pack 来源；反证是旧参数可绕 gate 进入 producer或跨 rank 顺序错仍通过。预算每实现者一轮加必要修复；同假设两次无新证据失败即停并改接口。
- 复评：两份实现/审查后决定 native single-graph entry 与真实 Framework peer workspace provider 先后；若 gate 只能用历史 capture 回执填充，停止并改实际 provider。
- 清理：无 GPU/SSH 作业或预约；保留工作区。

## 主 Agent 验收记录

Integration 提供公开 `current_scope/current_packed`，Runtime 仅由 gate 将 80B push pack 写入合格 v2 section，并要求独立 output spec。Reviewer 复现普通 kernel 冒用 `PUSH_SYMBOL` 绕过 gate，Runtime 已修复；Reviewer 与主 Agent 各运行 39 项相关 CPU 测试通过。真实 129 node↔call 当前语义映射、Framework output spec 接线、native receipt 仍缺。主 Agent在 fake Windows fixture 对 rank0 129 次 `current_packed` 单次测得 2413.48 ms，只作为重复全组 recheck 的 CPU 风险，不是模型/服务器计时。见[集成记录](integration-result.md)与[审查](reviewer-report.md)。
