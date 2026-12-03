# S1 graph 63：当前资源来源与 v2 单图 producer

- 状态：受限 CPU 切片经修复和独立审查通过；真实 graph 63 全节点 provider/native/GPU 未接。
- 主 Agent / 执行 / 审查：当前主会话；全新 Framework、Runtime Custom Agent；后续独立 Reviewer。专家不得再委派。
- 目标贡献：建立 graph 63 当前 rank 资源入口及合格 Foundry v2 的严格 CPU producer 入口，使缺少当前逐节点提供者时明确拒绝。这里的 CPU 通过不代表无完整 capture 的模型图已建成。
- 工作位置：`D:\Ember`，`feature/cross-rank-graph-template`，HEAD `7d20f76c7e342db1acba2304c2a3660bff3409ce`；大量既有 dirty/untracked 成果。不得 reset/clean/覆盖同步。
- 必读：`AGENTS.md`、`docs/team/{README,project,status,interfaces}.md`、本任务、上阶段 `2026-11-30-s1-graph63-live-bridge` 三份报告与合格 v2 build JSON。按需读固定 fork 与合格源码，不扫描全部历史日志。
- 已有工作：`CurrentTensorResources` 可检查当前 storage；`RepresentativeGraphStructure` 可读代表 v2 结构；graph 63 为 1,095 节点、1,094 边、834 PDL；旧 trace 只给 705 个语义线索，所有 1,095 节点仍缺完整当前 rank 绑定。push-only `PushGroupReady` 是 CPU gate，尚无 native 回执。合格 h20 v2 源和二进制身份见 `experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-foundry-v2-build.json`，不得按本地 v3 only Foundry 推断 ABI。
- 共享契约：Framework 只导出当前持有者字段与 accessor，不从旧 rank 地址取值；可消费显式传入的已准备 decode buffers，但不得调用 `DecodeCudaGraphRunner.capture()` 或隐式触发完整模型 forward。需检查模型权重名、KV 64 对、req map、decode 输入及 output 当前 tensor 的身份、别名、范围、scope，缺项 fail closed；若未找到可无 capture 准备 buffers 的真实路径，明确报告为下一缺口。Runtime 的 v2 入口逐节点、逐字段要求当前 provider；公共结构只取代表 rank 的结构域。对旧 rank 参数、输出指针、generator ID、VMM base、函数 hash 一律拒绝继承。CPU 构造和负例不得调用 JSON fallback/`.ert` 或 native abort path。
- 可写白名单：Framework 独占 `ember/graph63_framework_resources.py`、`tests/test_graph63_framework_resources.py`、`docs/team/tasks/2026-11-30-s1-graph63-current-producer/framework-report.md`；Runtime 独占 `ember/current_v2_sections.py`、`tests/test_current_v2_sections.py`、`docs/team/tasks/2026-11-30-s1-graph63-current-producer/runtime-report.md`。其他文件、canonical 文档与对方文件只读。共享目录不是隔离 worktree，彼此不得撤销他人改动。
- 授权：在白名单内实现、CPU 测试、报告；不修改固定 fork/服务器、不 SSH/GPU、不提交发布。跨边界需求先报主 Agent。
- 验收：Framework 对当前 tensor 缺失/换代、别名、输出 owner 等负例拒绝且不调用 capture；Runtime 对合格 v2 结构及 11 sections 的字段/长度/关系进行严格 CPU 检查，合成小图 round trip，可对 graph 63 缺当前 provider 拒绝。若完整 11-section builder 超出本轮预算，交付可审查的严格 schema 与明确未实现部分，不用占位成功冒充完成。主 Agent 集成并独立复核。
- 实验假设：CPU-only，验证接口完整性和拒绝语义；不验证 GPU 正确性或性能。预算每专家一个有界实现轮次，失败无新信息两次即停并记录替代路径。
- 复评点：上阶段 Reviewer 结果、两个 CPU 切片验收后决定是否进入固定 fork 资源准备/实际 native producer。若真实 plan/activation/VMM/output 只能由目标完整 capture 或旧归档提供，停止该接缝改显式 Framework provider/局部 lowering。
- 清理：无 GPU 进程/预约；保留所有现有工作区文件。

## 主 Agent 验收记录

Framework 当前 tensor 适配器与 Runtime 受限 v2 11-section producer 已实现。Reviewer 复现并推动修复 Framework config 换代、Runtime extra 参数 gap/tail 与 owner 失效三处问题，复核后建议接受限定 CPU 合同；主 Agent 重跑 28 项相关 CPU 测试通过。Runtime 合成小图可 round-trip，真实 graph 63 因缺当前逐节点 provider 明确拒绝；peer push 参数、完整 output spec 绑定和 native 入口仍缺。见[集成记录](integration-result.md)及[独立审查](reviewer-report.md)。
