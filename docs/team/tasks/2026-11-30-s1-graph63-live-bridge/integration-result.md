# S1 graph 63 live bridge：主 Agent 集成验收

- 日期：2026-11-30；范围为 CPU push-only TP4 gate 与只读 Framework/Runtime 接缝合同。
- 已实现并验证：`ember/push_group_ready.py` 对四 rank 各 129 次当前 push 配方做全组预检、当前 pack/owner/workspace 回执核对、一次性 build 回执/Ready/abort/close。独立 Reviewer 两项 P1 绕过已修复，原最小复现现在拒绝；`python -m unittest tests.test_push_group_ready tests.test_collective_binding -q` 由 Reviewer 和主 Agent 各运行一次，22 项通过。见 [Integration 报告](foundry-integration-report.md)、[独立审查](reviewer-report.md)。
- 已核证据：合格 h20 `foundry-operator-runtime-20261130b` 为 `.cugraph` v2，九份源码/接口文件 SHA256 与服务器记录匹配；`ops.so` SHA256 为 `49df293a...43310`。旧本地 direct-template 源与合格源码不同，已取回独立合格源副本，见 构建身份（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-foundry-v2-build.json`）。
- 设计，未实现：固定 fork 无完整 capture 资源准备、FlashInfer 独立真实 plan、全部 1,095 节点当前 rank 参数/函数/事件、v2 严格单图内存入口、output/generator/VMM 原生绑定、跨进程 push coordinator。参见 [Framework](framework-report.md)、[Runtime](runtime-report.md)。
- 验收边界：CPU `cuda` 标签和 provider 自报的布尔不证明设备状态；此 gate 不调用 CUDA、native registrar 或 transport。没有 GPU 模型输出、非代表 rank 免完整 capture/自身归档的证明，也没有启动或稳态收益。下一任务按 [ADR-006](../../decisions.md) 做当前资源来源和严格 v2 producer 的 CPU 切片，之后再考虑调度 GPU。
- 工作区：保留所有既有 dirty/untracked 文件，未提交、未清理；无本任务 GPU 预约/进程。
