# S0/S1：资源物化、rank 函数与通信注册 CPU 闭环

- 状态：本轮三个优先契约与 CPU 集成交付完成、独立审查通过；S1 全阶段部分完成，剩余真实后端/全模型工作见整合验收。用户已授权推进 S0/S1，GPU 继续暂停。
- 主 Agent：当前 Chief Architect。执行：ember-framework、ember-runtime、ember-foundry-integration；后续独立 ember-reviewer。
- 位置：`D:\Ember`，分支 `feature/cross-rank-graph-template`，基线 `7d20f76` 加 7 个跟踪改动、44 个未跟踪文件。保留全部已有成果，不 reset/clean/覆盖同步。
- 必读：AGENTS.md、docs/team/project.md、status.md、interfaces.md、上一任务 `2026-11-30-full-model-binding-plan/plan.md` 与对应角色报告；本目录 `contracts.md`。
- 目标：固定 S0 来源清单/未知项；优先三个资源提供契约及 CPU 实现，接入一个不读旧非代表节点归档的 CPU 绑定与验证入口，显式报告仍缺真实模型 provider 的部分。不能用 mock 成功标记全模型 GPU 完成。
- 范围：CPU 代码、针对性测试、源码证据、文档；主 Agent 可只读 SSH/SCP 获取原始结果/源码身份，不启动任何模型、CUDA 或 GPU 查询/任务。不提交、不发布、不升级依赖，不启动子 Agent 的子 Agent。
- 共享契约：`ember/binding_identity.py` 的 BindingScope 由主 Agent 独占；资源目录/函数目录/通信 API 按 contracts.md。变更先向主 Agent提出，获协调后更新文档和调用方。
- 写权限：Framework 独占 `ember/resource_manifest.py`、`tests/test_resource_manifest.py`、本目录 `framework-report.md`；Runtime 独占 `ember/kernel_registry.py`、`tests/test_kernel_registry.py`、`runtime-report.md`；Integration 独占 `ember/collective_binding.py`、`tests/test_collective_binding.py`、`integration-report.md`。主 Agent 独占其他新增集成、来源审计模块、测试和 canonical 文档。Reviewer 只写 `reviewer-report.md`。
- 共享目录协作：所有人都不是代码库唯一工作者，不能撤销他人改动；无需 worktree，因为关键未跟踪源码不能假定被新 worktree 继承。
- 验收：CPU 正例能产生来自当前资源的不同 rank 参数/函数选择；负例拒绝 stale generation、wrong owner/device/context、错误 ABI、缺初始化/注册、越界、旧来源和缺 rank；失败回滚及显式释放。完整模型数据不足时精确标缺项，不能填零或透传旧参数。
- 预算：各执行专家一次实现＋测试＋最多两轮有新信息的修复；优先约 20 分钟交第一版。主 Agent 集成后独立审查、修复再回归；不为了预算结束未完成必要修复。
- 实验：本轮无 GPU 实验；CPU 用确定性 provider 和已有真实 ABI fixture，单项失败定位后修改，不反复运行无新信息测试。
- 停止/转向：真实 API/原始数据不可得时 fail closed、记录未知，继续其他 CPU 工作；不推测 opaque 字段。两次相同假设无新信息即停该路径。
- 报告：只写各自报告，返回约 8 行结构化摘要。资源清理：无 GPU 预约；清理自己 CPU 测试临时资源。

## 验收记录

- [S0 证据](s0-evidence.md)：原始 summary/provenance/release 已取回；实际工作文件哈希和环境元数据已固定；同一归档四 rank×64 图完整清点及二进制差异已独立复核。
- [整合验收](integration-result.md)：三 provider 与 CPU 计划/来源检查/事务/全组一致性集成；86 项相关 CPU 测试通过，后续清点 v2 的单项回归通过。
- [Reviewer 报告](reviewer-report.md)：五项 P2 已修复并复核，包括取消/清理重试、跨 rank 配方差异、同 scope 不同存储与 backend 状态；无剩余阻断本轮 CPU 机制的发现。
- 更新项目、状态、接口、ADR-004 和任务索引；旧 GPU 默认路径及既有工作区改动保留，无提交/发布/模型/GPU 实验。
- 不能宣布完整 S1 出口：真实模型资源、当前编译 loader、原生 registrar、剩余算子/优化状态及 Foundry 可执行归档生产器仍未接通；新 CPU 配方不是 `.ert`。
