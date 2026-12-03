# S1 单 decode bucket：graph 63 当前来源覆盖

- 状态：本轮离线审计完成且经独立核验；当前 rank provider 与 producer 待实现，不恢复旧 rank 归档路径。
- 目标：固定 Qwen3-32B BF16 TP4 的 `graph_63_FULL_t1_r1_UX_pcN`，用代表 rank 0 的旧归档**仅作 oracle**，列出每类节点/参数、函数、输出、allocator/generator、attention plan/workspace、通信注册与当前进程 provider 的一对一覆盖或缺项；给单图新 producer 的最小输入和 CPU 拒绝门槛。
- 当前来源：本地 `experiments/results/h20-2026-11-30-s1-single-bucket-oracle/` 包含代表 rank 0 的 JSON、`.cugraph` 与 `ember-gemm-calls-63.json`；三者 SHA256 已分别与 S0 inventory/本轮真实 parser 样本匹配。内容含历史 rank 0 地址，只能用于离线对照，不能作为非代表 rank 输入或复制进新 producer。
- shape 边界：S0 inventory 显示 graph 63 是 batch 1、129 个 push kernel，**没有 pull**；选择它作为较少注册变量的首图。graph 25 是 batch 39、129 个 pull kernel，须作为后续独立 pull/新表门槛。graph 63 的成功不能归为 graph-table pull 注册成功。
- 固定接口与设计：`docs/team/tasks/2026-11-30-s1-real-providers/{s1-contract,integration-result,reviewer-report}.md`、`docs/team/interfaces.md`、实际固定 SGLang/Foundry 源码。先确认源版本/dirty；未知写未知。
- Framework 专家：只读分析当前 model/KV/FlashInfer/输出/activation/allocator 资源在 graph 63 的取得时序与缺项，量化能从 `CurrentTensorResources` 登记的根/alias；只写 `framework-report.md`。
- Runtime 专家：只读分析 graph 63 的 node/edge/函数/参数/辅助元数据，以及从 `RepresentativeGraphStructure` 与当前 provider 到 Foundry 可执行单图所缺的具体 ABI/producer 接口；只写 `runtime-report.md`。
- Integration 专家：只读核对 graph 63 **push-only** 的当前 communicator/push slots/epoch/全组 Ready 接缝与初始化时序；区分其与 `GroupRegistration` 的 pull-only 门禁，给单图首候选必要的跨 rank 条件和失败撤销。只写 `integration-report.md`。
- 主 Agent：协调两份报告，维护 `coverage.md` 与 canonical 文档；之后独立 Reviewer 对照原始样本审查。专家不修改生产代码，不 SSH/GPU，不继续委派，不撤销共享工作区改动。
- 验收：给出每类节点数量与证据路径、来源状态（现有当前 provider / 需要新增 provider / 仅旧 capture oracle）、一个可证伪单图路径；不能把旧 rank0 参数复制成目标 rank 绑定。缺信息必须明确，不能填猜测值。结合 CPU parser 和静态源码，不得声称 GPU 正确。
- 停止条件：若 attention plan、allocator/VMM 或输出 ABI 仍只能靠目标 rank full capture/节点归档获得，停止实现兜底并提出显式接口或局部 lowering 的替代边界；同一假设两次无新证据失败不重试。
- 实验安排：本任务不申请 GPU。后续候选完整且 CPU 缺项门禁通过时，另写可证伪假设、唯一变量、构建身份、输出/计时边界，重新查询并预约 GPU，先单图正确性再模型收益。

本轮结果：[覆盖矩阵](coverage.md)汇总三位专家报告，[独立审查](reviewer-report.md)复核原始 oracle、push 参数与版本边界。graph 63 不产生 pull table；首图还缺 push-only 全组 Ready、实际当前资源/ABI 与 v2 新 producer，不能用现有 pull 组门禁冒充。
