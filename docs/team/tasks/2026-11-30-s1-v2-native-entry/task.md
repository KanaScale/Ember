# S1：合格 Foundry v2 的严格单图内存入口设计

- 状态：CPU 只读设计审计中；不修改已预约 graph 63 smoke 的源码身份。
- 主 Agent：当前会话；Runtime 专家审计；后续 Integration 核对、Reviewer 独立审查。不得继续委派。
- 目标贡献：为 [ADR-006](../../decisions.md) 的 11-section `CurrentV2SingleGraph` 设计可实现的 native 单图内存入口，明确如何绕开 `start_graph_builds_impl(json_paths)` 的目标 rank `.ert/.cugraph` 查找与 JSON fallback、在旧 `abort()` hook 前做可恢复的全部严格预检、保持 tensor/output 和 CUDA graph 资源生命周期。只针对固定 graph 63 首候选，不声称全模型已绑定。
- 必要上下文：`AGENTS.md`、`docs/team/{README,project,status,interfaces}.md`、[当前 producer 验收](../2026-11-30-s1-graph63-current-producer/integration-result.md)、[push 接线验收](../2026-11-30-s1-graph63-push-producer/integration-result.md)、合格 v2 身份（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-foundry-v2-build.json`）。定向查看该证据目录 `qualified-v2-source/` 中实际 v2 reader/graph/hook 源及本地 `ember/current_v2_sections.py`，不要把本地 v3 only Foundry 实现当 v2。
- 可写文件：仅 `docs/team/tasks/2026-11-30-s1-v2-native-entry/runtime-report.md`；不改代码、固定 fork、server、smoke、manifest、其他报告或 canonical 文档。共享工作区含他人 dirty 文件，不撤销。
- 验收：报告给出实际 v2 函数/结构/行证据、建议新 API 与参数及错误模型、host bytes/owner/output 借用期限、DAG/PDL 和函数/ABI 预检位置、11 section 与单图的边界，列出能做的 CPU 测试与需要真实 GPU 的验证。指出现有 v2 源无法确认的内容及最小补证。失败时不能 fallback 到旧 rank 节点归档。
- 预算/停止：只读定向源码；不运行 GPU/服务器，不大规模重构。发现证据与 qualified v2 不一致即停并报告，不以 v3 推断。按报告模板落盘，返回简短结构化摘要。
