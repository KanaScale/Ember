# 2026-11-30-full-model-binding-plan：全模型共享模板缺口与分阶段验收

- 状态：完成路线梳理与独立审查；仅研究与文档，GPU 暂停。
- 主 Agent：当前 Chief Architect；执行：ember-runtime、ember-foundry-integration；独立审查：ember-reviewer。三种注册角色均通过当前工具 `agent_type` 实际调用完成。
- 目标：从当前工作区明确共享 Graph Template + 当前 rank 全模型绑定仍缺的依赖、契约、任务顺序、反证与验收；不实现新路径、不运行 GPU、不访问服务器或启动模型。
- 工作位置：`D:\Ember`；`feature/cross-rank-graph-template`；HEAD `7d20f76c7e342db1acba2304c2a3660bff3409ce`。已有 7 个跟踪修改、39 个未跟踪文件，包含关键实现；不得覆盖/清理，不能仅看 HEAD。
- 必读：`AGENTS.md`、`docs/team/project.md`、`docs/team/status.md`、`docs/team/interfaces.md`、`docs/experiments/2026-11-30-operator-binding-checkpoint.md`。
- 已有工作：六类算子指定版本模型验证；一次遍历 C++ 优化仅 CPU 编译；远端完整 summary 未本地归档；当前不得新增模型正确性或收益结论。
- 版本核对：审查本地 dirty/未跟踪源码；远端 fork/overlay/build 当前身份未重新验证，依 checkpoint 标明历史身份。无需追新上游。
- Runtime 子任务：核对 `ember/direct_template.py`、`ember/gemm_binding.py`、`ember/gemm_calls.py`、`experiments/direct_template_reader.inc`、`experiments/gemm_resource_view.cpp` 及相关 CPU 测试。输出实际支持范围、旧归档/函数/节点元数据依赖、一次遍历风险与必须补齐的 Runtime 契约/验收。
- Integration 子任务：核对 `experiments/prepare_gemm_binding_model.py`、`bind_model_gemm_calls.py`、`run_gemm_binding_model.py`、`trace_model_gemm_calls.py`、`run_gemm_call_export.py`、`foundry_tp4_pull_probe.py`、`run_sglang_foundry_tp2.py` 及通信恢复契约。输出 SAVE→候选→LOAD 全流程残留 capture 依赖、Framework 资源提供方、通信/attention/编译资源/事件缺口及可观察验收方式。
- 可写白名单及唯一写入者：Runtime 只写本目录 `runtime-report.md`；Integration 只写 `integration-report.md`；Reviewer 只写 `reviewer-report.md`；主 Agent 写 `task.md`、`plan.md` 并维护 canonical 状态/任务索引。其他文件只读。
- 共享契约：此次只提出契约，不修改实现/接口签名；专家报告区分源码事实、历史验证、设计建议、未知项，带可定位源码证据。
- 授权：本地只读调查、指定报告写入；不提交、不发布、不跑 GPU、不 SSH、不继续委派。你们不独占工作区，不撤销他人修改。
- 验收：依赖清单覆盖全模型与非 kernel 元数据；每阶段有前置条件、责任者、交付物、CPU/GPU 门槛、停止条件；明确至少一个非代表 rank 的证明与所有目标 rank 的最终验收差异。
- 验证计划：本轮源码证据核对、独立文档审查、链接检查。未来模型验证另获 GPU 恢复授权，并先预约。
- 实验假设/主要变量：本轮无实验；未来实验须逐阶段单独定义，不把 CPU 静态检查记为模型证据。
- 预算：每位专家一次有界源码审计及至多一次补充；约 15 分钟，不扫全部历史；报告约 150 行以内、返回约 8 行摘要。
- 停止条件：无法本地确认的远端细节标未知，不启动实验补证；发现方向性矛盾反馈主 Agent；同假设不反复试探。
- 复评点：两份审计后形成主方案；独立 Reviewer 检查阶段是否真能消除依赖及性能归因；主 Agent 整合关闭。
- 清理：本轮无预约与作业；暂停时保存文档，不安排后续自动任务。

## 主 Agent 验收记录

- 已整合 [Runtime 报告](runtime-report.md)、[Integration 报告](integration-report.md)，产出 [分阶段方案](plan.md)。
- [Reviewer 独立审查](reviewer-report.md) 建议接受，无剩余阻断项；“未解释字段数量为零”和同进程资源重建/拒绝边界两项建议已落实。
- 主 Agent 核对声明式模板、attention 资源准备与既有收益/停止记录，并对照 CUDA/FlashInfer 官方 API 约束；现行公开文档未被当作远端已验收版本。
- 检查本轮文档本地链接、交付时 git 状态；生产代码与已有修改保留。未运行 CPU 回归、SSH、GPU 或新模型验证。
- 更新 `docs/team/status.md` 与任务索引；没有修改既有接口为已实现状态，也没有新增已采纳实现 ADR。
- 遗留：远端完整 summary/provenance/当前构建身份仍待取证；S0 精确节点清单及 S1–S4 实施验收为后续工作。本轮完成不解除 GPU 暂停。
