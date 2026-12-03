# S1 graph 63：固定 fork 无完整 capture 的静态资源准备

- 状态：固定 fork opt-in 静态准备 CPU 切片经修复和独立审查通过；正常启动接线、warmup/plan/GPU 未完成。
- 主 Agent / 执行 / 独立审查：当前主会话；本轮新建 Framework Custom Agent；后续 Reviewer。
- 目标贡献：让固定 SGLang fork 在 Qwen3 decode runner 构造后、完整 `capture()` 前交出 graph 63 静态 decode buffers 与 attention graph state，使 Framework 当前来源适配器有实际可调用的前置准备点。此任务不声明 FlashInfer plan 已独立完成或图已可执行。
- 工作位置：`D:\Ember`；嵌套固定 fork `experiments/runs/sglang-foundry-dep-b8eab` 已只读核为 clean，HEAD `b8eab207d843333be3a5a6739678dd59fe47e89a`。主仓分支 `feature/cross-rank-graph-template`、HEAD `7d20f76c7e342db1acba2304c2a3660bff3409ce`，已有大量 dirty/untracked，禁止清理/覆盖。
- 必读：`AGENTS.md`、`docs/team/{README,project,status,interfaces}.md`、[Framework 接缝调查](../2026-11-30-s1-graph63-live-bridge/framework-report.md)、固定 fork decode runner/base runner/capture 调用方及 FlashInfer state/plan；不扫描无关历史。
- 集成版本：固定 fork commit 如上；服务器当前安装和 overlay 本任务不更改，实际同步/测试前重新核对；h20 Foundry 合格 v2 build 不在本任务改动范围。
- 契约：默认构造行为必须保持现有完整 capture。仅显式 opt-in 可停在 graph state、static buffers、registry 都就绪的边界；不得在 opt-in 路径运行完整模型 forward/capture。暴露可验证的 `prepared`/bucket/owner 身份，且不能让未捕获 runner 被普通 replay 路径当作已捕获图。FlashInfer wrapper 的真实 plan 另设实验验证，不能以 wrapper 创建视为已 plan。缺必要配置或资源明确失败。任何真实 owner pin/epoch 只能在覆盖 model replacement、KV resize、decode recapture、plan 和 output owner 换代时才声称有效；若本轮无法安全提供，报告留缺口。
- 可写白名单：Framework 独占固定 fork `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py`、新文件 `tests/test_graph63_capture_free_prep.py`（主仓）以及本任务 `framework-report.md`。不得改其他 fork 文件、服务器、canonical 文档或其他专家报告。共享工作区不是隔离 worktree，不撤销他人改动。
- 授权：白名单代码/CPU 测试/报告；无 SSH/GPU/提交/发布/再委派。跨边界需主 Agent 决策。
- 验收：默认调用路径源码/测试保持 capture；opt-in 构造在 capture 之前形成静态 buffers/registry 与一个可拒绝普通 replay 的状态。CPU 验证应实测调用路径或针对可隔离 helper，不以只检查源码文本替代行为；若因依赖无法运行，标未验证并给最小 GPU smoke 方案。不得把本地 compileall 当模型正确。
- 实验假设：本地 CPU 合同为“构造前半段已有所需静态资源，尾部 capture 可以 opt-in 跳过”；反证为前半段自身隐式触发完整 forward/capture 或缺 plan 导致资源无效。唯一变量为是否执行构造尾部完整 capture，后续 GPU smoke 固定版本/模型配置/初始化时序并用服务器脚本记录是否发生完整 capture 与实际 tensor/plan 状态。未预约前只做 CPU。
- 预算：一次小 patch 与一轮必要修复；不能在同一假设无新证据反复试。复评点：CPU 独立审查后决定 scheduler/GPU smoke；若需改更广固定 fork 接口，先回报主 Agent扩任务。
- 清理：无本任务 GPU 作业/预约；保留嵌套 fork及主仓的既有文件。

## 主 Agent 验收记录

Framework 在固定 fork `DecodeCudaGraphRunner` 增显式 `prepare_graph63_static_only=True`，默认仍完整 capture；限定 Qwen3 BF16 普通 TP4、原 1..64 bucket、FlashInfer/full/padding/LoRA/量化等固定配置，静态 owner/graph state 不全则拒绝，未捕获对象拒绝普通 replay。Reviewer 复现并推动修复资源缺项误报 prepared 和配置漂移，复核建议接受限定 CPU 切片；主 Agent 重跑 17 项相关 CPU 测试及 nested fork `git diff --check` 通过。隔离 AST 方法测试没有运行真实 SGLang constructor；正常 `capture_decode_graph` 仍不传 opt-in。见[集成记录](integration-result.md)和[审查](reviewer-report.md)。
