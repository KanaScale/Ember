# graph 63：正常 startup 的 opt-in 静态准备实验入口

- 状态：进行中；本地 CPU 合同先行，GPU smoke 单独预约后执行。
- 主 Agent / 执行 / 独立审查：当前主会话；本轮已重建的 Framework Custom Agent；后续独立 Reviewer。专家不得再委派。
- 目标贡献：让固定 fork 的正常 `capture_cuda_graphs` 路径在明确实验 opt-in 时创建 graph63 静态准备 runner、保留其 owner 供检查，并返回无 decode graph 的状态，使非代表 rank 的首次真实模型资源/FlashInfer plan smoke 可运行。默认路径保持原完整 capture。
- 工作位置：`D:\Ember`，嵌套 SGLang fork HEAD `b8eab207d843333be3a5a6739678dd59fe47e89a`，现有本任务链未提交 opt-in diff；主仓大量 dirty/untracked，禁止 reset/clean/覆盖。服务器安装/overlay 尚未核实，不自动部署。
- 必读：`AGENTS.md`、`docs/team/{README,project,status,interfaces}.md`、上轮 [opt-in 验收](../2026-11-30-s1-graph63-capture-free-prep/integration-result.md)、固定 fork `model_runner_components/cuda_graph_setup.py`、`runner/eager_runner.py`、`model_runner.py` 与 `runner/decode_cuda_graph_runner.py`。正常 startup 先建 `EagerRunner(run_warmup=True)`，再 decode capture；eager warmup 可能有 autotune dummy forward，不能当无 forward 保证。
- 共享契约：实验 opt-in 需显式、默认关闭，只有固定 graph63 配置可达；经 `capture_cuda_graphs` 先建 eager runner/warmup，再用 `DecodeCudaGraphRunner(..., prepare_graph63_static_only=True)`，将静态实例保存在独立字段，不作为 `decode_cuda_graph_runner`/`GraphCapture.runner` 发布；`decode_cuda_graph_captured=False`，普通请求走 eager。禁止任何旧 rank 归档/`.ert` fallback 作为该入口输入。若 recapture/role switch/模型更新遇到活跃静态实例，明确 fail closed 或先 drain/释放，不能重复创建/误标已 captured。异常不能留下半发布实例。为服务器可独立审计，`DecodeCudaGraphRunner.capture()` 入口在 `model_runner.graph63_decode_capture_calls` 单调加一（默认和 opt-in 两 arm 均计），startup 结构化 marker 报告该值；forward/plan/workspace 计数若无观测保持未知，不把标志当作这些调用的证明。
- 可写白名单：Framework 独占嵌套 fork `python/sglang/srt/model_executor/model_runner_components/cuda_graph_setup.py`、`python/sglang/srt/model_executor/model_runner.py`、`python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py`（仅 capture 计数所需小改）、主仓 `tests/test_graph63_startup_smoke_entry.py` 与 `tests/test_graph63_capture_free_prep.py`（仅计数负例）、本任务 `framework-report.md`。其他 fork、Runtime/Integration、canonical 文档不可写。共享目录不隔离，不撤销他人改动。
- 授权：白名单代码/CPU 测试/报告；无 SSH/GPU、提交发布、再委派。跨边界先向主 Agent 提案。
- 验收：默认 capture 调用和标志不变；opt-in 从正常 startup 调用链可达，保留 static owner 而 decode runner 为 None/captured false，未捕获对象不能 replay；错误配置、重复进入、异常半发布拒绝。CPU 测试尽量实测可隔离 helper/调用链；若完整 SGLang 依赖不能本地导入，报告标记未验证部分及 GPU smoke 最小步骤。编译/AST 不算模型正确性。
- 实验假设：显式实验开关能在 eager warmup 后跳过 decode 完整 capture，同时使静态 buffers/graph state 可观察；反证为 startup 前置路径仍触发完整 capture、静态实例无法保存或请求误走 graph。唯一主要变量为该 opt-in；后续 GPU smoke固定 fork、模型、64 bucket、Foundry build 身份与启动路径，服务器内记录 capture/forward/workspace/plan、输出和文件访问。未预约前不运行 GPU。
- 预算：一个小调用方 patch 与一次必要修复；两次无新信息失败即停并改实验入口。复评点：独立审查后决定是否准备 GPU 脚本并申请调度。清理：无本任务 GPU 作业/预约；保留用户文件。

## 主 Agent 验收记录

待实现、验证和审查。
