# S1：FlashInfer 0.7.4 首次 decode plan 的 capture 外物化可行性

- 状态：只读研究中；GPU smoke 的冻结源码与预约不受本任务修改。
- 主 Agent：当前会话；Researcher 专家核验实际 fork 与官方原始来源；后续 Framework/Reviewer 根据结果确定最小实现。不得再委派。
- 目标：验证固定 h20 环境 `flashinfer-python==0.7.4` 下 batch1 decode wrapper 首次真实 `plan()` 能否在完整模型 CUDA Graph capture 外建立，及 `fast_decode_plan` 对 `_cached_module`/workspace 的前提。提出可证伪的最小 provider/现场观测，不把旧 capture 结果当当前 plan。
- 必读：`AGENTS.md`、`docs/team/{README,project,status,interfaces}.md`、[Framework live-readiness 报告](../2026-11-30-s1-graph63-live-readiness/framework-report.md)（其中 push graph-row 说法正在纠正，别沿用）、[静态准备审查](../2026-11-30-s1-graph63-startup-smoke-entry/reviewer-report.md)。定向查看固定 fork `flashinfer_backend.py`、`decode_cuda_graph_runner.py`；外部只依 FlashInfer 官方 0.7.4 源码、文档或发布内容，标清版本。
- 可写文件：仅 `docs/team/tasks/2026-11-30-s1-flashinfer-plan-provider/researcher-report.md`。不改代码、smoke/manifest/服务器或 canonical 文档，不运行 GPU；共享目录含他人改动，不撤销。
- 验收：列出首次 `plan()` 调用链、所需 current buffer/owner/形状/stream 状态、哪些步骤需设备实际执行，说明 capture 外物化的可行或未知条件；提供一个固定版本、batch1、单变量的 GPU 反证实验与停止条件。区分官方 API 保证、源码事实和推断；不为逐时延微调而重复旧失败。
- 预算/停止：只读定向研究，必要外部来源仅官方/原始代码；版本对不上即标未知并停止外推。报告落盘、返回简短结构化摘要，无子 Agent。
