# graph 63：静态 startup 的真实资源 Ready 接缝审计

- 状态：CPU 只读审计中；与已预约的 smoke 并行，不修改其源码身份。
- 主 Agent：当前会话；Framework 专家只读审计；后续按需要由 Reviewer 独立复核关键结论。不得再委派。
- 目标：定位固定 SGLang fork `b8eab207d843333be3a5a6739678dd59fe47e89a` 中 `EagerRunner(run_warmup=True)`、`DecodeCudaGraphRunner(..., prepare_graph63_static_only=True)`、FlashInfer decode plan 和 symmetric workspace finalize 的精确调用条件及 rank-local owner。给出可证伪的现场观测字段和最小后续 provider 契约，区分 Python 标志、实际调用与 native/设备 Ready。
- 必要上下文：`AGENTS.md`、`docs/team/{README,project,status,interfaces}.md`、[startup 审查](../2026-11-30-s1-graph63-startup-smoke-entry/reviewer-report.md)、[实验计划](../2026-11-30-s1-graph63-static-gpu-smoke/experiment-plan.md)。只读定向查看 `experiments/runs/sglang-foundry-dep-b8eab/python/sglang/srt/model_executor/runner/{eager_runner,decode_cuda_graph_runner}.py`、`model_runner_components/cuda_graph_setup.py`、FlashInfer backend、symm workspace 和调用方；不扫历史日志。
- 可写文件：仅 `docs/team/tasks/2026-11-30-s1-graph63-live-readiness/framework-report.md`。不得修改固定 fork、smoke 脚本、manifest、服务器、其他报告或 canonical 文档；共享工作区不可撤销他人改动。
- 验收：报告列出具体入口/条件/文件行、每项资源 Ready 所需的真实回执与 owner/generation；指出已能从静态 smoke marker 证明的内容、不能证明的内容，以及可在下一版受控实验中加入的最小计数/断言。若 source 不足以判定，标未知并说明最小 GPU 观测。不得把 warmup 标志当设备 Ready。
- 预算与停止：只读源码和必要的小 CPU 解析，不启动 GPU/服务器；发现真实路径与固定源码不符即停止推断并报告。报告按模板落盘，返回简短结构化摘要。
