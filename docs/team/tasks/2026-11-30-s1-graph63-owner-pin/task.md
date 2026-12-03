# S1：graph 63 当前资源排他租约与换代契约

- 状态：Framework 只读契约审计中；当前 smoke 的固定源码/manifest 不改。
- 主 Agent：当前会话；Framework 专家给出实际固定 fork 接缝，后续 Runtime/Reviewer 核验。不得再委派。
- 目标贡献：把 `Graph63FrameworkResources` 所需外部真实 pin 从抽象前提落到固定 SGLang fork 的 `ModelRunner`、权重、KV/req pool、decode buffers、FlashInfer state、shared output 和 communicator 生命周期。定义 rank/scope/generation、租约 acquire/release、storage 换代监测与 graph drain 顺序；显式指出首版应拒绝的重建/role switch/resize，而非以 PID 或 Python 强引用代替。
- 必要上下文：`AGENTS.md`、`docs/team/{README,project,status,interfaces}.md`、[当前 producer Framework 报告](../2026-11-30-s1-graph63-current-producer/framework-report.md)、[静态 startup 审查](../2026-11-30-s1-graph63-startup-smoke-entry/reviewer-report.md)、[live Ready 修正报告](../2026-11-30-s1-graph63-live-readiness/framework-report.md)。定向查看固定 fork 的模型/池/attention/communicator 更换入口与现有本地 `ember/graph63_framework_resources.py`；不扫所有历史。
- 可写文件：仅 `docs/team/tasks/2026-11-30-s1-graph63-owner-pin/framework-report.md`。不改固定 fork、smoke 脚本、manifest、服务器、其他报告或 canonical 文档；共享 workspace 含他人改动，不覆盖。
- 验收：报告列出每个 owner 的实际持有者、可能换代入口和如何拦截，给出最小实现 API、失败/关闭状态机、测试负例及性能成本；说明哪些对象仅能在 GPU 上确认 storage 与 native peer 生存期。分清本任务设计与已验证实现，不假定 output tensor 借用随 graph drain 结束。
- 预算/停止：只读源码和必要 CPU 解析，不运行 GPU/服务器；若固定源码缺少有效拦截点，标阻断并提出有界侵入点，不编造 pin。按报告模板落盘、返回简短结构化摘要。
