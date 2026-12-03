# S1：首次 plan 的启动排他 owner 与 float workspace 零化接缝

- 状态：Framework 只读审计完成，按用户指令暂停；待独立复核，非真实 lease 或 GPU Ready。
- 主 Agent：当前会话；Framework 专家独占报告，Reviewer 后续独立复核。不得再委派。
- 目标贡献：消除已审查 [CPU plan 候选](../2026-11-30-s1-first-plan-cpu-provider/framework-report.md)的两项真实接线阻断：`graph63_owner_manager` 不存在、FlashInfer float workspace 首次零化没有同 storage/stream/generation 回执。确定在固定 Qwen3 BF16 TP4 startup 的哪个同步独占阶段可安全建立一次性探针 lease 与零化回执，以及哪些 mutator/异常必须关口。此任务只定可实施接线，不声称通用在线 owner pin。
- 工作位置：`D:\Ember`，固定本地 SGLang fork `experiments/runs/sglang-foundry-dep-b8eab` HEAD `b8eab207d843333be3a5a6739678dd59fe47e89a`，其三文件 startup opt-in dirty 与已审 patch 相同；只读。服务器已冻结 smoke clone 与其他 dirty/untracked 不动。
- 必读：`AGENTS.md`、`docs/team/{README,project,status,interfaces}.md`、[owner pin 跨层设计](../2026-11-30-s1-graph63-owner-pin/framework-report.md)、[Owner Reviewer P1](../2026-11-30-s1-graph63-owner-pin/reviewer-report.md)、[plan 合同/审查](../2026-11-30-s1-first-plan-framework-contract/reviewer-report.md)、[本地候选/审查](../2026-11-30-s1-first-plan-cpu-provider/reviewer-report.md)。定向读 `model_runner.py`、`cuda_graph_setup.py`、`decode_cuda_graph_runner.py`、`flashinfer_backend.py`、workspace 分配、scheduler 启动及可能的 memory saver/checkpoint 入口。
- 可写白名单：仅本任务 `framework-report.md`；源码、测试、canonical 文档、服务器只读。共享工作区其他 Agent 编辑不可回退。
- 验收：给出正常 startup 的实际时序、模型加载/后变换、eager warmup、静态 runner 构造、首请求接入点；提出只用于无活请求的 one-shot probe 的独占 CM + **同步** `assert_first_plan_current` 最小签名、owner 集合和退出/异常处理。列出 workspace `torch.empty`/global buffer 来源、当前 storage/size/device 取值、在何处零化且记录同 stream completion event、复用/换代/并发使用时的拒绝。查清哪些状态可从现有源码证明，哪些需 GPU 现场反证；不把普通 Python 强引用或零化标志冒充强 pin。给出最小代码白名单和 CPU 负例、启动后的停用 worker 门槛。若没有可证明的排他窗口或 workspace 所有权，报告具体阻断和替代接缝，不继续提模糊 token。
- 假设/反证：正常 startup 存在请求进入前的同步独占窗口，可以安全建立一次性 plan 探针前置。若 eager warmup/异步后台或共享 workspace 可能在此窗口并发变动且不可 gate，则该假设失败，改专属 workspace 或更早 Framework 初始化接口。
- 预算/停止：有界本地源码调查，无 SSH/GPU/模型/部署、不改候选补丁；一个报告后复评是否值得 CPU 接线。报告按模板落盘，只返回简短结构化摘要。

## 主 Agent 收件记录

[Framework 报告](framework-report.md)将最晚的无事件循环请求接入点定位到 `Scheduler` 构造完成、发送 init info 前；指出 shared `torch.empty` float workspace 的首次零化必须在 backend 得到 buffer 后、任何 wrapper/eager warmup 前取得同 storage/stream 回执，晚于 warmup 的清零不能补证首用。报告还列 one-shot 独占 manager、同步 `assert_first_plan_current` 与失败后 worker 初始化停用的接线范围。当前仅源码推论，未独立审查、实现或设备验证；用户要求收尾后暂停，主 Agent 暂不委派下一步。
