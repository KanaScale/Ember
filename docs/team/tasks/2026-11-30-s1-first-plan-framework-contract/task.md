# S1：graph 63 首次 FlashInfer plan 的 Framework 接缝合同

- 状态：CPU 只读合同审计中；不修改已冻结 GPU smoke 源码。
- 主 Agent：当前会话；Framework 专家负责固定 fork 的具体接线建议，后续 Reviewer 复核。不得再委派。
- 目标：将 [FlashInfer 0.7.4 研究](../2026-11-30-s1-flashinfer-plan-provider/researcher-report.md)落到固定 SGLang fork 的 batch1 首次 plan：列清输入播种、`capture_prepare(1,1)`、`ForwardContext`、stream/outer `graph_capture`、`init_forward_metadata_out_graph` 调用的最小安全顺序，说明哪些步骤可在完整 `torch.cuda.graph` 外独立运行、何处可能执行 forward 或通信副作用。设计 `AttentionPlanReceipt` 与 owner/stream 完成条件。
- 必要上下文：`AGENTS.md`、`docs/team/{README,project,status,interfaces}.md`、[研究报告](../2026-11-30-s1-flashinfer-plan-provider/researcher-report.md)、[live Ready 审计](../2026-11-30-s1-graph63-live-readiness/framework-report.md)、[owner pin 设计](../2026-11-30-s1-graph63-owner-pin/framework-report.md)。定向看固定 fork `decode_cuda_graph_runner.py`、`flashinfer_backend.py`、`input_buffers.py`、`parallel_state.py`、`full_cuda_graph_backend.py`。安装 FlashInfer decode 源取回副本 SHA `38fecaeff6eef57b2ea48fb8fe0bc06069970999c2edf34b1487ca0fc35edae3`。
- 可写文件：仅 `docs/team/tasks/2026-11-30-s1-first-plan-framework-contract/framework-report.md`。不改固定 fork、smoke/manifest/服务器/其他报告/canonical 文档；共享工作区不可回退他人改动。
- 验收：给出具体调用点、前后置条件、对模型活请求的隔离、已物化缓冲区/owner、stream event/sync、首次 plan 与 fast replan 的真实回执；指出独立 plan 仍未知的 GPU 行为与一次最小反证实验。明确不从 marker/wrapper 非空推断 Ready，不把外层 `graph_capture` 误认实际 CUDA capture。若需新的 Framework 代码入口，给出可写文件和 CPU 负例计划，不在本任务实现。
- 预算/停止：只读源码与有界 CPU 分析，不 SSH/GPU；如必须靠完整 forward/capture 或旧 rank 归档才能建立 plan，报告并停止该方案。按报告模板落盘，返回简短摘要，无子 Agent。
