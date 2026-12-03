# graph 63 静态准备：主 Agent 验收

- 日期：2026-11-30；接受固定 fork **opt-in CPU 接缝**，不接受模型免 capture 或图可执行结论。见[Framework 报告](framework-report.md)、[独立审查](reviewer-report.md)。
- 已改：嵌套干净基线 `b8eab207d843333be3a5a6739678dd59fe47e89a` 的 `DecodeCudaGraphRunner` 新增 `prepare_graph63_static_only=True`，在 attention graph state、静态 decode buffers 和 registry 建成后跳过末尾完整 `capture()`；默认参数保持原捕获路径。只允许固定 Qwen3 BF16、TP4/PP1/DP1、无额外 attention 并行、LoRA/量化/overlap、full decode backend、disable padding，并要求 bucket 列表含 batch1；旧实验的 1..64 列表可原样保留，不由 opt-in 缩小 max_bs。必要 owner/FlashInfer graph state 不齐拒绝；未捕获对象的普通 `can_run_graph`/`execute` 拒绝。
- 审查修复：最初仅检查 buffer 指针而误报 prepared，后加 model/KV/req/logits owner 与 FlashInfer indices/workspace/indptr/last-page 基础状态检查；再补固定配置 gate。Reviewer 复核通过；主 Agent 执行 `python -m unittest tests.test_graph63_capture_free_prep tests.test_graph63_framework_resources tests.test_current_tensor_resources -q`，17 项通过；嵌套 fork `git diff --check` 通过。
- 限制：测试 AST 提取隔离方法，没有运行完整 SGLang constructor。正常 `capture_decode_graph` 仍构造默认 runner，故正常服务器启动仍完整 capture。直接 opt-in 构造跳过 runner 自身 `warmup()`；若未来在正常 `capture_cuda_graphs` 路径接线，源码先建 `EagerRunner(run_warmup=True)`，它已调用 `warmup()`/symmetric workspace finalize，但实际回执和是否发生 autotune dummy forward 尚未验证。FlashInfer wrapper/真实 plan、图内 activation/VMM、真实 owner pin、模型输出均无证明。静态 owner 元组只是一份身份快照，不是排他租约。
- 下一步：独立实验入口接线并把不做完整 forward/capture 的资源 warmup 与 plan 准备拆明；在确有可证伪 GPU smoke 脚本后按 `gpu-scheduler` 预约。不能把该 CPU 接缝的构造时间外推为实际模型启动收益。
- 工作区：嵌套 fork 有本任务未提交 diff，主仓既有 dirty/untracked 保留；未提交/发布或运行 GPU。
