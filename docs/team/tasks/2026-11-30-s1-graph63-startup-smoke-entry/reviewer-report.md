# S1 graph 63 startup smoke entry / 独立 Reviewer 结果

- 状态：独立审查与固定 bucket 修复复核完成；**建议接受本地 CPU 实验入口**，GPU/模型执行仍待验证。
- 结论：仅精确环境值 `EMBER_GRAPH63_STATIC_PREP_SMOKE=1` 进入 one-use 静态入口；正常 startup 先建 `GraphSharedOutput`、再 `EagerRunner(run_warmup=True)`，随后在固定 1..64 decode buckets、Qwen3 BF16 TP4 条件下构造 opt-in runner，finalize 成功后单独保存 owner。`GraphCapture.decode.runner=None` 使普通 decode 走 eager，且未捕获实例自身拒绝 replay。缺席 env 的默认路径仍完整 capture；显式 `0` 仅额外输出对照 marker。
- 改动：仅写本 `reviewer-report.md`；未修改固定 fork、主仓测试、专家报告或 canonical 文档。
- 验证：`python -m unittest tests.test_graph63_startup_smoke_entry tests.test_graph63_capture_free_prep -q` 10 项通过；嵌套 fork `git diff --check` 通过。原 `[1,2]` bucket 反例修复后拒绝，1..64 接受。CPU 测试 AST 提取实际函数并以 fake 依赖执行；未导入完整 SGLang、SSH、CUDA、模型或 GPU。
- 证据：嵌套 fork `b8eab207d843333be3a5a6739678dd59fe47e89a` 的 `model_runner_components/cuda_graph_setup.py`、`model_runner.py`、`runner/decode_cuda_graph_runner.py` 实际 diff；`tests/test_graph63_startup_smoke_entry.py`、`tests/test_graph63_capture_free_prep.py`；固定 launcher 与 scheduler/eager/backend 源码。
- 契约影响：marker 的 capture 次数只计 `DecodeCudaGraphRunner.capture()` Python 入口，包含失败尝试；`eager_warmup_invoked` 只是 `_kernel_warmed_up` 标志，不能证明 native workspace/plan Ready 或“全启动零 forward”。真实 smoke 需独立观测 Forward/FlashInfer/通信、文件访问与当前 owner。
- 计划复评：可准备有界 GPU smoke 脚本并先经调度预约；应先证明正常启动在四 rank 可达、decode capture 入口 0 vs 对照 1、eager 输出正确及真实 plan/workspace 状态，再决定是否扩展 producer/native。若 opt-in 仍触发完整模型 capture 或无法准备 plan，停止此接缝并改方案。
- 独立核验：Reviewer 检查源码调用顺序、默认/opt-in 状态、scheduler 的 eager fallback、post-capture KV 条件与 per-rank marker；替代解释是隔离 fake 通过但服务器安装态、CUDA 初始化或预热副作用不同。
- 资源清理：未启动 GPU、预约、SSH 或后台进程；不适用。

## 路径与状态审查

`capture_cuda_graphs` 的新布尔参数默认 `False`，仅 opt-in 时进入 `_capture_graph63_static_smoke`。预检在分配前拒绝非 CUDA、draft/spec、非最终 decode capture、prefill graph 未禁、`post_capture_active`、重复 owner/尝试等；随后依次创建共享 output、`EagerRunner(run_warmup=True)`、执行原前置 memory budget、确认 prefill 仍是 eager runner、构造 static-only decode runner、finalize，最后发布 `graph63_static_decode_runner`。任何构造/finalize 异常将 owner 清空、phase 标 `failed`，attempt 维持 1，重复进入被拒绝。后置 `prebuild_deepep_v2_buffer`/marker 异常也清空 owner 并上抛；没有半发布可重试的静态实例。`init_decode_cuda_graph`、`ensure_decode_cuda_graphs`、模型更换、内存池/attention backend 重建和 post-capture resize 均有 active/attempt guard；这只是所列调用点的 fail closed 防护，尚无可覆盖任意内部 tensor/plan 变更的 owner pin。

正常 scheduler `init_model_worker` 在 `init_all_cuda_graphs()` 后仅于 `token_to_kv_pool.post_capture_active` 为真时调用 `post_capture_resize_kv_pool()`；静态预检已拒绝这个条件，因此固定 opt-in 不应在该 scheduler 分支被自身 guard 必然阻断。`ModelRunner._forward_raw` 的 decode 图路径要求 `decode_cuda_graph_runner` 非空且 `can_run_graph`；此入口返回的 `GraphCapture.decode.runner=None` 使 decode 请求转到 `eager_runner.execute()`。CPU 测试确认 `decode_cuda_graph_captured=False` 与捕获 bucket 列表为空、独立静态 owner 保留；真实 request 输出尚未验证。

`DecodeCudaGraphRunner.capture()` 在入口递增 `graph63_decode_capture_calls`，与单次调用的 64 个 bucket/逐 shape capture 数不同；失败也递增。隔离测试分别验证两次成功加一次异常得到 3，默认 startup fake 的 marker 为 1，opt-in fake 为 0。日志包含 `tp_rank/gpu_id`、目标 batch/完整 bucket、phase/attempt、capture 标志与入口次数，适合四 rank 原始日志对照；但不能从次数 0 反推没有 eager warmup dummy forward、prefill 图、FlashInfer plan 或任何其他捕获。显式 `0` 输出对照 marker，未设置 env 的普通启动无新 marker。

## 初审发现：固定 graph63 bucket 身份过宽（已修复）

旧 `_validate_graph63_static_bucket` 只要求 bucket 集合含 batch 1；`[1,2]` 也可标为 graph63 static prepared，而固定 launcher 的 `tp4-boundary` 配置是 1..64。Framework 已改为 `tuple(capture_bs) == tuple(range(1,65))` 且 decode/width 1；Reviewer 原反例复跑：2 个 bucket 报 `ValueError: graph 63 static-only preparation requires decode buckets 1..64`，精确 1..64 接受，新增 CPU 负例。decode runner 的前置 gate 还明确要求 full backend、disable-padding、无 LoRA/量化/spec/compile/overlap、DP/attention-DP/CP/DCP=1，减少将其他图结构误认本 oracle 的风险。真实服务器配置、model artifact 与 binary/overlay 身份仍需 smoke 现场记录。

## 证据边界与下一步

- `EagerRunner(run_warmup=True)` 在 decode runner 构造前运行。`BaseRunner._warmup()` 会准备通信资源并 finalize symmetric workspace，但可能触发 autotune dummy forward；若 `_kernel_warmed_up` 已为真也可能跳过部分工作。marker 不是 workspace finalized、peer visible 或独立 attention plan 的证明。真实提供者需要取设备/进程回执，不能把 Python 标志直接注入 `PushWorkspaceReceipt`。
- 当前本地 opt-in diff 尚未部署到 h20。固定服务器源/dirty overlay、Foundry v2 so、启动脚本与 archive 的来源须在实验前核对并用隔离路径合并，不覆盖服务器已有改动；同机脚本应记录真实 import 路径、版本/哈希、capture/forward/plan/workspace 调用和受控输出。`graph63_static_decode_runner` 仅供实验检查，不能当作已捕获 CUDA graph 或全模型当前绑定。
