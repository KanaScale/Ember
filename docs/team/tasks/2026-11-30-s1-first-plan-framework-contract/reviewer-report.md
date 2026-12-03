# S1 graph 63 first-plan / Reviewer 独立审查

- 状态：设计需修改；固定 fork 与已取回 FlashInfer 0.7.4 Python 源码只读核验完成，provider 与 GPU 行为未验证。
- 结论：`capture_prepare(1,1)` 到 `init_forward_metadata_out_graph(..., in_capture=True)` 是可试验的首次 plan 接缝；所读固定路径在 plan 前没有显式模型 forward。外层 `graph_capture` 仅切流及通信状态，实际 CUDA capture 在 `FullCudaGraphBackend.capture_one` 内，且它先做两次完整 forward。以下回执和失败边界修订前，不建议称 plan Ready。
- 改动：仅本审查报告；未修改固定 fork、实现者报告或任务外文件。
- 验证：只读核对固定 fork `decode_cuda_graph_runner.py:1286-1452,1499-1550,1612-1660`、`parallel_state.py:647-708,2332-2356`、`full_cuda_graph_backend.py:134-142,181-225`、`flashinfer_backend.py:497-514,879-984,1971-2093`；已取回 `flashinfer-0.7.4-installed-decode.py` SHA256 为 `38fecaeff6eef57b2ea48fb8fe0bc06069970999c2edf34b1487ca0fc35edae3`。未运行 CUDA/GPU，不能从 Python 源码断言 native 扩展或设备行为。

## 发现与最小修订

1. **P1，首次 plan 异常会污染后续 worker 状态。** `flashinfer_backend.py:2031-2041` 在有 CPU `seq_lens` 时设置模块全局 `global_override_indptr_cpu`，只在 `:2092-2093` 的正常返回后清除；`wrapper.begin_forward` 在 `:2052-2090` 抛错则跳过清除。下一个计划可能沿用错误的 indptr override，且候选 startup 还有 eager fallback。最小反证：CPU fake wrapper 的 `begin_forward` 注入异常，捕获后检查该全局量不为 `None`；再以不同 batch/长度调用验证错误状态传播。修订：固定 fork 用 `try/finally` 恢复原值并加失败负例；修复前首次 plan 失败必须使该 worker 不再服务或重试，不允许直接返回 eager fallback。
2. **P1，候选 event 未覆盖所要求的 fast replan。** Framework 报告的伪代码在首次 `in_capture=True` 后立即记录完成 event，而 fast replan 只在后文“首次 plan 后试一次”提出。`flashinfer_backend.py:980-984` 在首次调用结束才把 wrapper 换成 `fast_decode_plan`；`in_capture=False` 再调用仍会写 KV metadata/workspace (`:906-918,1971-2090`)。若回执包含 fast replan 成功，必须在同一独占 `ForwardContext`、有效 `ForwardBatch`、当前 owner 和 graph stream 上先运行并核对，再记录 event/等待、复查 storage 并发布；对 replan 异常同样 abort。CPU fake 测试应记录顺序，断言 event 在第二次调用及全部 wrapper 成功后。
3. **P2，float workspace 的“已零化”无法由现有构造推导。** 固定 fork `flashinfer_backend.py:497-514` 用 `torch.empty` 或共享 global buffer，FlashInfer 安装源码 `decode.py:1438-1442` 要求 float workspace 首用前为零。Framework 报告正确把零化列为前置，但尚无当前 owner 可签发的可验证回执；经历 eager warmup 的共享 buffer 也不能靠非空判断。最小修订：在无活请求且独占 workspace 的启动阶段显式零化或以固定分配/初始化来源签发 token，记录同一 storage、stream 完成事件及 generation；无法证明则拒绝，切勿在活请求期间清共享 buffer。
4. **P2，outer context 的退出副作用不在当前 event 内。** `parallel_state.py:661-708` 的 `ca_comm.capture()` 在 `yield` 退出后执行 `_register_graph_inputs` (`custom_all_reduce_v2.py:535-549`)；报告在 `graph_capture` 内、退出前记 event。plan 路径理论上不应产出 push graph input，但旧 pending 行或意外副作用会使退出后仍发生注册，回执事件无法代表整个操作完成。最小修订：要求进入/退出前 pending graph-input 为空、记录注册计数；若退出注册非空即失败。若 receipt 覆盖整个 context，退出后在原 graph stream 再记最终事件，明确另一 stream 的等待关系。CPU fake context 可在 `__exit__` 注入 pending 注册以检查拒绝。

## 已核事实与证据边界

- `capture_prepare` 从共享 registry 取视图、计算 `seq_lens.sum().item()`、调用 TP-shard/spec/PP 辅助方法并绑定 `runner_ids`；固定 gate 下应无 spec/PP/TBO/LoRA 的实际分支，但这些间接方法和 `pack_read_stream` 有同步、GPU kernel 或潜在通信副作用。建议 provider CPU 负例逐项拒绝非固定 gate、活请求、共享 `ForwardContext` 已占用；设备实验用 forward/collective/capture 计数证伪“无新增完整 forward”，不只查 `DecodeCudaGraphRunner.capture()` 计数。
- `ReqToTokenPool` 的 row0 是零 padding (`memory_pool.py:415-425`)，但需在当前 pool/runner lease 下核实 row0 和被 plan 使用的 KV index 的容量与身份。`ForwardContext._current` 是模块全局 (`forward_context.py:55-109`)，须在单 worker 独占同步区调用；event 完成前持有输入、wrapper、float/int/pinned-host workspace、KV/req pool 和 stream owner。
- 安装 FlashInfer 源 `decode.py:2232-2241` 禁止实际 CUDA Graph/`torch.compile` 内调用 plan；`_cached_module/_plan_info` 只可作同一 wrapper/当前进程诊断，不是跨版本 ABI。外层 `graph_capture` 改通信状态和 graph pool，不等于 `torch.cuda.graph`；首次计划能否在此上下文成功、是否触发 native 额外副作用，仅 GPU 探针可答。
- 最小反证实验应在隔离进程使用同一固定源码/构建/启动配置、相同播种和 context，主要变量仅首次 plan 调用；实验组 replan 是其结果链的必要后续，须单独计数并记录 event。对照 eager warmup 可能已经做 dummy forward 或建立其他 wrapper；用该 batch1 graph wrapper 身份和入口计数归因，不以启动总 forward 数或 wrapper 非空判定。输出正确、四 rank 绑定、无自身完整归档和净模型收益均未由此设计证明。

- 契约影响：主 Agent 若批准 provider，应先补异常恢复、初始化 token、计划/重计划/event 顺序及 outer context pending 注册门槛；`AttentionPlanReceipt` 只由真实 provider 成功后签发。
- 计划复评：支持继续做有界 CPU provider 和一次隔离 GPU 反证；任何必须完整 forward/capture 或读取非代表 rank 自身完整归档才能成立的结果应停止该接缝并改路线。当前结论为**建议修改**，不支持 Ready 或性能收益宣称。
- 独立核验：依据固定 fork 源及取回安装 Python 源重新核调用链；native 扩展二进制、真实同步与多 rank 行为尚未交叉验证。替代解释是 eager 路径已有其他 wrapper 的计划缓存，必须按本 batch1 wrapper 身份排除。
- 未完成 / 下一步：Framework 修订合同并补 CPU fake 异常/顺序/注册负例；Runtime/Integration 仅在真实 receipt 与全组 owner/abort 协议后消费；GPU 由主 Agent 指派的预约负责人另行验证。
- 资源清理：未使用服务器、GPU、预约或后台进程。
