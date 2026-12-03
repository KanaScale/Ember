# 2026-11-30-s1-flashinfer-plan-provider / Researcher 结果

- 状态：完成有界源码研究；GPU 可行性未验证。
- 结论：在官方 FlashInfer **v0.7.4** 中，`BatchDecodeWithPagedKVCacheWrapper.plan()` 必须先于 `run()`，且不能在 CUDA Graph capture 内执行；固定 SGLang fork 的正常首次 decode plan 已安排在实际 `torch.cuda.graph` 之前。把相同计划移到 graph 63 静态准备之后、完整模型 capture 之外，**源码层面存在接缝，但设备成功、后续绑定和模型正确性均未证明**。
- 改动：仅本报告；无生产代码或实验脚本修改。
- 验证：定向读取固定 fork `b8eab207d843333be3a5a6739678dd59fe47e89a` 的 decode runner、FlashInfer backend、graph backend 与输入缓冲区源码，对照 FlashInfer 官方 tag `v0.7.4` 源码；补查主 Agent 只读取回的 h20 安装源码。未运行 Python、SSH 或 GPU。安装文件本地 SHA256 为 `38fecaeff6eef57b2ea48fb8fe0bc06069970999c2edf34b1487ca0fc35edae3`，与主 Agent 报告的服务器 SHA256 一致；未取得官方 tag 文件的完整 SHA256，故不能声称逐字节同源。

## 研究问题与停止条件

问题是 **batch1 的首次真实 decode plan** 能否借用当前 Framework 对象及缓冲区，在无完整模型 capture、无自身完整节点归档的 rank 上单独建立，并作为随后 graph 绑定的当前资源。若实际 wheel 的接口或行为与官方 v0.7.4 不符、首次 plan 要求未物化的 rank 本地资源、或既有 buffer 不能稳定持有至 graph drain，停止外推，先修 provider 契约。研究不扩成其他 FlashInfer 后端或版本的调研；当前 docs 可能已经更新，不能当作 0.7.4 保证。

## 固定 fork 的首次调用链（源码事实）

1. `DecodeCudaGraphRunner.__init__` 调 `attn_backend.init_cuda_graph_state(max_bs,max_num_token)`；该方法清空 graph wrapper 表，申请/触碰 KV indices 等缓冲区，却没有创建 decode plan（`flashinfer_backend.py:1240-1293`）。graph 63 静态分支在 `_finish_graph63_static_prep` 中提前返回（`decode_cuda_graph_runner.py:783-823`）。
2. 正常 `_capture()` 在进入 `graph_capture(stream=...)` 前调用 `warmup()`，把共享的 `seq_lens` 和 `seq_lens_cpu` 填为 graph 需要的值，并 `reset_index_buffers()` 清零 `positions`、`req_pool_indices` 等索引语义缓冲区（`decode_cuda_graph_runner.py:1500-1552`；`input_buffers.py:45-75`）。静态分支跳过这些调用；先前 eager warmup 或共享池的值不能替代当前计划的显式输入回执。
3. 正常 `capture_one_shape` 先 `capture_prepare(bs,num_tokens)`，用当前 runner registry/buffers 构造 dummy `ForwardBatch`，再在 `ForwardContext` 中调用 `attn_backend.init_forward_metadata_out_graph(forward_batch,in_capture=True)`（`decode_cuda_graph_runner.py:1286-1452,1612-1643`）。FlashInfer backend 在此按 batch 创建 graph wrapper，`indices_updater_decode.update` 通过 `runner_ids.pack_read_stream` 物化 KV 索引并调用原始 `wrapper.begin_forward`，最后才替换为 `partial(fast_decode_plan,w)`（`flashinfer_backend.py:879-984,1295-1325,1971-2090`）。官方 v0.7.4 中 `begin_forward = plan`（[源码 L2951](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.4/flashinfer/decode.py#L2951)）。
4. SGLang 的外层 `graph_capture` 设置专用 stream 和通信状态，本身不是 `torch.cuda.graph`（`parallel_state.py:648-725,2332-2356`）。`FullCudaGraphBackend.capture_one` 的两次 warmup 和后续 `graph_ctx(...)` 才进入实际图捕获（`full_cuda_graph_backend.py:144-225`）；`init_forward_metadata_out_graph` 在调用 `backend.capture_one` 之前（`decode_cuda_graph_runner.py:1718-1750`）。所以正常首次 plan 已在**实际图捕获外**，但处于 graph capture 专用 stream/通信上下文内。纯静态 provider 若不用这些上下文，等价性仍需现场验证。

## FlashInfer 0.7.4 前提、设备工作与生命期

| 项目 | 官方 v0.7.4 源码事实 | 固定 fork 接缝及未证条件 |
| --- | --- | --- |
| 首次 plan | `plan()` 在 `run()` 前创建/缓存辅助结构，不能在 CUDA Graph 或 `torch.compile` 中调用（[L2124-2133](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.4/flashinfer/decode.py#L2124-L2133)）。 | 需复用 `init_forward_metadata_out_graph(...,in_capture=True)` 的首次原始 `begin_forward`；仅调用 `_prepare_cuda_graph_metadata` 或创建 wrapper 不足以证明 plan。 |
| 缓冲区和形状 | `use_cuda_graph=True` 使用调用方提供的 indptr、indices、last-page 缓冲区，batch size 固定，indices 要有最大容量；float workspace 首次使用须为 0（[L1358-1389](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.4/flashinfer/decode.py#L1358-L1389)、[L2340-2365](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.4/flashinfer/decode.py#L2340-L2365)）。 | fork 将当前 `workspace_buffer`、`kv_indptr[i][:num_tokens+1]`、`cuda_graph_kv_indices[i]`、`kv_last_page_len[:num_tokens]` 交给 wrapper（`flashinfer_backend.py:1295-1325`）；`workspace_buffer` 源头为 `torch.empty` 或共享 buffer（`~498-514`），首次用前是否归零尚无回执，不能假设合规。 |
| 模块和计划 | 初次 `plan()` 选择并冻结 graph mode 的后端路径，设置 `_cached_module`、`_plan_info` 及 dtype/shape 状态；`fast_decode_plan` 直接复用 `_cached_module.plan`（[L2301-2317](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.4/flashinfer/decode.py#L2301-L2317)、[L2717-2789](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.4/flashinfer/decode.py#L2717-L2789)、[L5559-5583](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.4/flashinfer/decode.py#L5559-L5583)）。 | 必须记录 wrapper 数及每个 wrapper 的真实 plan 成功、后端、`_cached_module/_plan_info`、workspace/metadata storage 身份；后续 `fast_decode_plan` 不能先于首次 plan。私有字段只用作该固定版本的诊断回执，不作为跨版本公共 API。 |
| 设备与同步 | 首次计划将 indptr、last-page、indices 拷到 GPU 固定缓冲区，同时把 indptr、last-page 读回 CPU 供 host/native planner 使用（[L2359-2408](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.4/flashinfer/decode.py#L2359-L2408)）；wrapper 还申请 GPU int workspace 和 pinned CPU workspace（[L1488-1499](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.4/flashinfer/decode.py#L1488-L1499)）。 | `pack_read_stream`、GPU buffer 写入/拷贝及 host 读回都要在当前 rank 的真实设备与 stream 上完成，不能由 CPU 构造或旧归档代替。`non_blocking=True` 不等于输入已完成；用 stream 顺序/事件或同步确认后再宣告 Ready。 |

**推断与反例：** 源码支持“抽取既有首 plan 阶段”的小改动，不支持直接给一个空 wrapper 打 `plan_ready` 标志。`capture_prepare` 还绑定 runner slots、读取 `seq_lens.sum().item()` 并可能执行设备工作；只有在 batch1 固定配置下确认输入已播种、req map 索引有效、通信/stream 上下文满足后，原调用链才可能独立运行。更进一步，即使首 plan 成功，`fast_decode_plan` 更新后的 workspace 和 metadata 是否与 native 恢复图读取的地址/容量一致，仍属另一个图绑定验收，不能由本探针推断。

### h20 安装源码补核（只读，2026-11-30）

主 Agent 从 h20 的 `site-packages/flashinfer/decode.py` 只读取回 安装文件（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/flashinfer-0.7.4-installed-decode.py`）；本地 `Get-FileHash -Algorithm SHA256` 得上述哈希，与其服务器哈希相同。以下是**本次使用的窄接口语义**，安装文件行号与官方 tag 行号不同，不能把行号差异本身当成语义差异：

| 约束 | 安装文件核对 | 与已引用官方 tag 的关系 |
| --- | --- | --- |
| 首次 plan 与 capture 边界 | `decode.py:2232-2241` 同样写明先于 `run` 创建缓存、不能用于 CUDA Graph 或 `torch.compile`；`:3081` 仍有 `begin_forward = plan`。 | 与官方 [L2124-2133](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.4/flashinfer/decode.py#L2124-L2133)、[L2951](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.4/flashinfer/decode.py#L2951) 的相关语义一致。 |
| workspace 与固定输入 | `:1438-1466` 要求 float workspace 首次用前为 0、graph mode 固定 batch/调用方提供三类 paged KV buffer；`:1577-1584` 申请 GPU int 与 pinned CPU workspace；`:2457-2482` 校验 batch/indices 容量并拷贝固定 buffer。 | 与官方 [L1358-1389](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.4/flashinfer/decode.py#L1358-L1389)、[L2340-2365](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.4/flashinfer/decode.py#L2340-L2365) 一致。 |
| host 计划及快路径前提 | `:2505-2526` 将 indptr/last-page 读至 CPU；`:2881-2910` 生成 `_cached_module/_plan_info`；`:5837-5861` 的 `fast_decode_plan` 直接调用已缓存模块的 `plan`。`:2420-2433` 同样冻结 graph mode 下 auto 后端。 | 与官方 [L2301-2317](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.4/flashinfer/decode.py#L2301-L2317)、[L2359-2408](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.4/flashinfer/decode.py#L2359-L2408)、[L2759-2789](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.4/flashinfer/decode.py#L2759-L2789)、[L5559-5583](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.4/flashinfer/decode.py#L5559-L5583) 的目标路径一致。 |

未发现上述窄约束的冲突；**没有完成整个 `decode.py` 的逐字节 diff**，不能据此保证其余 backend、二进制扩展或实际 GPU 行为一致。对本任务的结论仍是“源码接缝存在、现场 plan 尚待证伪”，不升格为已实现或已验证。

## 最小反证实验建议（须由主 Agent 另行安排 GPU 负责人）

固定 h20、同一四 rank Qwen3 BF16 TP4 模型、fork `b8eab207...` 加**冻结的当前 overlay/构建哈希**、`flashinfer-python==0.7.4`、batch1 decode bucket、同一启动输入与进程身份。唯一主要变量是 graph 63 静态准备后是否执行一个显式 **first-plan provider**；两组都不调用 `DecodeCudaGraphRunner.capture()`，不读本 rank 完整节点归档。先在同一个 rank 做探针，成功后才考虑四 rank 联合门槛。

1. Provider 在资源稳定、`capture_prepare(1,1)` 前按正常 `_capture()` 的语义播种 `seq_lens/seq_lens_cpu` 与索引缓冲区（需防止覆盖活请求），选择同一 graph capture stream/必要上下文，然后调用 `init_forward_metadata_out_graph(...,in_capture=True)`；入口与出口断言 `torch.cuda.is_current_stream_capturing()==False`。对照组只做相同播种和上下文，不调用该计划入口。任何播种/上下文差异都记录为混杂，不能归因于 plan provider。
2. 在服务器同机记录逐 wrapper `begin_forward/plan` 调用计数和正常返回、`_cached_module/_plan_info` 与后端身份、fixed batch/容量、workspace/indptr/indices/last-page storage token、stream 身份、plan 前后是否重分配；完成后同 stream 事件或设备同步确认 GPU work，尝试一次后续 `fast_decode_plan` 更新。对照组应保持 plan 不就绪；provider 组须恰好完成首次真实 plan（多 wrapper 则逐个）并可 fast replan，decode `capture()` 计数仍为 0。
3. **通过仅指 plan 物化可行**。后续另设图绑定及模型输出验收：使用同一当前 wrapper/缓冲区把真实 batch1 节点绑定并与现有完整 capture 对照的受控输出比较；之后才谈启动墙钟和稳态性能。不能把本探针成功记为全模型 Ready 或收益。

失败/停止条件：官方 API 参数与安装 wheel 不符、实际 capture 标志为真、首次 plan 异常、任一 wrapper 缺 `_cached_module/_plan_info`、workspace 违反首次零初始化约束、索引/shape/owner 无法证明当前、fast replan 失败、或 provider 依赖完整 `capture()`/自身完整节点归档；记录首个失败点并停止同假设重跑。CPU 前置检查可先复核构造/播种和报告格式，但不能替代设备结果。

- 契约影响：请主 Agent 定义 Framework 的 `AttentionPlanProvider` 回执：固定版本与后端、batch1/布局/容量、每 wrapper 当前 storage/owner/generation、首次 plan 与随后 replan 成功、stream 完成事件和持有至 graph drain 的租约；Runtime 消费该回执并验证图节点绑定一致性。未改 `docs/team/interfaces.md`。
- 计划复评：继续有界 provider 实现和独立审查有价值，因为现有正常路径已示范 plan 位于实际图捕获前；若首次 plan 需要完整模型 forward 或旧 rank 归档，放弃这一接缝并重选资源物化路径。性能收益仍需整模型验证。
- 独立核验：本报告以固定 fork 源码和 FlashInfer 官方 v0.7.4 tag 两个实现边界交叉核对，另按主 Agent 取回的 h20 安装文件核对窄接口并验证其本地哈希。替代解释是 eager warmup 已准备了其他 FlashInfer wrapper，但那不等于 graph 63 的当前 batch1 wrapper；需对象身份与计数证伪。安装文件与官方 tag 完整哈希关系、二进制扩展、设备同步行为及模型输出尚未核验。
- 风险、失败尝试与已排除原因：未做实验，故无失败尝试；已排除“`init_cuda_graph_state` 即首次 plan”和“外层 `graph_capture` 即 `torch.cuda.graph`”两种源码误读。
- 未完成 / 下一步：Framework 提出只覆盖 batch1 的 provider API 与播种/stream 接缝；Reviewer 独立审查其资源与 capture 边界；主 Agent 决定是否在已有 GPU 预约和 smoke 之后安排上述独立实验。
- 资源清理：未使用服务器、GPU 预约或临时进程，不适用。
