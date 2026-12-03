# S1 graph 63 first-plan / Framework 合同审计

- 状态：完成固定 fork 与安装 FlashInfer 源码的只读合同；provider 尚未实现或 GPU 验证。
- 结论：固定 fork 的首次 batch1 decode plan 位于**实际** `torch.cuda.graph` 之前，具有可抽取的 Framework 接缝；当前 static-only runner 在该入口前返回，故只有 wrapper 所需缓冲区，未有 plan。候选 provider 必须重现输入播种、当前 owner、专用 stream/`ForwardContext`、真实首次 `plan()` 和完成事件，不能从 marker 或 wrapper 非空推断 Ready。
- 改动：仅本报告；不触碰已冻结 smoke、固定 fork 或生产代码。
- 验证：只读行核对；本地安装源码副本 SHA256=`38fecaeff6eef57b2ea48fb8fe0bc06069970999c2edf34b1487ca0fc35edae3` 与既有研究记录一致。未 SSH/GPU，不声称实际 wheel 二进制行为已验证。

## 源码调用链与隔离前提

1. 固定 opt-in 资格是 Qwen3 BF16 TP4、PP/DP/attn-CP/DCP=1、无量化/LoRA/spec/TBO/torch compile、full backend、精确 decode buckets 1..64、width1（`decode_cuda_graph_runner.py:272-310`）。构造依次调用 `attn_backend.init_cuda_graph_state(max_bs,max_num_token)`（`:589-595`），建立 `DecodeInputBuffers` 和同 storage 的 registry（`:643-705`），然后 static-only 在 `:785-823` 返回。FlashInfer 的 `init_cuda_graph_state()` 清空 wrapper dict 并申请/触碰 KV indices，未做首次 plan（`flashinfer_backend.py:1240-1293`）。本 bucket 用同一构造对象，不能再调用 `init_cuda_graph_state()` 换代。
2. 正常 `_capture()` 先 `warmup()`，后显式将 `buffers.seq_lens`（CUDA）和 `seq_lens_cpu`（CPU）填为 `self.seq_len_fill_value`，再 `reset_index_buffers()` 清零位置、req index、cache location 等索引语义槽（`decode_cuda_graph_runner.py:1499-1535`; `input_buffers.py:44-68`）。FlashInfer 返回的 fill value 为 1（`flashinfer_backend.py:1516-1517`）；`DecodeInputBuffers.create` 的 `input_ids/req_pool_indices/seq_lens/positions` 为 int64，`out_cache_loc` 依 backend dtype，`seq_lens_cpu` 为 CPU int64（`runner_utils/buffers.py:132-164,240-245`）。共享 input pool 可能被 eager registry 重新填零（`decode_cuda_graph_runner.py:1524-1529`），所以**构造时初值不是播种回执**。
3. 正常 `_capture()` 在专用 `get_or_create_global_graph_capture_stream()` 的外层 `graph_capture` 内设置 `self.stream`、进入 backend `capture_session`，再逐 bucket（`:1540-1549`）。`graph_capture` 使新 stream 等待当前 stream、切换 stream 与通信状态（`parallel_state.py:647-708,2331-2356`）；它不是 `torch.cuda.graph`。`FullCudaGraphBackend.capture_session` 只设置 graph pool/stream（`full_cuda_graph_backend.py:133-142`）。真实图捕获在稍后的 `capture_one()` 的 `graph_ctx(...)` 内，且前面还有两次完整 forward warmup（`:181-225`）。候选只调用 plan 阶段，不调用 `capture_one()`、`run_once()`、`DecodeCudaGraphRunner.capture()` 或 Foundry `capture_scope`；外层 context 本身仍可能改变通信状态/分配 graph pool，需计数而不能声称“无副作用”。
4. `capture_one_shape()` 先调用 `capture_prepare(bs,num_tokens)`（`decode_cuda_graph_runner.py:1612-1629`）。对 `bs=1,num_tokens=1`，它从 registry 切出 `input_ids/req_pool_indices/seq_lens/seq_lens_cpu/out_cache_loc/positions`，切出共享 logits view，构造 `ForwardBatch(DECODE,batch_size=1,seq_lens_sum=seq_lens.sum().item(),...)`，绑定 `runner_ids` 的 slots（`:1286-1325,1397-1442`）。`.item()` 有 host 读回/同步；`capture_prepare` 还会写某些计数、按配置构造 spec/PP 附属对象（`:1337-1396`），固定 gate 应使 spec/PP/TBO 实际分支为空，仍需 CPU AST/现场断言。req index 0 是 padding row，pool 初始化 row0 为零（`memory_pool.py:415-425`）；必须确认当前 req pool 的 row0/有效 KV index 和容量，不能在服务中借用活请求行。
5. 正常调用把 batch 放入 `forward_context(ForwardContext(attn_backend=attn_backend),forward_batch=...)` 后执行 TBO hook、LoRA hook、`init_forward_metadata_out_graph(...,in_capture=True)`（`decode_cuda_graph_runner.py:1632-1643`）。固定 gate 下 TBO hook立即返回（`batch_overlap/two_batch_overlap.py:344-346`），LoRA 为 None；`ForwardContext` 使用进程全局 `_current`，不是 thread-local（`forward_context.py:19-22,55-109`）。因此 provider 只能在该 worker 的独占同步 Python 执行段运行，不能与在线 forward 并发。
6. FlashInfer `init_forward_metadata_out_graph(in_capture=True)` 先为 batch1 建 wrapper，再经 `indices_updater_decode.update(...plan=forward_batch.iteration_ids)` 做 `runner_ids.pack_read_stream`、原始 `begin_forward`/`plan()`，**成功后**才换为 `partial(fast_decode_plan,w)`（`flashinfer_backend.py:879-918,980-984,1295-1325,1971-2021,2043-2090`）。安装的 `flashinfer/decode.py:3081` 保留 `begin_forward=plan`；`:2232-2241` 明确首次 plan 需先于 run、不能在 CUDA Graph/`torch.compile` 中调用。它会拷贝固定 indptr/last-page/indices（`:2457-2482`）、读回 CPU 元数据（`:2505-2526`），建立 `_cached_module/_plan_info`（`:2880-2910`）；`fast_decode_plan` 复用该缓存（`:5837-5861`）。这些是该固定安装版本的诊断字段，不是跨版本稳定 ABI。

## 候选单 bucket provider 顺序（设计，非已实现）

```text
前置：startup static owner 已构造；无活请求/在途 forward；真实 owner lease 已 pin；
      同一 rank 的 model/KV/req/decode/FlashInfer/output 与 TP group 未换代；
      batch1 req padding row0 有效，输入共享槽独占，workspace 首次零初始化有回执。
在 runner.model_context() 内：
  buffers.seq_lens.fill_(1); buffers.seq_lens_cpu.fill_(1); buffers.reset_index_buffers()
  with graph_capture(stream=get_or_create_global_graph_capture_stream()) as gc:
    with backend.capture_session(gc.stream):  # 首版镜像正常路径；会建 pool handle
      assert torch.cuda.is_current_stream_capturing() is False
      fb, backend, pp = runner.capture_prepare(1, num_tokens=1)
      assert pp is None and fb.batch_size == 1 and fb.forward_mode == DECODE
      with forward_context(ForwardContext(attn_backend=backend), forward_batch=fb):
        runner.tbo_plugin.capture_one_batch_size(fb, num_tokens=1)  # 固定配置 no-op
        backend.init_forward_metadata_out_graph(fb, in_capture=True)
      assert torch.cuda.is_current_stream_capturing() is False
      record completion event on gc.stream
  wait event before publishing plan receipt (or explicitly synchronize with recorded boundary)
```

`model_context()` 是正常 `capture()` 的上层上下文（`base_runner.py:249-253`; `decode_cuda_graph_runner.py:1462-1476`）。首版保留 outer `graph_capture` 和 `capture_session` 以缩小上下文差异；后者会建立 graph pool handle，是否可省应在首次成功后单变量复验。该候选不触发模型 forward/完整 CUDA capture，**仅指上面列出的调用**；已有 eager warmup 可能 autotune dummy forward（`base_runner.py:259-298,441-460`），不可把整个启动称为零 forward。`capture_prepare` 的 host readback、FlashInfer `pack_read_stream` 的设备工作、plan 的 CPU 读回及 outer graph_capture 的通信状态切换都要记录。计划是否会在此上下文调用时因内部依赖而额外执行 forward/collective，源码不足以绝对排除，须探针计数。

`flashinfer_backend.py:497-514` 的 float workspace 来自 `torch.empty` 或共享 global buffer；安装 `decode.py:1438-1466` 要求首次使用前为零。不能盲目在活服务中 `zero_` 共享 workspace：应在独占启动期取得由 owner 提供的“新分配且已零化”回执；若 eager warmup 已用过，同一 workspace 的首次使用状态必须现场查清，缺回执即拒绝。安装 wrapper 还分配 GPU int 与 pinned CPU workspace（`decode.py:1577-1585`），这些 owner 也需存活到 graph drain。首次 plan 后试一次同 bucket 的 `init_forward_metadata_out_graph(fb,in_capture=False)`，确认走已安装的 fast replan，且不能换 wrapper/storage；此步是否会影响 dummy KV/req 内容须在隔离探针内验证。

## `AttentionPlanReceipt` 与失败门槛

建议仅由 Framework 当前 provider 签发，字段为：固定 fork/overlay、FlashInfer Python 文件 SHA 与 native extension 身份、rank/TP group、`BindingScope.generation`、owner lease/epoch、`ForwardBatch` mode/bs/width/seq-len seed、当前 req row0/KV pool 身份；每个 wrapper 的对象身份、backend、固定 batch、workspace float/int/pinned-host、indptr/indices/last-page storage token/容量/shape/dtype/stride，真实首次 `plan()` 入口与成功次数、`_cached_module/_plan_info` 诊断状态、fast replan 成功次数；执行 stream/device、入口/出口 `is_current_stream_capturing=False`、完成 event 与等待方。发布前重查 owner lease 和同一 storage，event 必须先于绑定图消费；graph drain 后才允许释放 wrapper、workspace、pinned host 内存。

拒绝：已有活请求或共享 input/FlashInfer workspace 无排他权；缺 req row0、输入播种或 workspace 零化回执；多 wrapper 任一未 plan；首次 plan 抛错或缺缓存；实际 CUDA capture 标志为真；plan/replan 换了固定 buffer 或 owner generation；event 未完成；`DecodeCudaGraphRunner.capture()` 计数增加、模型 forward/自身完整节点归档被访问；任何 rank 失败则整组不得发布。仅 `_cached_module` 非空不足以证明本次 plan 的当前 owner/stream 完成，marker 的 `graph63_static_prepared` 更不构成 plan receipt。

最小反证实验：固定同一 rank/同一静态 startup、相同播种/stream/context 的两次隔离启动，唯一主要变量是是否调用首次 `init_forward_metadata_out_graph(...,in_capture=True)`；对照不应有 batch1 wrapper plan，实验组须 plan 成功、一次 fast replan 成功、capture 方法计数维持 0、forward 计数无新增且 event 完成。只验证计划物化；随后才做四 rank 当前图绑定、受控模型输出与性能。若必须进入完整 forward/capture 或使用旧 rank 归档才能 plan，停止该接缝，转向显式 plan provider/其他 lowering，不以更多 marker 掩盖。

- 契约影响：需主 Agent批准 `AttentionPlanProvider.prepare_batch1(lease)->AttentionPlanReceipt`，并协调真实 owner pin 与 Runtime 仅消费回执的边界。建议后续单独白名单：固定 fork `model_executor/runner/decode_cuda_graph_runner.py` 新增方法、`tests/test_graph63_first_plan_provider.py` CPU AST/fake 负例、任务报告；若接正常 startup，再单独授权 `cuda_graph_setup.py/model_runner.py`。本任务未实施。
- 计划复评：源码接缝成立，但 float workspace 零初始化、共享输入隔离、outer context 副作用和安装 native 扩展仍是可证伪阻断；先 CPU 负例后一次 GPU 探针。不能从 plan 探针外推 graph63 全模型 Ready 或收益。
- 独立核验：请 Reviewer 核对固定 gate、`capture_prepare` 副作用和 `graph_capture`/实际 CUDA 捕获边界。安装 Python 文件哈希已复核；二进制与设备行为未核。替代解释是某些 plan 缓存由 eager 路径先建，但应以**相同 batch1 graph wrapper 身份和计数**区分。
- 风险、失败尝试与已排除原因：未做 GPU 失败试探；已排除“静态 wrapper 非空即 plan Ready”和“外层 graph_capture 已实际 CUDA 捕获”。
- 未完成 / 下一步：主 Agent据独立复核决定有界 provider 实现与唯一 GPU 负责人；真实首次 plan、fast replan、event/owner 生存期及模型输出待实验。
- 资源清理：无服务器/GPU/预约/后台进程；不适用。
