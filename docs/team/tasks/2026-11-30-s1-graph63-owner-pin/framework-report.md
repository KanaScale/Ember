# S1 graph 63 owner pin / Framework 只读结果

- 状态：完成固定 fork 源码审计；以下 pin API 是设计，未实现、未 GPU 验证。
- 结论：`graph63_static_owners` 只保留 Python 对象，`Graph63FrameworkResources` 只消费外部 `pin` 协议；当前固定 fork 没有覆盖权重原地更新、memory saver offload/resume、FlashInfer state 重置、通信 group teardown 与 output 借出的统一排他租约。首版应在这些操作与 role switch/resize 前 fail closed，直到 graph 和全部 output 借用完成。
- 改动：仅本报告；固定 fork、主仓代码、smoke 和 canonical 文档均未改。
- 验证：只读核对嵌套 fork HEAD `b8eab207d843333be3a5a6739678dd59fe47e89a` 加工作区 opt-in diff、当前适配器和关联报告；无 SSH/GPU。未将 CPU fake 的 pin 当真实实现。

## 当前持有者、换代与拦截点

| 资源 | 当前 owner 与可见结构 | 已找到的换代/释放入口及首版拦截 |
| --- | --- | --- |
| model、权重、配置 | `ModelRunner.model` 在 `load_model()` 赋值（`model_runner.py:1435-1496`）；`update_model_fields()` 替换 model（`2783-2802`）；适配器逐次复核 `model_config/hf_config` 身份与固定字段，以及 385 名+embedding 的当前参数（`ember/graph63_framework_resources.py:64-97,112-155`）。 | 现有 `update_model_fields()` 已调用 `_require_graph63_static_inactive`（`model_runner.py:1297-1302,2791`），但 scheduler 的 disk/distributed/tensor/ipc 权重更新可修改**同一 model 的参数内容**（`managers/scheduler_components/weight_updater.py:172-198,222-329`）；checkpoint engine 直接取 `model.load_weights`（`checkpoint_engine/checkpoint_engine_worker.py:126-150`）。仅 `data_ptr`/`_version` 无法证明所有 native/IPC 写入没有发生。应在每个权重写入口和 checkpoint engine 入口拒绝 active pin，或先全组 drain、换代后重建；未覆盖的直接写应视为协议外、fail closed。 |
| KV pool 与 64 对 K/V | `ModelRunner.alloc_memory_pool()` 将 `result.token_to_kv_pool` 发布，随后重建组件（`model_runner.py:1057-1095`）；MHA pool 的 `k_buffer/v_buffer` 在分配/绑定中重赋值（`mem_cache/memory_pool.py:2692-2758,2805-2821`）。 | `alloc_memory_pool()` 和 `post_capture_resize_kv_pool()` 已有 static guard（`model_runner.py:1064,1164-1187`），但 `MHATokenToKVPool._assign_post_capture_tensors()` 可直接替换列表，`finalize_backing()` 改物理 backing（`memory_pool.py:2805-2832`）。首版拒绝 post-capture/VMM/backing resize；在同一 pool 对象中替换任何 K/V storage 也应换代。正常每步 KV 写值是执行语义，不应使 owner generation 递增；KV 存储布局/分配换代才需要 drain。 |
| req map | `ReqToTokenPool.__init__` 分配 `req_to_token`（`memory_pool.py:404-426`），`ModelRunner.alloc_memory_pool()` 发布 pool（`model_runner.py:1086-1088`）。 | `alloc/free/clear` 复用行及 `req_generation`（`memory_pool.py:435-490`）是请求生命周期，不是 graph 资源 generation。固定图在每步读取更新的 req map 内容，应允许合法行改写；pool/tensor 替换、尺寸/stride/storage 改变才拒绝并换代。不能把 `req_generation` 作为 graph pin epoch。 |
| decode inputs 与 registry | 静态 runner 调 `DecodeInputBuffers.create()`，再以其 storage 建 `CudaGraphBufferRegistry`（`decode_cuda_graph_runner.py:643-705`），自身保存 `buffers/buffer_registry`；`graph63_static_owners` 仅存身份（`795-823`）。 | 新 runner/recapture 会重建这些 owner；`ModelRunner.init_decode_cuda_graph()` 先 release 再重新 capture（`model_runner.py:1795-1818`），`ensure_decode_cuda_graphs()` 有 static guard（`1842-1844`），`init_cuda_graphs()` 也拒重复进入（`1304-1307`）。首版 active pin 禁止 role switch、recapture、registry 重新 bind/共享 backing 替换；每步 fill 可修改值，不可换 storage。不可把 `graph63_static_prepared` 当 pin。 |
| FlashInfer decode state | `ModelRunner.init_attention_backends()` 重建 `attn_backend`（`model_runner.py:1209-1229`）；decode runner 构造时调用 `init_cuda_graph_state()`（`decode_cuda_graph_runner.py:589-595`），该函数重置 wrapper dict 并新分配 KV index 等（`flashinfer_backend.py:1240-1293`）；wrapper 引用 workspace/indptr/index/last-page（`1295-1325`）。 | `init_attention_backends()` 已有 static guard，但同一 backend 上直接再调 `init_cuda_graph_state()` 仍可换 storage 和 wrapper；首次真实 plan 也不在 static 构造内（`flashinfer_backend.py:879-918,980-984`）。首版 pin 应禁止 state reset/plan wrapper 替换；每 replay 的 indices/plan 元数据更新须按明确槽位和同步规则允许。缺 plan receipt 时不能发布 Ready。 |
| shared output 与借出 tensor | `GraphSharedOutput._process_shared` 为进程级缓存；`create_for_model_runner()` 可重用或替换该实例，`get_logits_buffer()` 首次按 vocab 建 backing 并返回 slice（`graph_shared_output.py:16-73`）；decode buffers 持有其 view（`decode_cuda_graph_runner.py:647-655`）。 | `ModelRunner` 初建/role switch 可重设 `graph_shared_output`（`model_runner.py:1119,1867-1869`）；同一 owner 的 `_logits_buffers[vocab]` 也须监测。图销毁后 callback/消费者仍可能借用 output tensor；必须分开计数 **graph 使用** 与 **Python output 借用**。pin 保证 backing 存活，不能保证共享 logits 内容不被下一请求覆盖；若消费者需保留值，调用层须复制或完成消费后才复用。无 output release 信号时不得安全关闭 backing。 |
| push communicator / group | `CustomAllReduceV2` 构造申请 workspace lease；`obj` 首次访问生成 `Communicator`，`PushPlane` 持有 peer slabs 与 `ControlPlane.epoch`（`custom_all_reduce_v2.py:287-305,355-363`; `symm_workspace.py:350-391`）。 | `CustomAllReduceV2.close()` 删除 communicator/IPC holder（`custom_all_reduce_v2.py:606-625`）；`GroupCoordinator.destroy()` 先清 `ca_comm`、再 collective 关闭 workspace、最后销毁进程组（`parallel_state.py:2127-2146`）；`close_group_symm_workspaces()` 清缓存（`symm_workspace.py:544-554`）。`_Workspace.close()` 释放 owner 和 views，但未清 `_capacity`（`242-247`），所以 `finalized` 属性不等于仍存活。首版禁止 pinned group 的 close/recreate；需显式 native owner alive + group generation + peer slab/epoch storage 身份。`ControlPlane.epoch` 是 push counter，不是资源 generation；graph 63 的 129 push 不需要 pull graph-input peer rows（`custom_all_reduce_v2.py:125-146,499-523`）。 |
| memory saver | scheduler 释放/恢复 weights、KV cache、CUDA graph 内存，含 TP barrier/sync（`managers/scheduler_components/weight_updater.py:488-580`）。 | 这些入口能改变底层物理 backing，现有 `ModelRunner` static guard 不能覆盖。首版对任一 pinned 资源对应 tag 拒绝 release/resume；即使 VA/data_ptr 保持，物理 backing 已换代也须旧 generation 失效。 |

`release_decode_cuda_graph()` 会同步、cleanup backend、再同步（`cuda_graph_setup.py:385-394`），可作为图 drain 的一部分，却不能证明 Python output 借用已释放、FlashInfer/backend/communicator 仍当前，也不能单独替代 provider 的完整关闭序列。静态 runner 当前没有已构建的 graph exec；它的销毁应走静态 owner 清理分支，而非假装已 replay/drain。

## 最小真实 pin API（建议，尚无实现）

```text
scope = BindingScope(rank, world_size=4, group, generation, device, context, compatibility)
lease = runner.graph63_owner_manager.acquire_static(
    scope, decode_owner=runner.graph63_static_decode_runner,
    required=(model, weights, kv, req, decode_buffers, attention, output, push_group))
lease.require_current(scope, lease.epoch) -> current receipts or raise
lease.borrow_output(tensor) -> output_borrow_token
lease.begin_drain() -> reject new graph builds/replays/borrows
lease.complete_graph_drain(cuda_event_or_sync_receipt)
lease.release_output(token)  # after last Python consumer use
lease.close()  # only after graph drain and output_borrows==0
```

`acquire_static` 应在相同 rank 的单一串行控制点原子取快照并发布单调 `generation`/`epoch`，校验真实 runner、decode owner、fixed config、TP group 身份与各 storage token（base allocation/offset/extent/shape/dtype/stride/alias）。Python 引用只用于持有对象，不能充当排他性证明。所有上表结构性 mutation 入口在**开始副作用前**持同一控制锁查询 lease：若活跃则拒绝；受控切换须先停止接新图/请求，等待在途 CUDA work 与 graph exec 销毁及 output 借用释放，跨 rank 协调后递增 generation，再执行 mutation 和重新 acquire。部分失败置 `INVALID`，旧 lease 永不复活；不能在 failed construction 后仅重写 `live=True`。

状态机：`UNPINNED → PINNED → READY → DRAINING → CLOSED`；准备或验证失败走 `INVALID → DRAINING → CLOSED`。`READY` 另要求真实 FlashInfer plan、push workspace/peer slab/epoch、native graph 与整组回执，**不是** pin acquire 的返回值。`require_current` 在非 PINNED/READY、scope/epoch 不匹配、当前 owner/storage/config/group 不一致时抛错；DRAINING 后禁止新 resolve。graph 销毁与 CUDA 完成先于 communicator/workspace/group 释放；output backing 最后释放。若无法在权重 loader、memory saver 和 group teardown 入口装同一个 gate，当前 fork 无法给出真实排他 pin，生产绑定必须 fail closed。

## CPU 失败测试与成本边界

- 模拟同对象权重 `copy_`、checkpoint engine 更新与 post hook：应在 mutation 前拒绝；只改值不换地址也必须被拦截。模型/config 对象替换、原地改固定字段应拒绝。
- 模拟 KV pool 同对象替换任一 K/V、`finalize_backing`/memory saver offload 后 VA 保持但 backing 换代；req map storage 替换拒绝，合法行复用/每步 KV 写值保持可执行。`req_generation` 不改变 binding generation。
- 模拟 decode buffers/registry 或 FlashInfer wrapper/indices/workspace 重建、role switch/recapture、同名新 TP group、workspace close 后 `finalized=True`；全部旧租约失效或 mutation 先拒绝。push epoch counter 正常递增不应误触发资源换代，counter storage 替换必须拒绝。
- 模拟图已 drain 但 output borrow 未还：`close` 拒绝；归还后关闭并换代，旧 `require_current` 永远失败。跨 rank 任一租约/回执失败整组 abort，禁止部分发布。
- 成本：`ember/current_tensor_resources.py:185-215` 现每次 resolve 前全量 snapshot 检查所有源，调用量乘以约 386 权重+128 KV 等资源会放大 CPU 绑定成本。真实 pin 将完整身份/布局扫描集中在 acquire 和结构换代边界；热路径用 O(1) epoch/状态校验和单个被访问 storage token，提交前做一次全量复核。不得为每个 node 做 TP barrier 或 CUDA synchronize；只在 acquire/发布/drain 阶段作全组同步。需测每 rank acquire 扫描、逐节点 resolve、全组发布和 output borrow 释放墙钟，比较当前 guarded catalog；不能凭设计宣称收益。

- 契约影响：建议主 Agent新增 `FrameworkOwnerLease` 与每类 mutation 的前置 gate/代次规则，再把 `Graph63FrameworkResources.pin` 接到真实 owner manager；Runtime 只消费 scope、当前资源和回执，不猜测 Framework 生命周期。首版精确固定 Qwen3 BF16 TP4/graph63，其他模型及 pull 图另订契约。
- 计划复评：可在固定 fork 有界加 owner manager 和少数主入口 gate，但**重量级原地更新、memory saver、group destroy、内部直接 state reset** 若无法被统一拦截，需暂停此接缝并改为独占实验进程或更强的 Framework 生命周期控制。先 CPU fail-closed，再 GPU 验证 device storage/native peer 生存期和输出，之后测真实成本。
- 独立核验：本报告为 Framework 源码推断，需 Reviewer 核对遗漏的权重/内存入口及 `GraphSharedOutput` 借用语义；需要 GPU 证明物理 backing、stream 完成、peer slab 可见性。替代解释是服务部署禁用了某些更新 API；必须以现场配置与可达性核对，不能仅凭未调用就认为锁已成立。
- 风险、失败尝试与已排除原因：没有运行实验。尤其 `req_generation`、push `ControlPlane.epoch`、Python 强引用、`_kernel_warmed_up` 均不等于 binding generation；首版不允许静默用其替代。
- 未完成 / 下一步：由主 Agent 协调 Runtime/Reviewer 审核 API 与完整 mutation 列表，确认可用的统一控制点；再安排白名单内 CPU 实现。GPU/native Ready、真实 output 借出期及成本尚待后续受控实验。
- 资源清理：未启动服务/GPU/SSH，未取得预约；不适用。
