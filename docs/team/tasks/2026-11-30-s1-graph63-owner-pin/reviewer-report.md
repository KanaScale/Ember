# S1 graph 63 owner pin / 独立 Reviewer 结果

- 状态：只读契约审查完成；**建议修改合同后开展有界 CPU 实现**，真实排他租约和 native Ready 尚未实现。
- 结论：Framework/Runtime 对资源换代、双重 output 生命周期和 native 强租约的方向成立。首要 P1 是 TP 全组 mutation 预检、权重 callback 的实际调用门禁、实际 replay stream 捕获与 drain；单 rank 的 Python pin/epoch 不能提供这些保证。
- 改动：仅本 `reviewer-report.md`；适配器、producer、固定 fork、合格 v2 源和他人报告只读。
- 验证：核对 `Graph63FrameworkResources`、`CurrentTensorResources`、`CurrentV2SingleGraph`、`PushGroupReady` 与固定 SGLang fork `b8eab207d843333be3a5a6739678dd59fe47e89a` 的定向换代/通信/输出路径，以及合格 Foundry v2 replay/borrow/事件源。无代码运行、SSH/GPU 或成本测量。
- 证据：`model_runner.py`、`weight_updater.py`、`checkpoint_engine_worker.py`、`flashinfer_backend.py`、`graph_shared_output.py`、`custom_all_reduce_v2.py`、`parallel_state.py`、`symm_workspace.py` 的本地固定 fork；qualified v2 `CUDAGraph.cpp/hook.cpp/CUDAGraphParallel.cpp`；本任务两份专家报告。源身份见先前 S1 v2 native 审查及合格 build JSON，未把本地 v3 only 当 v2。
- 契约影响：需将 group-coordinated mutation verdict、回调调用时 gate、不可复用 group generation+rank owner nonce、同线程 TLS/context/pool、native 真实 stream 入队/完成回执及 output 借出/GC 策略写成跨层 API；不能将现有 static guard 或 Python 强引用升级成 Ready。
- 计划复评：先实现闭合的固定 graph63 mutation surface 与 fake 全组门禁，再接 native lease/stream/output；若无法封闭任一可达权重写、FlashInfer reset 或 group teardown，改为独占实验进程并明确禁用动态更新接口。成本优化后置于正确性与 h20 同机计时。
- 独立核验：现有 CPU adapter 的 owner check 只能发现部分已发生变更，不能防原地写或检查后换代；真实 storage、peer 可见性、CUDA stream drain、GC 最后引用和性能仍无证据。替代解释是部署配置关闭更新接口，须现场核可达性，不能凭本地测试假设。
- 资源清理：Reviewer 未启动服务、实验进程、SSH/GPU 或预约；不适用。

## P1：实施前必须闭合的合同

1. **TP 全组前置 mutation gate，而非各 rank 自行抛错。** `weight_updater.py:172-198,277-329` 会跨 runner 顺序写权重；memory saver `:488-545` 先做 TP `all_reduce`、后多次 barrier，且 `:511-512` 在 pause 前先改 `offload_tags`。若 rank 0 因 active lease 拒绝，而另 rank 进入 barrier 或已写，结果可能是死锁/部分更新。应在所有 rank 的**第一处副作用和相关 collective 前**由 scheduler/TP 共同控制点取得一致的拒绝/放行回执；放行后仍以各 rank 本地同一 manager 锁防 race，任一失败广播 abort 并禁止旧 generation 再 Ready。CPU fake 必须模拟一 rank pinned、其他未 pin、barrier 入口与部分写，断言零写、零单侧 barrier；还要覆盖 release/resume 先修改 tags 的情况。
2. **裸权重 callback 会绕过“入口检查”。** `checkpoint_engine_worker.py:126-128` 返回 `model.load_weights` 的 bound callable；可以先取得 callable，再 acquire pin，随后调用时原地修改同一 parameter，`Graph63FrameworkResources._require_owners`（`ember/graph63_framework_resources.py:64-90`）和 storage 地址均未必变化。`checkpoint_engine_worker.py:133-152` 的 post-hook 还会处理 quant/post-load weights，并将异常吞为 warning；门禁若置于该 `try` 内就不会传播拒绝。门禁必须包住**实际调用**及 post-hook 的写期，位于可吞异常区外，或禁止 active lease 时执行该 callable；仅在 getter 校验不够。PyTorch 直接 `copy_`、第三方 plugin/native/IPC 写若绕过所有受控入口，也不能宣称普适排他性；首版须声明闭合的部署可达面并在其他写入口 fail closed。
3. **实际 CUDA replay stream 必须由 native 捕获并 drain。** 合格 v2 `CUDAGraph.cpp:902-965` 的 `replay()` 在函数内以 `at::cuda::getCurrentCUDAStream()` 提交 `cudaGraphLaunch`，没有内部同步。若 Python `enter_replay(stream)` 先登记一个 stream，随后当前 stream 改变，`complete_replay` 可等待错流并提早释放 graph/module/peer。受控 native replay 入口须原子接受 lease、读取**实际** stream、launch 后在同流记录完成 event；封住所有可绕过 lease 的 `replay()`/raw exec 调用。`begin_drain` 拒绝新提交，等待所有已登记 stream/event 完成，再销毁 exec/graph/event，最后关 module、VMM、attention、communicator；不能以调用方布尔 `drained=True` 作为设备回执。
4. **同线程 TLS、device/context 和非空 pool。** 合格 v2 `hook.cpp:288,4453-4472` 的 allocator cursor 是 `thread_local`；`CUDAGraphParallel.cpp:211-219` 的 shell 读取 ambient current device，pool `{0,0}` 会新建。native build/finish 必须在同一 OS 线程/TLS region 或有可 pin 的显式 region handle，核实际 `CUcontext`、device、既有非空 pool 的 owner 与 scope，且 VMM cursor 检查紧贴 finish。Framework manager 的全局 epoch/锁不能替代这些 ambient 状态；CPU fake 应覆盖换线程、空/错 pool、错 context 与 VA 相同但 backing 换代。
5. **generation/nonce 不能由名字或 PID 冒充。** `BindingScope`（`ember/binding_identity.py:29-55`）的 `group/generation/context` 当前只是字符串；`Graph63FrameworkResources` 只读取 `pin.scope/epoch/live` 和 `require_current()`（`:81-90`）。新 manager 应由 TP coordinator 分配跨 rank 一致、不可重用的 group generation，并为每 rank 另给不可复用 owner nonce/epoch；group 同名重建、对象 ABA、地址复用、失败后再置 `live=True` 均拒绝。acquire、native build、Ready 和 replay 各验证同一 receipt。任一结构性 mutation 在排他 lease 活跃时拒绝；KV/req 数据内容和 push counter 的正常进展有单独同步协议，不改资源代次。
6. **output 借用的活期与内容时效需分开。** `GraphSharedOutput`（固定 fork `graph_shared_output.py:23-73`）缓存进程共享 backing，并返回 `buffer[:rows]`；下一请求可能覆写相同地址。合格 v2 旧 output `at::from_blob`（`CUDAGraph.cpp:1614-1641`）无 deleter。新 owner-aware tensor 须持有真实 storage lease 到最后 Python 引用，并给 GC 延迟/释放线程/GIL 明确策略；这只保内存安全，不能保值不变。服务若需在下一请求后保留输出，应在消费者完成前禁止复用，或复制到独立 owned buffer，避免任意长 Python 引用让共享输出和 drain 永久无法关闭。graph drain 与 output 借用归还分两阶段验收。

## 其他可核事实与成本边界

- 现有固定 fork 的 `_require_graph63_static_inactive`（`model_runner.py:1297-1305`）仅看 static runner/attempt，不是有控制锁的 native owner lease；`alloc_memory_pool`、attention backend 重建、decode recapture、model 对象替换有局部 guard，`flashinfer_backend.py:1240-1293` 的同对象 `init_cuda_graph_state` 可直接重建 wrapper/storage。`parallel_state.py:2126-2146` 的 destroy 将 `ca_comm` 置空后 collective 关闭 workspace；`symm_workspace.py:242-247` 的 close 清实际 owner/views，不能用缓存的 finalized/capacity 判活。所有这些调用点都需前置 gate，且 group teardown 的拒绝必须跨 rank 一致。
- `ValidatedCurrentV2Sections.require_live()`（`ember/current_v2_sections.py:128-157`）重查 catalog、registry、output/allocator/generator/event/function owner 与 push bytes；并不把 Python owner 变成 C++ 强 pin。`PushGroupReady.close()` 只消费 `drained/graphs_destroyed/communicators_closed` 布尔声明。native lease 要持 section bytes、module/function、tensor/FlashInfer、push peer、event/generator/VMM/output owner 到各自最后使用时点；失败后保留未清理 handle 状态以安全重试。
- `CurrentTensorResources._check_current_tensors()`（`ember/current_tensor_resources.py:185-188`）目前每次查询全量 snapshot，降低为 O(1) epoch/单 token 热路径仅在所有结构性 mutation 都经过门禁后才安全。`PushGroupReady.current_packed()`（`ember/push_group_ready.py:268-285`）仍每次做四 rank 全组 snapshot；129 push 的既有本地约 2.4 s fake 成本线索不会自动因 tensor pin 消失。应分别测 acquire 扫描、逐节点 resolve、push 全组 pack、跨 rank 发布、drain/GC 在 h20 同机的并行墙钟；不得把单项 CPU 减少推成模型净收益。

## 最小 CPU 实现与验收顺序

1. 先固定可达 mutation 清单与共同 TP 控制点，在任何写/collective 前给一致 verdict；逐入口 fake 负例覆盖权重 disk/distributed/tensor/ipc、checkpoint callback、memory saver tags、KV/req storage、FlashInfer reset、output backing 和 group destroy。不能统一 gate 的入口在 active lease 下显式禁用；合法每步内容更新继续允许。
2. 再实现 Framework owner manager：跨 rank group generation、rank nonce/epoch、同锁 acquire/拒 mutation、`PINNED→READY→DRAINING→CLOSED/INVALID`；输出不可复活 receipts，并接 `Graph63FrameworkResources.pin`。CPU 证明同名 group/同 VA/同对象内容写/失败重入拒绝，非结构性 req/KV 值更新允许。
3. 定义可传入 qualified v2 的 C++ native strong lease 与 host section owner；fake 验证 function/module/peer/TLS/context/pool 换代在 build/finish/Ready 前拒绝，错误清理恰一次。真实 handle/物理 backing 留 GPU 验。
4. 受控 replay 入口记录实际 stream 与完成 event，阻止新提交并等待全部完成后按序 destroy；output 借用令牌独立保持 backing，测试 GC 延迟、borrow 归还、共享 buffer 覆写/复制选择。跨 rank 任一 drain 失败全组 abort，不能让剩余 rank 继续 replay。
5. CPU 合同通过后主 Agent复评实施成本和真实 provider 余量，再决定 CUDA/模型验证；若静态 smoke 证明基础 plan/通信无法准备，应先改资源来源，不继续堆租约局部优化。
