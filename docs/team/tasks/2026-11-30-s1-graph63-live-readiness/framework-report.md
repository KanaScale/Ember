# graph 63 live readiness / Framework 只读审计

- 状态：完成源码审计；CUDA/native Ready 未验证。
- 结论：固定 fork `b8eab207d843333be3a5a6739678dd59fe47e89a` 加当前 opt-in 工作树仅证明可把 decode runner 构造停在完整 capture 前，并保留 eager 路径。静态 gate 检查了若干当前对象和 FlashInfer 缓冲区，但首次真实 decode plan、push symmetric workspace/epoch/peer slab 回执、排他 owner generation 与设备 Ready 均未建立；不能把 `static-prepared` 解释成可执行 graph 63。
- 改动：仅本报告；未改 fork、smoke、接口或测试。
- 验证：本地只读 `git rev-parse HEAD`、定向源码行审计及工作区 `git status --short`；无 SSH/GPU。工作区含大量既有未提交文件，未处理。

## 精确入口与条件

1. 正常 opt-in 启动由 `model_runner.py:1304-1337` 读取 `EMBER_GRAPH63_STATIC_PREP_SMOKE=1`，进入 `cuda_graph_setup.py:499-550`。该函数先创建 `GraphSharedOutput`，然后 `EagerRunner(run_warmup=True)`，要求 prefill 为 eager runner，接着构造 `DecodeCudaGraphRunner(...prepare_graph63_static_only=True)`；只在完成 `finalize_cuda_graph_capture` 后保存 `graph63_static_decode_runner`，返回 `GraphCapture.decode.runner=None`。异常清掉 owner 并置 phase=`failed` (`cuda_graph_setup.py:551-554`)。`model_runner.py:1338-1346` 因此发布 `decode_cuda_graph_runner=None`、`decode_cuda_graph_captured=False`。这个路径的普通 decode 走 eager，不会 replay 未捕获对象。其固定配置/一次性启动 gate 在 `cuda_graph_setup.py:~465-496`，runner 的 Qwen3 BF16 TP4/1..64 bucket gate 在 `decode_cuda_graph_runner.py:~272-313`。
2. `EagerRunner.__init__` 调 `warmup()` (`eager_runner.py:142-144`)。`BaseRunner._warmup` 在任何设备准备前先写 `_kernel_warmed_up=True` (`base_runner.py:259-267`)，CUDA 分支依次预建若干通信资源、模型 hook、megakernel、`finalize_symm_workspaces()` (`269-283`)，其后还可能 FlashInfer autotune (`292-298`)；autotune 调 `_dummy_run`，即可能执行模型 forward (`441-460`)。`_kernel_warmed_up` 是已进入标志，不能作为 warmup 完成或无 forward 的回执；phase=`eager-warmup-done` 仅说明该 Python 调用正常返回。
3. `CustomAllReduceV2` 构造时先注册 push slot、申请本组 `WorkspaceLease` (`custom_all_reduce_v2.py:287-305`)，`obj` 首次访问才通过 lease 创建 communicator (`355-363`)。`finalize_symm_workspaces()` 遍历当时已登记的全部 workspace (`symm_workspace.py:522-534`)；晚到的 request 可形成新 workspace，lease 首次使用时还能惰性 finalize (`479-510,333-336`)。`_Workspace.finalize()` 校验 rank 布局，分配 symmetric storage，零化本地 slab、同步并 barrier，构建 push/pull plane、`ControlPlane.epoch`，再 barrier (`symm_workspace.py:131-215`)。成功返回可说明这些步骤在本进程走完；需逐组确认实际 custom AR lease 是否已涵盖 graph 63 的 push 容量/所有 peer。`ControlPlane.epoch` 是 push kernel counter (`350-391`)，不是模型或 workspace owner generation。
4. FlashInfer `init_cuda_graph_state()` 仅重置 wrapper dict 并分配/触碰 KV indices 等固定 buffer (`flashinfer_backend.py:1240-1293`)。wrapper 创建引用 workspace、indptr、indices、last page buffer (`1295-1325`)。真实首次 decode 计划在 `init_forward_metadata_out_graph(..., in_capture=True)` 中：先准备 wrapper，调用 `indices_updater_decode.update`，再把 `begin_forward` 换成 `fast_decode_plan` (`879-918,980-984`)；普通 `begin_forward` 触发 plan (`2043-2090`)。当前正常 capture 的调用点在 `decode_cuda_graph_runner.py:1628-1643`。静态构造在 `decode_cuda_graph_runner.py:795-823` 提前返回，因此没有走此计划入口。`fast_decode_plan` 需要此前真实 plan 建立的 `_cached_module`，源码注释直接指出这一先决条件 (`flashinfer_backend.py:980-984`)。固定 fork 源码不能证明独立于 capture 的首次 plan 安全性；FlashInfer 依赖包与 GPU 行为需固定版本实测。
5. **push 与 pull 的通信回执不同。** 对强制算法，`use_graph = self._can_use_graph() and not algo.is_push()` (`custom_all_reduce_v2.py:499-503`)；自动选择的 push 分支也返回默认 `use_graph=False` (`125-146`)。只有 `use_graph=True` 才调用 `_allocate_graph_row()` 并在 capture 退出后注册图输入 peer 行 (`516-529,535-600`)。已清点的 graph 63 为 129 个 push、零 pull，因此不能要求或臆造 129 行图输入 peer 表。push 使用 `self.obj` 的 symmetric workspace 与 `ControlPlane.epoch` (`custom_all_reduce_v2.py:355-363,516-523`; `symm_workspace.py:370-391`)；这里应验证当前 peer slabs、counter 和 kernel ABI/参数与真实 graph 节点一致。未来 pull 图或结构变更才另设 graph-input peer row 注册 gate。

## 现有标记的证明力与缺口

- opt-in 的逐 rank `EMBER_GRAPH63_STATIC_PREP` 由 `model_runner.py:341-365,1358-1366` 在 startup 末尾输出：rank/GPU、`graph63_decode_capture_calls`、`decode_cuda_graph_captured`、`_kernel_warmed_up`、prepared/capture_complete、bucket/max、phase、attempts。`DecodeCudaGraphRunner.capture()` 在入口递增计数，失败尝试也计入 (`decode_cuda_graph_runner.py:1454-1460`)。四 rank 皆报 `capture_calls=0` 可以证明**该 Python 方法未进入**；不能排除 eager autotune forward、其他 capture/plan、native graph 构造或旧归档打开，需要各自计数/跟踪。默认 arm 该计数预期至少 1，仍是入口计数而非完成回执。
- `graph63_static_owners` 只是 model、KV/req pool、buffers、registry、attention backend、shared output 的 Python 强引用快照 (`decode_cuda_graph_runner.py:804-822`)。若对象内部 storage 被换代或 group/workspace 关闭，它不提供排他 pin/epoch。`model_runner.py:1297-1305,1842-1844` 对重复图初始化/role switch 有局部拒绝，不能覆盖所有内存池 resize、FlashInfer state 重置、communicator 生命周期和借出 output 的 drain。
- 当前 `_validate_graph63_flashinfer_graph_state` 只核对 wrapper 相关缓冲区等静态形态 (`decode_cuda_graph_runner.py:~313-359`)；未调用或证明 plan。workspace 的 `finalized` 是本地 `_capacity is not None` (`symm_workspace.py:127-129`)，不单独证明 push peer slab 的当前可见性、远端存活或下一次 replay 的 counter/slot 语义。

## 最小 live 回执与 provider 契约（下一受控实验）

| 边界 | 必须取得的 rank-local 回执与拒绝条件 |
| --- | --- |
| eager warmup | 在 `_warmup` 入口/正常返回分别计数，记录失败 phase、实际 `_dummy_run`/autotune forward 次数；`_kernel_warmed_up` 不参与 Ready 判定。 |
| push workspace | 对固定 TP group，记录 request owner/group、lease 与 workspace 身份、请求/最终 slot bytes，按真实 call 的最大输入 bytes 校验容量；80B 参数 pack 与数据 plane slot 容量是不同量。记录 `finalize()` 进入/成功、capacity、peer slab 数与 rank 映射、两次 barrier 完成、当前 `PushPlane` 的 workspace/counter storage 身份及 epoch 用法。对 129 个 push call 核对实际 algo、ABI、参数与当前 workspace/epoch 的对应关系；缺任一当前资源即 abort。graph-input peer row 不是此图 push 的验收项。 |
| FlashInfer decode plan | 记录 batch1 wrapper 数/身份、workspace/indptr/indices/last-page buffer storage 身份与 shape/dtype、真实 `begin_forward/plan` 调用次数及成功返回、`_cached_module`/plan 状态、后续 replay 更新入口；若首次 plan 未运行，明确 `plan_ready=false`。在固定依赖版本上单独检验 out-of-capture plan 能否建立与 capture 路径相同的状态。 |
| 当前 owner/epoch | 由 Framework 对 model、385+embedding 权重、64 对 KV、req map、decode inputs/output、attention buffers、communicator/group 给出同一 rank/scope/generation 的显式租约和 storage 身份；Runtime 只验此声明。资源替换/resize/关闭时递增 generation、使旧 binding 失效；保持租约至 graph drain、借出 output 最后一次使用完成。`ControlPlane.epoch` 另记其 kernel-counter 身份与值，绝不充当 binding generation。 |
| 全组发布 | 每 rank 同一 template/ABI 与各自当前资源回执，跨 rank barrier/push peer slab 可见性和 native graph build 回执全部成功后再 Ready；任一 rank 缺 plan、push workspace/epoch、owner pin 或 build 就整组 abort。最后以受控模型输出证明可执行，随后同机测并行墙钟与稳态。 |

最小下一实验应只增加上述关键计数/回执，不把当前 smoke 的 `static-prepared` 升格为 full Ready。优先单独证伪：**不进入完整 `DecodeCudaGraphRunner.capture()` 时，能否在固定版本上完成 batch1 FlashInfer 首次真实 plan，拿到 graph 63 push workspace/epoch/peer slab 当前回执，并保持 owner 到 graph drain**。若不能，先改 provider 接缝或放弃该 capture-free 方案，避免叠加局部标志。

- 契约影响：需要主 Agent 定义 Framework 的 `owner_generation + lease + actual storage token`、FlashInfer plan receipt、custom AR push workspace/epoch/peer slab receipt，并与 Runtime 的 graph build/整组 Ready 对接；pull graph-input peer row 属其他图形态，本图不要求。本任务未改 canonical 契约。
- 计划复评：源码支持“静态对象构造可停止在 capture 前”的有限假设，不支持“完整当前 graph 63 可运行”。下一步成本集中在计划/通信注册/排他 pin，而不是再扩 Python prepared 标志。建议继续有界 live 观测，GPU smoke 的输出仅按其实际范围解释。
- 独立核验：主 Agent 指出 push 分支不注册 graph-input peer row，已按 `custom_all_reduce_v2.py:125-146,499-523` 复核并修正；外部 FlashInfer 私有字段和 native 分配/push peer slab 可见性尚未交叉验证。替代解释是 eager warmup 或其他入口已做部分计划/资源准备；需调用计数和对象身份区分，不能由当前 marker 推断不存在。
- 风险、失败尝试与已排除原因：原报告误将 pull 的 graph-input peer row 注册套用于 129 个 push 节点，已更正。当前 source 级缺口是静态路径绕过 `init_forward_metadata_out_graph(...in_capture=True)`，以及尚无 push workspace/epoch/peer slab 的现场回执；静态 buffer 非空不足以补齐。
- 未完成 / 下一步：Performance 负责人在已授权 GPU 窗口按当前计划完成 smoke；主 Agent 据结果决定独立的 plan/peer/owner receipt 实验并安排 Reviewer。Framework 需提出真实 provider API，不应从旧 rank0 地址推导来源。
- 资源清理：未启动进程、GPU 作业或预约；不适用。
