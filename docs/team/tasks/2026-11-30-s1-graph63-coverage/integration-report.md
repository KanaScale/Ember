# S1 graph63 / Foundry Integration 只读核对

- 状态：完成本地 oracle 与固定源码审计；push-only 新模板路径仍是设计，未实现或 GPU 验证。
- 改动：仅本报告；没有改 fork、CPU binder、producer 或 overlay。
- 验证：标准库只读解析 JSON 参数、固定 fork `git rev-parse HEAD` 与 `git status --short`、源码逐行核对。无 SSH/GPU/模型运行。

## 版本、样本与资源分类

固定 SGLang fork `experiments/runs/sglang-foundry-dep-b8eab` HEAD 为 `b8eab207d843333be3a5a6739678dd59fe47e89a`，本地 fork clean。主仓库中的 `ember/collective_binding.py`、`ember/group_registration.py` 和 oracle 目录为未跟踪工作成果；未用 HEAD 覆盖这些文件。Foundry rc5、torch 2.14.1+cu130、FlashInfer 0.7.4 及 Runtime 构建哈希见先前 `s1-real-providers/integration-report.md` / S0 证据；本轮未重新核服务器 installed overlay、二进制、driver 或上游兼容性。

本地样本 `experiments/results/h20-2026-11-30-s1-single-bucket-oracle/graph_63_FULL_t1_r1_UX_pcN.json` SHA256 `3be433eea725912879f2f27ac34c6803939c8d500983681b0d3fe851d28a0be8`；同目录 `.cugraph` SHA256 `24faad855e88b3e85188fcf7e232a05704f156c034b2a0a14d167342110d08ef`，`ember-gemm-calls-63.json` SHA256 `0e84251dff374577616106aeacf68db019b517ab2ffbf6e5a4b3b8d864d5b33c`。这些是历史**代表 rank 0** oracle，不能成为目标 rank 的参数或 LOAD 输入。

标准库解析 rank 0 JSON 得到 1,095 节点（1,094 KernelNode、1 EventRecordNode）、1,094 条 JSON dependency、`allocator_events.events` 为 0 条、1 generator、`output_tensors.tensors` 为 1 个；其中 129 个精确符号 `all_reduce_1shot_push_kernel<BF16,4,PDL>`，无 pull 符号。129 个 80-byte `<QQII6QI4x` push 参数均为 rank 0、`num_vecs=640` 即 10,240 bytes，只有一组归档 peer slots/epoch/multicast/stride，旧 `slot_bytes=917504`；input 指针有 3 种、output 指针有 2 种，旧 binary hash 为 `12822575677175411466`。上述地址/hash/stride 是**旧 capture oracle**，新路径必须从当前 rank communicator、当前输入/输出 TensorView、当前编译模块取得，不能复制。

| 本图通信对象 | 当前来源与证据 | 状态 |
| --- | --- | --- |
| 129 个调用语义、size/order、push 80-byte ABI | 新公共 recipe + 当前 `ResourceCatalog`；固定 `ember/collective_binding.py:62-85,199-212,279-296` 可 CPU 校验/打包，`tests/test_collective_binding.py` 有现存 fixture | CPU 机制已有；本图 129 条真实当前 recipe/provider 未接通 |
| 4 个 peer push slots、slot stride、local epoch、可选 multicast VA | 当前 `CustomAllReduceV2._lease` 和 `obj`；`symm_workspace.py:131-193,350-393` 物化并创建 `PushPlane` | 固定 fork 的实际资源入口已有；导出为新模板 binder 的当前 lease/回执未实现 |
| 图输入表、pending、IPC/VMM graph-input registrar | push 不读取：`custom_all_reduce.cuh:61-67,151-222` 的 `AllReducePushParams` 无 table；`custom_all_reduce_v2.py:516-529` 仅 `use_graph` 分配 row | 本图应无注册；任何 pending/registered row 非零或派发为 pull 均拒绝，不添加旧 observation sidecar |
| 跨 rank ready 与失败处理 | 四 rank communicator/workspace 创建在当前进程，须同代次、同 129 次语义顺序、均 live 并由外部 coordinator 投票；`GroupRegistration` 当前只接受含 pull | push-only group gate 尚缺；不能直接调用现有 `GroupRegistration` |

## 固定 fork 初始化与执行时序

`distributed/bootstrap.py:113-115` 在组建立前执行 Foundry `before_parallel_init` 绑定当前 rank region。`custom_all_reduce_v2.py:282-305` 按拓扑/配置建立 `_peer_ptr_table` 与对称 workspace lease，`:340-363` 初始化 IPC/VMM manager 和延迟的 communicator。`base_runner.py:269-283,380-387` 在模型准备后、CUDA Graph capture 前调用 `finalize_symm_workspaces()`；`symm_workspace.py:131-166` 要求不在 capture 中，跨 rank 核对容量、分配 peer slabs、把本地 slab 清零、CUDA synchronize 后 barrier；`:178-193` 建立 slots、**零初始化的 local epoch** 和容量；`:302-306` 说明 lease 首次 accessor 的隐式 finalize 是 collective，所有 rank 必须一起进入。`all_reduce.py:59-94` 的 `PushPlane` 只记录 caller 拥有的 zero-filled peer views 与 local counter；初始化成功及 owner live 要有当前回执，不凭旧地址相同。

`parallel_state.py:648-670` 把 `ca_comm.capture()` 包在 graph capture context；`custom_all_reduce_v2.py:404-413,481-529` 的 `use_graph` 是 zero-copy input 表选项，而 push 可以在 `use_graph=False` 时仍作为 kernel 被 CUDA Graph 捕获。`capture()` 在离开 capture 后调用 `_register_graph_inputs`，但 `:550-552` 在 pending 为空时直接返回。对 graph63 不应调用或伪造 pull 表注册。当前 `foundry_custom_ar_probe.py:73-96` 的历史 TP2 push guard 检查 finalized workspace、空 pending/rows 并在 LOAD 前检查旧归档；其 TP2 准入 (`:9-14,69-72`) 不可直接套到 TP4 本图，也不能用旧归档校验作为新模板证据。

push kernel 的真实同步依赖更强：`custom_all_reduce.cuh:151-222` 按当前 rank 向四个 peer slot 写入，轮询本地四个 slot 后归约，最后 `epoch.commit()`；`communicator.cuh:50-68,265-295` 以 local epoch 的两相位选择 slot，`:128-133` 定义四 peer workspace 指针、epoch、multicast 与 stride。`symm_workspace.py:163-166` 的首用清零/同步/barrier 和同一 communicator lease 在整个 replay 生命周期持续有效是必要条件。四 rank 必须以相容次序各执行 129 次 push；只让代表 rank replay、其他 rank Idle 会停在轮询。全组 Ready 只能在每 rank 图已绑定并确认 push 序列/资源后发布，随后协同 replay；CPU 状态门禁不能代替实际跨进程 barrier 或 GPU 同步。

## push-only 最小安全门禁与失败策略

`ember/group_registration.py:62-123` 明确要求至少一条 pull；其 `begin_native/record_native/commit_ready` 针对 graph-input registrar 和 peer table 回执。graph63 **没有 pull**，故不能传入该类，也不应造一个虚假的 pull 行使它通过。`CollectiveBinding.prepare` 的纯 push 分支可在单 rank 无 registrar 时 CPU 打包 (`ember/collective_binding.py:214-248,279-296`)，但它并非全组 Ready 或真实 native 生命周期证明。

建议另建仅 graph63 首候选使用的 one-use `PushGroupReady`（主 Agent 决定接口）：

1. 输入四 rank 当前 `BindingScope`、129 条 `CollectiveRecipe`、`ResourceCatalog`、`CommunicatorResources` 与 provider 对 workspace finalized/zeroed、peer mapping、epoch 已初始化且处于可启动相位的**显式回执**；固定 BF16/TP4/单节点/SM90/source hash/无算法 override 的准入。对同 group/generation/compatibility、唯一 rank 0–3、同调用 ID/顺序/size 10,240、仅 push、无 pull row 做全组 preflight。各 rank 的 context/device/VA 可不同。
2. 用当前 catalog 解每次 input/output，检查 BF16、16-byte vector 对齐、两者不重叠、size 不超当前 slot；对当前 communicator 检查四 peer slot 各覆盖 `8 * slot_bytes`、本 rank epoch 8 字节、owner live、当前 `PushPlane` 关联同一已 finalized workspace。129 次新 pack 的 80-byte ABI、rank、slot/epoch/stride 必须来自本 rank 回执；不使用代表 rank 的旧字段。表/pending/registered rows 应为零，push 配方不得含 table row；可选 multicast 地址按当前配置验证。历史 stride 917504 只用于说明 oracle，不设为新地址/布局条件。
3. 四 rank 各完成单图建造、当前函数/参数/metadata/输出资源验收，协调器收集 live lease 与 push 序列回执后才发布 Ready；所有 rank 同步开始 replay。epoch 需在**当前状态**可安全启动：新 communicator 首用可验证零初始化；若先前 warmup/replay 已推进 phase，必须由 native provider 给出无 in-flight 使用及相容相位/序列证明，不能机械要求 epoch 始终为零或从旧记录复制 epoch 值。
4. 任一预检失败、实际派发变为 pull/其他算法、资源失效、某 rank 未到 Ready 或任一 GPU/输出错误，都禁止整组 Ready/replay；已进入 native/图执行时停止新请求、排空并销毁该次 graph，关闭当前组 communicator/workspace，使用新 generation 重建。不要清零仍被 peer 使用的 slot/epoch 充当局部 rollback；没有逐事务撤销 API。超时/进程退出要由外部 transport/服务进程组协调处理。

**可证伪首图条件**：目标非代表 rank 不打开自己的旧节点归档、没有完整模型 capture；四 rank 新配方各有 129 个 push 且其 `PushWorkSpace` 全来自当前初始化，输出与固定参考一致。该条件仍依赖 attention、allocator/generator、事件/输出、当前函数与 Foundry producer 的其他显式 provider；其中任一只可由旧 rank 归档得出则停止新模板兜底，先补对应接口。graph25 的 pull/new-table 回执另验，不能从 graph63 推广。

证据分级：`CollectiveBinding` push pack 与 `GroupRegistration` pull CPU 门禁是**已有 CPU 验证**；2026-11-29 TP2/TP4 的 push 独立 LOAD 正确性是**历史固定归档/overlay GPU 结果**；本图共享模板、TP4 当前资源全组 Ready、非代表 rank 免 capture、模型收益均**未实现/未验证**。需要独立 Reviewer 对照原始二进制完整边与当前 fork 的 ABI/初始化顺序，再由主 Agent 决定是否实现 push-only gate。资源清理：本轮没有进程、GPU 预约或临时外部文件。
