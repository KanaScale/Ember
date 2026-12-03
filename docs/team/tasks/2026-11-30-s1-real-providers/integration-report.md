# S1 / Foundry Integration 首轮只读审计

- 状态：完成本地源码审计；真实 registrar、共享模板生产和 GPU 输出均未验证。
- 改动：仅本报告。没有修改 fork、overlay、生产代码或 canonical 文档。
- 验证：`git status --short`、固定 fork `git rev-parse HEAD` / `git status --short`、源码逐行核对及 SHA256；无 SSH、CUDA、GPU、模型运行。

## 集成版本与来源清单

| 组件 | 本轮可证实身份 | 限制 |
| --- | --- | --- |
| Framework | 本地固定 SGLang fork `experiments/runs/sglang-foundry-dep-b8eab`，HEAD `b8eab207d843333be3a5a6739678dd59fe47e89a`，本地 fork `git status --short` 为空；主仓库 HEAD/dirty 另见 S0 | 只是本地冻结副本；当前服务器安装代码是否与之逐文件一致，本轮未复核 |
| Foundry | S0 服务器环境元数据 `foundry-core 0.1.0rc5`；本地 `graph_ops.py` 快照 SHA256 `ce3819c2b88536d5467895dd4174e87e91bdf7c15a5792ea77b7846de175d989`；`prepare_foundry_custom_ar_probe.py:6-10` 固定 rc5 `hooks.py` / `pins.py` 原始源码哈希 | 本地没有完整已安装 Foundry Python 树；快照/补丁锚点不是上游稳定 API；实际服务器 overlay 应在实验前重核 |
| PyTorch/CUDA | S0 `current-packages.json`: Python 3.12.16，torch `2.14.1+cu130` | `+cu130` 不是当前 driver/toolkit 全身份，未复核 |
| 通信库 | 上述 fork `custom_all_reduce_v2.py` SHA256 `0411af65b3978402d2df48c3c53abbe7e85479b3a797bb9f51bb72a9110adff6`；overlay `foundry_tp4_pull_probe.py` 当前 SHA256 `7401099ac12e55847ea8493469f3bf51fee9b36c7d377f6f954b19628128070d` | 后者在主仓库为 dirty；历史 TP4 合格 overlay 不应自动等同当前文件；IPC/VMM 注册是该 fork 私有入口 |
| Attention | S0 环境元数据 `flashinfer-python 0.7.4` | tactics、编译缓存和当前运行模块未复核 |
| Runtime/归档 | S0 `operator-provenance.json` 对应服务器 `foundry-operator-runtime-20261130b/python/foundry/ops...so` SHA256 `49df293aad18ba68e16fc9094babf0e8b221e8e38b76f43d8d335cdda0443310`；历史完整归档 `/home/kanascale/Ember/experiments/runs/tp4-operator-calls-2026-11-30c/save/archive` | 构建哈希仅为身份线索；本轮未取回该构建的完整依赖链，也未核对当前服务器 binary；旧归档不是新模板的合法来源 |

既有可复用经验见 `docs/experiments/sglang-communication-resource-contract.md`：TP2 push 只依赖当前 workspace/epoch，TP4 graph-table pull 还需注册表；历史独立 LOAD 使用原生 IPC/VMM 注册而非复制旧 peer 地址。`docs/team/tasks/2026-11-30-s0-s1-cpu-binding/s0-evidence.md` 已列出旧归档 provenance 与缺口。本轮没有核查上游新发布是否修复或替换这些 fork 入口；升级兼容性记为未知，不能替换合格基线。

## 实际调用时序与可复用接缝

1. `foundry_adapter.activate_foundry` 在固定 fork `utils/foundry_adapter.py:274-304` 每进程激活并校验 integration API `:248-262`；`distributed/bootstrap.py:113-115` 在并行资源建立前调用 `before_parallel_init`，源码注释明确先绑定 rank 的 allocation region。当前进程重新初始化不可由旧地址相同替代。
2. `decode_cuda_graph_runner.py:1312-1328` 以 Foundry `capture_scope` 包围 `_capture`；`:1392-1402` 中 SGLang `graph_capture` 和 backend session 仍执行；`:1407-1461` 所有 rank 按相同 shape/variant 顺序迭代；`:1495-1511` 先初始化 attention metadata，随后 `run_once` 做图内 prep；`:1577-1603` 再调用 backend `capture_one`。`full_cuda_graph_backend.py:144-165` 的 Foundry `capture_one` 返回 `(graph, output)` 才跳过 native capture。固定 fork `parallel_state.py:648-670` 把 `ca_comm.capture()` 放在 graph capture 外层；`CustomAllReduceV2.capture` 在离开捕获、确认 stream 不在 capture 后才调用 `_register_graph_inputs` (`custom_all_reduce_v2.py:535-558`)。因此必须保留该注册时序，不能在尚处于 CUDA capture 的回调里交换句柄。
3. 真正 registrar 是 `CustomAllReduceV2._register_graph_inputs` (`:550-558`)：根据当前 pending 首指针是否 VMM 分流，IPC 路径 `:560-582` 在组内 `all_gather_object` 并打开 peer handles；VMM 路径 `cuda_vmm_utils.py:1025-1283` 计算当前分配基址、交换 handles/元数据、映射 peer VA 并写表。两条路径都调用 `register_peer_mapped_inputs` (`custom_all_reduce_v2.py:589-600`)；该函数拷贝 device 表、`torch.cuda.synchronize()` 后增加行数并清空 pending。VMM 映射失败仅释放此次 `new_mappings` (`cuda_vmm_utils.py:1261-1265`)，不能据此宣称表/整个通信组已事务回滚。
4. `CollectiveBinding.prepare` (`ember/collective_binding.py:214-258`) 先从当前 `ResourceCatalog` 解析 pull `TensorView`，按 recipe 顺序构造 `(row, call_id, current address, nbytes)`，再要求 `registrar.register/rollback/unregister`；`:260-277` 只接受 complete + visible 且四 peer 行完整、本地指针等于当前输入；`:279-296` 才打包 ABI。`CommunicatorResources.validate` (`:120-151`) 要求 TP4、新表、当前 workspace/epoch/semaphore 等 live lease。**当前 CPU 协议与私有 native 接口尚不等价**：native 只消费 `_pending_graph_inputs`，不返回 receipt，也没有逐事务 `unregister` / 逐行 `rollback` API。直接做简单 wrapper 会在错误路径违反契约。
5. 当前 TP4 overlay 的旧依赖是 `foundry_tp4_pull_probe.py:13-28` SAVE 观察 `_pending_graph_inputs` 和行号，`:40-75` LOAD 从 `saved_calls` 补 pending 再调用 native，`:78-84` 还要求历史/当前 workspace 指针逐项相等，`:140-167` 读取该 observation 并验表。替代条件是：公共 collective recipe 提供顺序、算法、大小、行号；每 rank 的当前 `ResourceCatalog` 提供输入地址和生命周期，当前 communicator 提供 workspace/epoch/table/semaphore；原生 registrar 基于**当前** pending 做 IPC/VMM exchange；以新表、完整 peer 行、local pointer 匹配和组内 Ready 回执验收。旧 JSON、其 saved_calls、旧 peer 地址、旧 workspace 相等判断均不再作为新路径输入。
6. Foundry `graph_ops.py:896-930` 仍从 `workspace_dir` 扫描**每 rank 自己的** graph files 并 `start_graph_builds`；`:933-971` 逐 shape 按存档顺序 finish，消费 output spec。该 rc5 快照不支持从一个公共模板直接构建其他 rank。可复用的是 capture loop 中 allocator event 恢复的相对位置 (`:896-903`)、每 shape key 次序验证 (`:933-955`) 和 Loaded graph 生命周期；生产器/manifest/reader 必须另接，不能把 CPU `ProgramTemplate` 直接喂给 `.ert`/旧 `.cugraph`。

## 代表 rank SAVE 的跨 rank 边界

`decode_cuda_graph_runner.py:1407-1461` 对各 rank 运行相同 shape/variant 循环；模型 `run_once` 包含真实通信；native fallback 每 shape warmup 有 TP barrier 与 forward (`full_cuda_graph_backend.py:181-195`)，捕获路径也调用 forward。`custom_all_reduce_v2.py:481-529` 只有在实际图路径选择 pull 时才为该 rank 分配表行；`:560-582` / `cuda_vmm_utils.py:1073-1127` 的 IPC/VMM 注册都要求同组所有 rank 参加 collective，VMM 还要求同一 input count (`:1132-1139`)。所以“只让代表 rank SAVE，其他 rank 空闲”不可行。各 rank 至少需同步执行与代表 rank 相容的通信序列、注册序列、workspace 初始化和 peer 协商；其他 rank 是否可用轻量通信替身代替全模型 forward/capture 是**设计假设**，未由这些源码或 GPU 实验证实。更稳妥的首切片先沿历史完整 SAVE 获得公共模板，同时在独立 LOAD 上证明目标非代表 rank 不读旧节点归档、不做完整 capture；生产期免 capture 另立证据门槛。

## 最小实现切片、错误与反证

- **先改契约提案，由主 Agent 决定**：把 `CollectiveBinding` 的 `register/rollback/unregister` 与固定 fork 的实际生命周期对齐。可选最小方案是一个只支持**新建整组 communicator、一次性连续注册**的 TP4 native registrar：跨 rank CPU preflight 顺序/数量/大小与所有当前资源均 ready；在 graph capture 结束后，各 rank 各自填 current pending；同步调用原生 `_register_graph_inputs`；读取当前 device 表并生成 receipt；全组投票后才公布 Ready。注册失败或部分成功则整组 abort，丢弃本次 graph/communicator，drain 后整体重建，不复用表。成功后的 unregister 随 communicator owner 完整关闭；若仍要求逐事务 unregister/rollback，须为 fork 实现并验证新原生 API，不能用 `comm.close()` 假充本事务撤销。
- **最小 CPU 负例**：各 rank preflight 一方缺 resource/row 乱序/大小不符而其余等待注册；部分 native 注册或读表失败时 receipt 禁止发布、所有 rank abort；callback 重入/旧 generation/非新表/异组/不支持拓扑拒绝；关闭前图未 drain 拒绝；相同地址但 owner 已失效拒绝；push 不触发 pull registrar。需模拟 native callback 和协调器失败注入，不宣称这些测试等于 CUDA/模型验证。
- **GPU 证伪条件（后续预约后）**：固定 Qwen3-32B BF16 TP4、一个非代表 rank/一个 pull shape，独立 LOAD 禁止打开目标 rank 完整节点归档并记录 capture scopes；当前资源生成 expected row，原生注册后 table 每 peer 非零且 local = current input，输出与参考一致。若注册仅在 full forward/capture 才能生成正确 input 或 archive output/allocator metadata 不能从新 provider 取得，则停止该切片，修订资源/生产接口；不得把历史 TP4 输出归给新路径。

独立核验限制：以上为固定 fork/本地快照的逐行源码证据，非运行时调用追踪；当前服务器 overlay、CUDA driver 与真实 native 回滚行为未核查。对“代表 rank 的 peer 可轻量参与”和“新生产器能替代旧归档”的替代解释仍需独立 Reviewer 与模型实验证实。资源清理：未启动进程或预约。

## S1 C：整组 CPU 门禁实现与复评

- 状态：**CPU 已实现并验证，真实跨进程/native/CUDA 未验证**。新增 `ember/group_registration.py`：`RankRegistration` 携带当前四 rank scope、recipes、`ResourceCatalog`、`CommunicatorResources` 和 provider 对新表为空的显式证明；`GroupRegistration.preflight` 逐 rank 验证 group/generation/compatibility、唯一 rank、live catalog/owner、固定 TP4 push/pull ABI、全部 recipe 顺序/行/大小、当前 view 地址/别名、table capacity/registered_rows，并比较跨 rank 完整通信序列。`begin_native` 二次预检并仅在全组通过后给出当前地址的 pending 列表。`record_native` 消费每 rank 显式 `RegistrationReceipt`，核对完整、可见、四 peer 行与本地当前指针；`commit_ready` 需四 rank 全回执，`require_ready` 重检 live 状态；任何失败 abort、不可重试。
- **调用时序/所有权**：这个类绝不调用 `_register_graph_inputs`、IPC/VMM、旧 `CollectiveBinding`、rollback 或 unregister；外部协调器负责跨进程 preflight vote/rendezvous、在 capture 退出后让所有 rank 调用原生注册、从实际 device 表产生可见性回执并全组决定 Ready。`close` 在 native 已进入后要求调用方显式确认 GPU drain、graph destroy、communicator close；布尔确认不是实际清理或同步。失败必须整组丢弃并用新 generation 重建。
- **可证实与无法证实**：CPU `table_empty=True` 是 provider 当前初始化/读表后的证明声明，配合 `comm.registered_rows==0`；本模块无法读取 GPU 表确认零值，不能以地址相同证明生命周期，也不能独自保证进程间 barrier、collective 不挂起或 native 部分注册撤销。真实 adapter 必须把这些变成可核查的回执，未提供时阻止 Ready。`RegistrationReceipt` 只验证声明的 peer 区域与 local pointer；peer 映射是否真实由 native 后端负责。
- 验证：`python -m unittest tests.test_group_registration tests.test_collective_binding` **21 项通过**（本切片 10 项，旧通信契约 11 项）；`python -m compileall -q ember/group_registration.py tests/test_group_registration.py` 通过。本机无需 pytest，未安装依赖。失败注入覆盖缺资源、乱序/错行、size/compatibility 失配、旧代次、closed owner、非空表证明、preflight 后资源失效、部分/不可见/错指针回执、错误关闭和 Ready 后 owner 失效。没有 GPU/SSH/模型运行。
- 计划复评：现有对象足以做 CPU all-or-nothing 预检，原生事务撤销仍不成立；建议继续实现固定 fork 后端的组级 rendezvous、表清零/可见性读回与 abort 清理，然后受控 GPU 单图正确性验收。`CollectiveBinding` 原事务语义保持原样。需主 Agent 将新入口边界更新至 canonical interfaces 并安排 Reviewer 独立审查。资源清理：未创建进程、GPU 预约或临时外部产物。
