# S0/S1 CPU 契约 / 独立审查

- 状态：完成；建议接受本轮 S0 取证工具与 S1 三契约/CPU 集成机制。发现的五项 P2 均由实现者修复并通过复核，无剩余阻断本轮 CPU 交付的发现。
- 结论：当前模块提供 CPU 合约、字段解析和事务边界，集成后能构造四 rank 的 CPU 模拟执行计划；真实 allocator、CUDA module loader、IPC registrar 仍由 provider 注入。此结果不构成整模型 S1 出口或任何 GPU 正确性证明；尤其没有可供当前 Foundry C++ Runtime 使用的新全模型归档生产器。
- 工作身份：`D:\Ember` / `feature/cross-rank-graph-template` / HEAD `7d20f76` 加既有 dirty 和未跟踪实现；本轮无生产代码修改。
- 可写范围：仅本报告。无 SSH、GPU、提交、发布、继续委派或测试文件改动。
- 验证：独立阅读实际代码和固定 fork 的通信 C++ ABI；运行 `python -m unittest tests.test_binding_pipeline tests.test_kernel_registry tests.test_collective_binding tests.test_resource_manifest tests.test_operator_capture_dependencies -v`，55 项全部通过。最后新增公共配方序列化后，再独立运行 11 项 `tests.test_binding_pipeline` 全过；额外验证错误版本、未知节点、未知字段明确拒绝，往返 identity 一致。另做针对失败清理、跨 rank 配方差异和同 scope 不同资源的 CPU 复现；未运行新模型。
- 资源清理：本审查只有短 CPU 命令，无预约、后台作业或新临时文件。

## 已复现的问题与修复状态

### P2：失败的函数 lease 清理丢失所有权（已修复）

- 位置：`ember/kernel_registry.py`，`KernelRegistry.close()` 与 `load()` 的 rollback 分支。
- 触发：provider.release 暂时失败。初版 close 先清空 `_leases` 并置 `_closed=True`；再次 close 直接返回。load 验证失败且 rollback release 失败时也没有保存待清理 lease。
- 影响：外部 provider 的部分 module/resource 可能仍存活，但目录失去可重试清理记录；与失败清理要求不符。
- 独立复现：release 首次抛错、后续可成功，调用 close 两次后 release 计数仍为 1。
- 建议：立即拒绝后续解析，但保留失败 lease 的强引用及释放回调；后续 close 只重试失败项，不重复释放成功项；rollback cleanup 失败同样保存 ownership。
- 复核：普通异常与 BaseException 取消路径均按建议修复，transient release/weakref/混合释放/rollback 后 close/取消回归通过。失败的释放保留 ownership；重复 close 只重试失败项。

### P2：通信部分注册的 rollback 失败后被错误关闭（已修复）

- 位置：`ember/collective_binding.py`，`CollectiveBinding.prepare()` / `close()`。
- 触发：register 部分执行后抛错，rollback 再抛错；初版 receipt 为 None，close 跳过清理并标 closed。
- 影响：可能留下当前任务的部分 IPC/表注册；调用方无法用 close 重试。
- 独立复现：已有 CPU Registrar 的 fail_register/fail_rollback 同时置 True；首次 prepare 失败后允许 rollback，close 仍仅记录一次 rollback。
- 修复：`_rollback_pending` 在 register 前设置；失败时保留，close 成功重试后才清除。另补取消异常 `BaseException` 分支，避免 KeyboardInterrupt 跳过回滚。
- 复核：相关回归覆盖双失败重试、register 中断、失败后 pack/prepare 拒绝；当前 11 项通信测试通过。

### P2：全组 Ready 未比较完整 collective 配方（已修复）

- 位置：`ember/binding_pipeline.py`，`BoundProgram` / `require_group_ready()`。
- 触发：四 rank 使用相同公共 ProgramTemplate 与 call ID，但某 rank 的 collective nbytes/input view 不同；初版只比较模板 identity，未比较实际通信配方。
- 独立复现：rank 1 将 reduce 从 32 字节改为 16 字节，其他 rank 保持 32 字节，初版仍返回全组 Ready。
- 影响：后续真实 collective 可用不一致消息大小/输入，导致错误输出或等待问题。
- 修复及复核：BoundProgram 固定 `collective_identity`，使用前检查没有改变；Ready 比较所有 rank 的完整配方 identity；专门负例通过。

### P2：相同 scope 的不同资源目录被错误视为同一模型资源（已修复）

- 位置：`ember/binding_pipeline.py`，`bind_program()`。
- 触发：计算使用 catalog A，通信使用 catalog B；两者 scope 相同且有同名 y，但实际地址不同。
- 独立复现：计算 y 为 `0x40010000`，通信 y 为 `0xc0010000`，初版 bind 成功。
- 影响：通信不会读取该计算产生的输出，scope 一致本身不能证明 storage 身份一致。
- 修复及复核：要求 `collective.catalog is catalog`，并在 live 检查中继续确认；同 scope 不同 catalog 负例通过。此为当前严格接口边界，不声称所有不同 catalog 都不能表达等价资源。

### P2：后端物化 rollback 失败丢失待清理状态，destroy 失败后仍可 Ready（已修复）

- 位置：`ember/binding_pipeline.py`，`LocalMaterialization.materialize()` / `close()`。
- 触发：后端部分创建后抛错，rollback 再抛错；或已 ready 对象的 destroy 失败。初版前者 close 直接 closed，后者未先取消 ready 状态。
- 修复及复核：保留 `_rollback_pending`；close 重试 rollback/destroy，销毁前先进入 closing。失败对象不能通过 Ready；两项独立回归通过。

## 初查证据与边界

| 范围 | 独立核验 | 尚不能证明 |
| --- | --- | --- |
| 资源物化 | StorageSpec/alias DAG、scope、dtype/extent、重叠写视图、初始化后原子发布、逆序回滚和失败 release 重试 | 当前 CUDA 地址确实属于该 context、初始化 GPU 操作完成；这是 provider 的责任 |
| 函数资源 | rank 专属 variant、ABI、compiler key、属性白名单、当前 scope、owner 强引用及现有 KernelSpec 桥接 | 本地函数已实际加载、native handle 对应二进制、所有 launch geometry 合法；仍需 CUDA loader/后端 |
| 通信 | 已对照固定 fork `AllReducePushParams` / `AllReducePullParams`、PushWorkSpace/PullWorkSpace；fixture 80/104 字节逐字一致，输入地址变化产生不同参数 | fake receipt 的 visible/completed 不是 IPC 和 GPU 表实际可见性证明 |
| 来源审计 | `audit_operator_capture_dependencies.py` 只读旧归档并报告调用覆盖及未知节点，不将 coverage 宣称 independent binding | 运行时访问隔离、所有子进程 CUDA capture 观测、SGLang 资源提供完整性 |

当前 graph-table pull 使用注册 peer 输入而非 pull workspace 承载计算数据；因此其 pull_buffers 没有按完整输入大小校验与固定 C++ 路径一致，不能误判为 eager pull 的容量缺陷。

本轮还独立读取主 Agent 取回的 S0 文件：operator-summary 的 `all_passed=True` 与 `non_gemm_capture_backed=True` 同时存在；server-identity 中 ops 文件 SHA256 与 operator-provenance 一致。capture inventory 的四个 rank 均为 64 图、72,131 总节点、47,168 调用覆盖节点、24,963 未覆盖节点。summary.correctness 是计数/形状汇总，不包含完整逐请求 token 原始序列；本审查没有重新进行全部 token 对比，保持其历史验证身份。

最终补充复核 `audit_operator_capture_dependencies.py` v2 和 `capture-inventory-v2.json`：四 rank × 64 图的 graph/trace SHA256 与保留的 v1 逐项相同；各 rank 的 `missing_kernel_binary_identity` 合计均为 0。Reviewer 独立从每图条目重新聚合集合：`_vocab_parallel_embedding_kernel` 每 rank 一种，共四种且跨 rank 不重叠；`_all_gather_kernel_inner` 每 rank 两种，共八种且跨 rank 不重叠。聚合结果与 v2 的差异表一致；针对缺失、bool、负数、超过 uint64、字符串身份的额外 CPU 检查均被计为缺失，相关单测通过。

上述 binary identity 是同份历史归档中的 `kernel_source_binary_hash`，不是本轮当前函数已编译、已加载或已完成 variant/ABI 验证的证据；也不是实际 binary 文件内容的 SHA256 核验。v2 保持 `independent_binding_proven=False`。因此该补充加强 W4 的需求证据，不扩大本轮 CPU/GPU 完成声明。

集成仍需将最终 collective kernel grid 与 `CommunicatorResources.pull_blocks` 联系起来，避免按一 block 验证 semaphore 容量却用多 block 模板执行；单个 pack 函数无法独立核实最终 launch。

该跨接口要求已在本轮 `bind_program()` 实现：pull grid 的 y/z 必须为 1，x 不超过声明的 pull_blocks；相应 64-block/1-block 容量负例通过。真实 semaphore 几何和设备容量仍须后端核验。

## 接受范围、剩余验证空白与计划复评

- 本轮可接受：三个明确资源协议、基于当前资源的 push/pull ABI 打包、CPU 内核/内存/事件/输出计划、来源声明拒绝规则、事务清理及全组一致性数据 gate。
- `SourceRecord` / `validate_sources` 只检验声明的 lineage 完整性和已标识旧来源，不认证 provider 的实际输入；没有外部文件访问/CUDA capture 观测，就不能据此宣称免 capture 已证明。
- `ProgramTemplate` 为后端中立 CPU 计划；当前未实现 SGLang 全模型资源声明、attention/其他剩余算子 provider、真实函数加载与 IPC 接入、完整 Foundry `.ets/.erb/.ert` 新生产器或 C++ 格式联调。因此原方案 S1 的全量出口仍未完成，不能因 55 项测试通过改写这一事实。
- 最后新增的 `ProgramTemplate.document/from_document` 与 `write_shared_program/read_shared_program` 只序列化一份 CPU 配方，保留完整 identity/格式版本，并拒绝未知节点与字段；已核查不会读取 rank 目录或复制 sidecar。它仍不是 Foundry `.ert`，此新增不改变上一项 S1 全量出口边界。
- `LocalMaterialization` 的 backend.mode 和完成回执是 provider 契约；fake 后端只标 `cpu-test`。全组 gate 不是网络 barrier/timeout/故障传播机制，真实跨 rank transport 仍需实现与验收。
- CPU 测试可以证明 malformed/stale/inconsistent 声明被拒绝，不能证明显存实际归属、stream 同步、IPC 可见性、CUDA event、完整 token 正确性或性能。
- 继续方向合理：上述机制直接针对原 capture 依赖的资源来源和初始化顺序，不是绑定器局部计时微调。下一步应把真实 provider 与新生产器逐一接入，而不是把测试数量或节点覆盖率当作全模型里程碑。
- 本轮无 GPU 授权或操作；保持暂停。最终验收由主 Agent 决定。
