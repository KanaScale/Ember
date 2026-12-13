# 全模型共享模板 / Foundry Integration 审计

- 状态：完成本地源码审计；设计建议未实现，未运行 CPU 单测或 GPU。
- 结论：现有 LOAD 已能重建六类调用参数，但生产链仍读取四 rank 完整 capture，再复制其辅助状态。全模型闭环必须同时更换模板生产、资源物化、通信注册和验收观测；仅补齐 kernel 参数不够。
- 工作版本：`D:\Ember`，`feature/cross-rank-graph-template`，HEAD `7d20f76` 加现有 dirty/未跟踪源码；本报告依据工作文件而非 HEAD。
- 授权边界：只读本地源码/既有证据，只写本报告；无 SSH、GPU、提交、生产代码改动或继续委派。

## 1. 集成身份与可复用证据

| 组件 | 已知身份 / 证据 | 本轮边界 |
| --- | --- | --- |
| SGLang | 历史固定 fork `b8eab207d843333be3a5a6739678dd59fe47e89a`，包 `0.0.0.dev0` | 当前 runner 仍硬编码该 commit；未重新核对服务器 dirty |
| Foundry | 历史 `0.1.0rc5`；直接模板 overlay 与 operator overlay 为实验集成 | 包版本不能替代文件/二进制身份；当前服务器状态未知 |
| PyTorch / attention | 11 月 29 日 direct preflight：`torch 2.14.1+cu130`、`flashinfer-python 0.7.4` | 11 月 30 日 operator 精确依赖未本地补证；CUDA toolkit/driver、NCCL、sgl-kernel 版本未在所读证据中确认 |
| 通信实现 | `custom_all_reduce_v2.py` 历史 SHA256 `0411af65b3978402d2df48c3c53abbe7e85479b3a797bb9f51bb72a9110adff6` | 固定 TP4/SM90/BF16 push/pull，不能扩成任意 communicator |
| operator Runtime | checkpoint：`foundry-operator-runtime-20261130b`，ops SHA256 `49df293aad18ba68e16fc9094babf0e8b221e8e38b76f43d8d335cdda0443310` | 历史记录；原始 operator provenance 尚待取回 |
| 归档 / adapter | 已验收 `tp4-operator-binding-2026-11-30c` + `gemm-resource-view-20261130-copy`；待验收候选 `...30d` + `...30-linear` | 严禁混用旧正确性与新 adapter 计时；本轮未重新验收 |

历史包和所选文件证据：[direct-preflight.json](../../../../experiments/results/h20-2026-11-29-direct-template/direct-preflight.json)。完整六类结果仍依 [checkpoint](../../../experiments/2026-11-30-operator-binding-checkpoint.md)，不声称本地已保存原始 summary。上游是否已过时本轮未联网核实；现有固定基线仍是可复用验收起点，不因“最新”而升级。

## 2. SAVE → 候选 → LOAD 的实际依赖

| 环节 | 源码事实与定位 | 对闭环的影响 |
| --- | --- | --- |
| 调用导出 | `run_gemm_call_export.py:23,35–40,50–52` 使用四 rank SAVE，64 形状要求 256 份 trace；`trace_model_gemm_calls.py:123–147` 在完整 forward capture 中记录调用节点 | 导出入口本身尚非“代表 rank 单份模板生成” |
| 共享容器生成 | `direct_template.create:152–177` 要求四 rank、读取每 rank `.cugraph`、比较公共段；`:164–168` 原样复制所有非 graph 文件 | LOAD 不读完整 `.cugraph` 不等于产物不依赖它；必须换生产器并审计辅助文件来源 |
| 部分参数擦除 | `prepare_gemm_binding_model.py:30–39,59–70` 先调用上述 create，再校对四 rank trace，仅擦除配方覆盖节点的参数 | 其他节点参数、binary identity 和辅助元数据仍是 capture-backed |
| 当前资源取得 | `bind_model_gemm_calls.py:29–36,49–54` 从 `region_layout.json`、固定 arena、当前模型权重生成 tensor view | 已有映射范围校验，但未覆盖 attention/通信资源内容初始化与生命周期；旧 layout 的产生方式仍需闭环 |
| 局部 lowering | `bind_model_gemm_calls.py:64–90` 新建局部 CUDA Graph，调用库、提取参数；`:91–106` 更新既有 `.erb/.ert` 并用 `_owners` 保活 | 这是算子局部 capture，尚未证明可覆盖 attention/通信；最终需记录此成本与保活内存，不能称为完全零 capture |
| 安装顺序 | `prepare_gemm_binding_model.operator_hooks:15–23` 禁用早期 exec prewarm，在 `_preallocate_once()` 后绑定，再启动 decode restore | 可复用“先绑定后构图”；attention wrapper/plan 需要逐形状物化，须核对这一绑定点是否已具备全部资源 |
| 通信 LOAD | `foundry_tp4_pull_probe.py:140–159` 读本 rank observation、审计 archive、要求旧/新 workspace 地址一致，补回 saved input list | 当前是恢复 capture 的副作用；还不是公共通信配方直接生成当前 rank 注册状态 |
| 当前正确性 gate | `run_gemm_binding_model.py:47–58` 比对完整输出/实际形状与配方节点数 | 有价值，但不能证明旧归档不可见；`bind_model_gemm_calls.py:112` 的 capture 计数是字面常量，不是全进程观测 |

上述文件均位于 [experiments](../../../../experiments/) 或 [ember/direct_template.py](../../../../ember/research/direct_template.py)。行号基于本轮工作区。模板是固定模型、TP、dtype、shape 的共享结构/配方；现实现有 64 个 shape descriptor，“一个模板”不能误读为单个 CUDA Graph 无条件覆盖所有形状。

## 3. 具体缺口与建议契约（均待实现）

1. **代表配方生产与产物来源**：构建入口只消费代表 rank 图结构/语义、显式兼容配置和当前 rank 资源声明；不要求非代表 trace 或完整图。为每个产物声明来源（公共结构、当前资源、当前编译结果），禁止把旧 rank `.erb`、参数、layout 或 observation 政名后算成新绑定。离线旧归档可作审计参考，不能留在候选依赖链。
2. **Framework 资源物化**：将权重、KV、临时张量、attention wrapper/workspace、输出 Tensor、allocator events、warmup/tactic、图 shape 集合分成静态配方与当前进程状态。每项明确 owner、generation、尺寸/别名/stride、初始化完成条件、销毁顺序。固定 VMM 地址可以保留，但来源必须是声明式布局/当前分配，而非必须先 capture 本 rank 才得到的 layout。
3. **Attention / merge**：由当前 wrapper/plan provider 提供运行参数与 workspace，而非复制旧 plan info。已有 `semantic_decode_preparation.py:39–73,109–151` 可复用资源检查与“请求计划先于 replay”边界；它目前仅 LOAD 初始化优化、要求每 rank reference（`:103–123`），不提供 attention kernel 全绑定。需要单独解决绑定阶段参数模板与请求阶段动态 plan/元数据更新，核对首次请求及 shape 切换后有效性。
4. **通信直接绑定**：公共配方表示 collective 顺序、算法、输入输出资源、长度和 table row；当前 communicator provider 提供 push slots/epoch/stride 或 pull table/semaphore/buffer。TP4 pull 注册清单从解析后的资源生成，继续调用原生 IPC/VMM 注册；旧进程句柄不得进入配方。push 与 pull 走不同需求，不能给所有 collective 强加同一 sidecar。
5. **编译函数资源**：embedding/all-gather 的 rank 专属二进制事实目前来自 checkpoint；需让当前进程编译/加载函数输出稳定 variant identity、ABI 与当前函数句柄，Runtime 关联公共节点；不能把 rank 0 hash 复制到其他 rank。当前 `.erb` 中 rank binary ID 是旧 capture 的结果，只替换参数未解决此项。
6. **事件及非 kernel 状态**：盘点 memcpy/memset、CUDA event record/wait、allocator events、输出 Tensor metadata、graph partition/shape mapping、warmup/tactics 和 module 注册。`direct_template.create` 的全量辅助文件复制是必须拆除的边界；某类在目标模型不存在时，应输出盘点结果而不是默认完成。缓存 `experiments/runs/direct-template-source/graph_ops.py:352,896–970` 显示 decode/output-spec/allocator 恢复责任，但该快照不是当前远端身份保证。
7. **恢复状态机与失败处理**：建议顺序为兼容检查 → 本地资源物化/函数注册 → 解析全部配方 → 生成通信清单并跨 rank 注册 → 参数/事件完整绑定 → Graph instantiate → 全 rank ready → 请求 plan/replay。Graph build 与注册能否重叠须由契约明确，不能提前 replay。部分 rank 失败须让其他 rank 有界退出并撤销本轮注册；`_owners` 全局列表现只保活，不能充当完整 teardown 契约。

“各 rank 独立绑定”指不依赖其他 rank 的完整 capture 产物；通信 peer 交换与 ready 协调仍是必需的。代表 rank capture 本身可能需要其他 rank 同步执行 collective，应为代表模板生产设计协作执行模式，不能简单只启动 rank 0。

## 4. 建议分阶段验收

| 阶段 | 交付与前置依赖 | CPU 可验收 | 未来 GPU 门槛 |
| --- | --- | --- | --- |
| A：证据与依赖冻结 | 版本清单、全部输入文件白名单、每节点/辅助产物来源矩阵、代表模板形状集合；主 Agent/Integration | 验证缺项明确拒绝；区分旧 raw 证据与可部署产物；准备 capture/read 观测点 | 无需 GPU；本轮未下载远端证据 |
| B：统一资源契约与基础绑定 | Framework/Runtime 先定 provider、生命周期、失败协议；补 RMSNorm/fused-add/softcap 等无跨 rank 依赖项 | schema/owner/generation/别名/范围、算子覆盖和缺失拒绝；不得以现有参数继续兜底 | 恢复授权后先验证 linear adapter，新增算子最小正确性后全形状 |
| C：高风险资源闭环 | attention/merge 与 communicator/编译函数可分任务，但共享接口先定；补元数据构建 | mock provider 验证注册顺序、行覆盖、错误 epoch/ABI、过早 ready、失败清理 | 当前资源重建、首次 plan、push/pull 边界、shape 切换、rank 函数变体正确；禁止先跑吞吐 |
| D：最小全模型闭环 | 新生产器不读取一个选定非代表 rank 的任何完整 capture 产物；候选按来源白名单构建 | 文件白名单/产物 provenance、所有字段绑定覆盖；禁止 fallback 路径 | 至少一个非代表 rank 完整 capture=0 且旧图/旧派生绑定访问=0，完成全模型受控输出；其他 rank 可以作过渡参考，但不可宣称所有 rank 完成 |
| E：全部目标 rank | 移除所有非代表 rank capture 依赖，独立 LOAD 重启，保留跨 rank 通信 | 一致性/负例与审计汇总覆盖 rank×shape | TP4 全部目标 rank、全部目标形状受控输出和真实调度切换；这是用户“各 rank”目标 |
| F：净收益 | 固定正确版本，与同配置合格 direct LOAD/原生基线分别比较 | 预先固定计时范围、样本与门槛；核对无诊断性能路径 | 服务器并行墙钟启动、首请求、稳态 TTFT/TPOT/吞吐及内存；绑定/注册/编译成本全计入，不把四 rank 时间相加 |

建议先完成 A/B 契约，同时小范围核查 C 的资源提供可行性，避免先扩完所有简单算子后才发现关键资源无法恢复。GPU 暂停期间最多完成静态实现/CPU 证据，不升级为“全模型验证通过”。

## 5. 可观察证明、停止条件与限制

- 在新的隔离候选目录以明确允许文件构建；不删除原合格归档。观测覆盖候选生成、资源准备、LOAD 全过程，记录实际打开/映射的文件、来源哈希、完整模型 forward/capture、局部 lowering capture 次数及耗时。单看目录没有 `.cugraph` 或绑定器写出的零计数不足。
- 对禁止读取的 rank 图/旧派生绑定设置测试入口拒绝；任何 fallback 或未知节点/字段导致失败。分清允许的公共结构/当前生成 rank 参数与禁止的旧 rank 完整 capture 参数。
- 正确性沿用合格 Qwen3-32B BF16 TP4 的完整 token/EOS、实际 shape 和边界矩阵；64 shape 构建覆盖与 serving 真实使用覆盖分别报告，不能用总请求数替代全形状执行证据。先用一次最小 case 定位，再扩展矩阵。
- CPU mock 不证明 IPC、GPU event 或 attention 正确；独立 Reviewer 应审查访问证据与替代解释。新原始数据缺失时保留未知，不继承旧版本结果。
- 若资源必须依赖本 rank 完整模型 forward/capture 才能生成，或无法表达当前函数/plan 语义，停止扩展当前方案，先调整资源接口；同假设两次无新信息失败即停。没有净收益时记录负结果，不能以压缩率、节点数或局部耗时宣布完成。
- 资源清理：本轮无进程、GPU 预约或临时实验资源；未改用户已有文件。下一步由主 Agent 整合上述阶段与 Runtime 审计，并安排独立审查。
