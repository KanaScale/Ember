# 模块契约与资源责任

这是当前原生分布式接口导航，不是稳定 SDK。符号以源码为准；更改格式/布局必须同步调用方、测试和归档身份。已暂停的跨 rank 研究接口单独保留在[历史绑定契约](legacy-binding-contracts.md)，退役恢复开关见[阶段归档](../experiments/native-engine-history.md)。

## 分布式执行入口

[执行资源绑定](../experiments/2026-12-14-resource-bind.md)。SAVE 沿用 rank 归档 v2 的 `execution_resources.plan`。LOAD 默认消费 dedicated 根槽和直接别名绑定表，按当前张量与句柄核对偏移、地址、资源摘要和生命周期。每个 worker 只在一次 LOAD 内传递已校验快照。设 `EMBER_LOAD_BINDINGS=0` 对照在线编译，查看 `rank_startup[].graph_materialize.execution_binding_source` 的 `archive` / `compiled`。首次 Runtime 校验见 `stages.runtime.archive_runtime_check`。

| 原入口 | 当前入口 |
| --- | --- |
| `ember.tp_engine.TensorParallelEngine` | `ember.distributed.engine.DistributedEngine` |
| `ember.tp_contract.TPConfig` | `ember.distributed.config.ParallelConfig` |
| `ember.tp_collective.TPCollective` | `ember.distributed.collective.Collective` |
| `python -m ember.tp_worker` | `python -m ember.distributed.worker` |
| `ember.dp_engine.DataParallelEngine` | `ember.distributed.dp_engine.DataParallelEngine` |

表中旧入口保留为兼容转发。其他内部模块按[源码导航](project.md#源码导航)导入。工作组仍使用 `EMBER_TP_PARENT` 监督父进程，归档仍使用 `ember-tp-v2`。CLI 参数、配置字段及 TP 专属模型符号保持原名。

## Decode 图桶

[生命周期与执行成本](../experiments/2026-12-14-lifetime-service.md)使用 `--lifetime-admission`，或在 LOAD 使用隐含前者的 `--guard-decode-cost`。直接构造 ParallelConfig 时，后者需要同时启用 `lifetime_admission=True`、`guard_decode_cost=True`。两者均从归档身份排除。要求有物理预算、pack 调度、全 Decode 预算、混合前向与单轮 token 回传，不支持 owner relay。保护模式按实际归档查表，开启 `EMBER_DECODE_LIVE_KV=1` 且绑定 FA2 计划时还检查各 rank 分段槽位，否则仅检查换图。查看 `lifetime_admissions`、`decode_cost_boundaries`、`decode_cost_deferrals`。最后一项是因成本边界推迟的判断次数，可能重复同一请求。

[平均 TTFT 约束](../experiments/2026-12-14-ttft-drain.md)在 `experiments.decode_bucket_density` 的 save 阶段加 `--joint --mean-ttft-ms auto` 或指定正数毫秒。auto 取初选图桶配合自动 KV 容量的预测平均值。候选按含排空的整批吞吐排名，超限方案不可选，无可行解时报错。`joint.json` 保存上限、可行数量、各候选的 `mean_ttft_ms` 和 `drain_ms`。LOAD 仅传 `--joint`。

[容量与图桶联合规划](../experiments/2026-12-14-joint-decode.md)使用 `experiments.decode_bucket_density --joint`。save 读取单一请求形状，写 `save/timing.json`、`memory-plan.json`、`joint.json`。布局改变时再生成 `archive-joint` 并复核物理容量。baseline 按初选归档自动绑定，candidate 使用 `winner.kv_groups` 与对应归档。LOAD 沿用实测容量校验，服务不运行搜索。

[SAVE 后复算](../experiments/2026-12-14-non-kv-prediction.md)使用实验驱动 `--schema`。在首次 LOAD 前写 `memory-plan.json`，记录逐卡非 KV、组数、复算分布和 `layout_matches`。两组共用原 SAVE 归档，baseline 固定初选组数，candidate 由 LOAD 实测绑定。复算结果用于校验，不覆盖归档。

[首次部署预测](../experiments/2026-12-14-decode-forecast.md)使用实验驱动 `--forecast`。独立探测配置提供每卡内部 `budget_mib` 及 `workload`，包含请求数、并发、循环输入输出长度对与运行时预留。选桶结果的 `decode_buckets` 用于 SAVE 和 LOAD，`profile.kv_groups` 仅在 LOAD 通过 `load_kv_groups` 绑定。服务不运行模拟器。

[直接探测](../experiments/2026-12-14-gemm-probe.md)使用 `experiments.decode_bucket_density --direct`。实验驱动在 `save` 内先运行独立 GPU 子进程，读取七桶历史负载和模型配置，写 `probe/samples.json`、`probe/selection.json`。最终 SAVE 使用选定的 `decode_buckets`。服务沿用现有归档及 `EMBER_DECODE_LIVE_KV=1`，无需再次探测。仅实验入口启用。

[按 GEMM 选桶](../experiments/2026-12-14-decode-gemm.md)由实验入口 `experiments.decode_bucket_density --gemm` 在最终 SAVE 前离线执行。先用同配置历史 LOAD 和稠密归档生成 `probes.json`，用有效行 KV 规划校准，按 `selection.json` 的 `decode_buckets` 生成新归档。LOAD 复用原布局入口且开启 `EMBER_DECODE_LIVE_KV=1`。边界与计时只用于离线决策。

LOAD 设置 `EMBER_DECODE_LIVE_KV=1` 启用[有效行分段](../../ember/execution/live_kv.py)，默认关闭。同一布局兼容既有归档。依据各 rank 已验收的 FA2 Tensor Core 配置、每行一个 query tile、固定容量和 merge 布局绑定。仅纯 Decode 末尾补齐时，按本地任务前缀的实际页数更新计划，填充行零分段。满桶、SIMT、无 split 工作区及混合前向沿用原路径。EP 显式占位任务仍属于任务表，DP 副本独立选择。每 rank 的 `stages.live_kv_buckets` 和 `rank_final.live_kv_plans` 记录可用桶与实际命中次数。[TP4 配对验收](../experiments/2026-12-14-decode-live-kv.md)覆盖 B40 服务，其他配置待验证。

[离线选桶实验](../experiments/2026-12-13-decode-auto.md)可从历史 LOAD 统计、目标预算和单张图成本估计生成 `decode_buckets`，复用原 SAVE/LOAD 合同。服务进程无需读取历史轨迹。

worker 引擎用 [DecodeBuckets](../../ember/execution/decode_buckets.py) 统一规划每个 rank 的行数。配置 `ParallelConfig.decode_buckets` 或 `--decode-buckets 1 2 4 8 16 32 36 64` 可增加中间图。列表严格递增，须包含原有全部二次幂并以原最大桶结束，保留混合采样使用的候选归约形状。EP 本地 KV 按各 rank 最大占用槽位选取相同的局部桶。DP 各副本独立选图。准备与执行查同一张表，prefill 图编号从实际 decode 图数量开始。各 rank 的 `stages.decode_buckets` 记录已准备形状，`graph_replay_buckets` 记录重放次数。

设置 `--decode-buckets step4` 或 `ParallelConfig(decode_buckets="step4", ...)` 可按局部容量生成 1、2、4 及后续每四行一档的图，保留原最大桶。局部上限 64 时共 18 张，实际批量最多填充 3 行。归档记录展开后的列表，等价的显式列表和预设可互相加载。

每个 rank 的局部行数上限为 64 时，新建执行计划和 SAVE 默认使用[十桶](../experiments/2026-12-14-default-buckets.md) `1 2 4 8 16 24 32 40 48 64`。其他上限默认仍按二次幂向上取整。离线选桶从必需的二次幂布局开始搜索。

局部上限 64 时，LOAD 省略图桶参数会读取归档布局。旧归档缺少 `decode_buckets` 字段表示七桶，新十桶归档显式记录完整列表。显式参数仍须与归档一致。旧模型要使用新布局，需重新 SAVE 到新归档路径。显式指定 `--decode-buckets 1 2 4 8 16 32 64` 可继续生成七桶归档。

## 并行执行计划

- [ParallelTopology](../../ember/distributed/topology.py) 以副本为单位划分 GPU 和 CPU。显式 EP 与 TP 共用同一组 rank，TP 宽度只能为 1 或与 EP 相同。总卡数为副本数乘工作组宽度。MoE 未指定 EP 时沿用工作组宽度。DP 统计分别报告 `dp_size`、`group_size`、`tp_size`、`ep_size` 和 `attention_dp_size`。磁盘 `ember-dp-v1.tp_size` 沿用旧语义，表示工作组宽度。
- [GroupLayout 和 RequestSlots](../../ember/distributed/layout.py) 规定注意力和 FFN 分片、KV 可见范围、decode 行数。每个副本独立维护请求归属、空行与 relay 槽位。已有本地 KV 的请求不能换 rank，普通混合前向只读共享前缀。
- [GroupPlan](../../ember/execution/planning.py) 在 SAVE 解析通信方式、容量和 EP 图内开关。每组 `complete.json` 的 `execution_plan` 保存版本 3 的载荷和绑定归档身份的 SHA-256。各 rank 的 [AttentionPolicy](../../ember/resources/workspace_plan.py) 必须一致。LOAD 校验身份、版本、摘要及当前后端资格后绑定。无计划且无 rank profile 的历史归档从原配置解析。新归档遗漏计划、显式开关冲突或后端不匹配时报错。
- 新归档可在 LOAD 省略 `EMBER_EP_VOCAB_SHARD`、`EMBER_EP_EXECUTION_FUSION`、`EMBER_EP_SMALL_EXPERTS`、`EMBER_EP_INPUT_STAGING`。旧归档仍需配套启动环境。`EMBER_EP_PLAN_REUSE`、接纳窗口和预算等运行期设置不随这四项恢复。
- [SchedulePlan](../../ember/execution/policy.py) 在配置构造时计算，协调器和 worker 按同一规则解析。新增调度能力在 `SCHEDULING_FEATURES` 登记适用条件，自动选择与显式请求分别处理。统计中 `plan_source` 区分 `resolved`、`archive` 和 `legacy`，`scheduling_policy` 显示当前策略。

### 跨配置能力与审计

- [ExecutionCapabilities](../../ember/execution/capabilities.py) 在配置构造时解析。派生能力和调度规则不进入归档身份。Attention 按每卡 Q/KV 头数、页和 chunk、桶、数据类型、硬件及后端决定 Tensor Core、串行共享和紧凑工作区。归档仍以完整拓扑和捕获配置区分。共享 BLAS 必须通过串行单槽的实际资源检查。
- 固定 KV 和按预算分配 KV 的稠密组在具备提前准备、正数批次预算且不使用专用混合骨干时都可启用请求更替。仅预算路径选物理 KV 回收候选。独立准备的 prefill 图可用 `--coalesce-requests 1` 保存一块加 decode 行。EP 本地 KV 仍走所属 rank 的约束。
- `ParallelConfig.streaming_prefill_tokens`（CLI `--streaming-prefill-tokens`）和 `streaming_ttft_ms`（CLI `--streaming-ttft-ms`）均省略时，准备重叠和混合前向都开启、未配置专用混合主干、未启用 EP 注意力 DP 且整批预算超过 512 行时，默认启用动态限额。按每个副本的执行能力选择。先保护 decode，仅在已有 decode 和 prefill、至少四分之一槽位空闲且无待接纳请求时将本轮 prefill 限为 512 行。其余情况保留原预算。见 [动态 prefill 默认启用](../experiments/2026-12-13-default-prefill.md)。
- 默认首 token 总预算为 2000 ms。调度器按 FIFO 累加扣除前缀命中的剩余行数，除以限额向上取整估算步数，每步耗时采用 `streaming_step_ms`（CLI `--streaming-step-ms`，默认 100 ms）。若任一未出首 token 的请求预计来不及，当步恢复整批预算，保留 decode 行。
- 显式传入 `streaming_prefill_tokens=0` 关闭限额，单独传入正限额保留原有固定策略。只设置 `streaming_ttft_ms=0` 可固定自动选择的限额。自定义动态策略时传入正限额和正 TTFT 预算。仅运行时生效，复用 SAVE。在 `scheduling_policy` 查看生效值，pack 下 `graph_schedule.streaming_steps` 和 `deadline_steps` 分别记录限额和放宽次数，未触发时字段可缺省。
- `recover_backlog=True`（CLI `--recover-backlog`）为可选的积压恢复策略，默认关闭，要求动态限额与正 TTFT 预算。活跃槽位超过 75% 且新提交请求已耗尽 TTFT 时触发，忙期结束后复位。恢复时利用 FIFO 首 token 余量，在 prefill 后最多穿插 `ceil(streaming_step_ms / 30) − 1` 个纯解码步，按 30 ms TPOT 目标估计。`scheduling_policy.recover_backlog` 和 pack 下的 `graph_schedule.drain_steps` 分别报告开关与穿插次数。复用原归档，见[高负载对照](../experiments/2026-12-13-backlog.md)。
- `submit_many`、`submit_token_ids` 和 `generate_stream` 可传同机 `time.perf_counter_ns()` 时间域的 `arrival_ns`。显式传入时一组输入共用同一个到达时刻。未指定时在推理端记录。P0-3 的本机测试入口通过 `X-Ember-Arrival-Ns` 传入计划到达时刻，包含上游和启动等待。跨主机使用前应把已等待时长换算至本机时钟。见 [动态限额实验](../experiments/2026-12-13-deadline-prefill.md)。
- 现用后端对 1、2、4 个组内 rank 分别选择 local、two_shot、multimem。四卡须在 rendezvous 确认 multicast 地址。小消息按 64 KiB 上限及实际算子选择 one-shot、专家 one-shot 或 push。常规 AllGather 在绑定时检查独立或合并的 gather 缓冲区，通信方案与归档不兼容时拒绝恢复。
- `GET /stats` 的 `rank_startup[].stages.optimizations` 报告 Attention、工作区、准备阶段、权重、通信和调度。DP 查看 `replicas[].rank_startup[].stages.optimizations` 与外层 `weight_gather_reason`。新 SAVE 写入各组 `complete.json` 的 `ranks[].stages.optimizations`。审计记录仅供诊断，执行仍读取原有计划和索引。
- 稠密 FlashInfer AOT 及重叠传输允许提前准备图外算子。已验证有分配余量的局部布局在构图时准备，其他布局等 Foundry 关闭分配区域后再准备。使用串行共享槽时保留 BLAS 前缀。完整本地权重在存储就绪即传输时默认短暂推迟后端导入。`EMBER_TP_EARLY_BACKEND` 控制导入，`EMBER_TP_PRIME=0` 独立关闭预热。见[跨配置验收](../experiments/2026-12-13-parallel-capabilities.md)。

## 启动计划

[StartupArtifacts 和 StartupPlan](../../ember/execution/startup.py) 分开处理归档能力和进程级选项。版本 3 的 `GroupPlan` 保存 prefill 初始化方式、CuTe / FlashInfer 离线对象选择和每个 rank 权重索引的摘要。LOAD 从归档恢复这些选择，再绑定本进程的 CUDA、模型存储和传输库。保留版本 2 及更早无计划归档的原启动流程。

- SAVE 和 LOAD 均保留 `EMBER_NONFUSED_INIT_PLAN=1`、`--overlap-weight-loading` 和原并行配置。新 SAVE 选择 `EMBER_WEIGHT_INDEX=1`，按原 checkpoint 分片生成 [weight-index.json](../../ember/weights/weight_index.py)。LOAD 校验模型参数、源清单、索引摘要和传输范围。各副本按需映射原始权重，共享文件页，各自持有两块固定大小的主机中转缓冲区。
- 索引与紧凑权重布局同时启用时，SAVE 为各 rank 写入 [weight-transfer.bin](../../ember/weights/weight_transfer.py)，组计划的可选 `weight_transfers` 保存摘要。记录相对字节偏移、源步幅、配对、补零与合并拷贝边界。LOAD 先校验摘要、源、视图、槽容量和实际地址，再绑定本进程文件与存储。选中计划后校验失败直接报错。旧归档、旧库、映射读取、DP 条带汇集或 `EMBER_WEIGHT_TRANSFER_PLAN=0` 使用原路径。
- 索引直接读文件且 CUDA 初始化仍在推进时，默认提前做一次全代回收，可用 `EMBER_EARLY_WEIGHT_GC=0` 关闭。实际选择见 `stages.weight_gc` 和 `weight_pipeline.transfer_plan`。绑定时间包含线程启动前的预绑定，`total_seconds` 覆盖整段流水线。[同归档对照](../experiments/2026-12-15-weight-transfer-plan.md)。
- LOAD 使用 `EMBER_EARLY_CUDA_INIT=1`、`EMBER_EARLY_MODEL_META=1`、`EMBER_WEIGHT_TRANSFER_OVERLAP=1`、`EMBER_WEIGHT_ON_STORAGE=1` 和 `EMBER_WEIGHT_TRANSFER_LIBRARY`。模型在 meta 设备构建，最终参数存储就绪时启动传输。工作组完成图交接后等待传输线程和最后一次 DMA，再发布 Ready。
- 稠密模型使用 `EMBER_PREFILL_INIT_PLAN=1`、`EMBER_PREFILL_AOT=1` 和 `EMBER_FLASHINFER_AOT=1`。EP 的图外专家前向使用 `EMBER_MOE_AOT=1`。在 SAVE 的实际预热后导出 [SM90 专家对象](../../ember/execution/moe_aot.py)，LOAD 在原预热边界之前绑定。两条路径均沿用原 decode 图协议。
- `rank_startup[].stages` 的 `startup_plan` 报告选择，`weight_pipeline.indexed` 表示实际走索引传输，`native_descriptors` 记录传输描述符数，`moe_objects` 记录专家对象数。见[验收与构建命令](../experiments/2026-12-13-startup-integration.md)。

当前索引路径验证了 BF16 连续目标、TP 行列切片、词表补齐和 EP 32 行交错。启用索引时关闭 `EMBER_PACKED_WEIGHTS`。新 EP 索引传输需要含 `ember_transfer_pairs` 的库。旧库保留原有稠密接口。原 checkpoint 核对配置摘要、分片名、大小和修改时间，不包含全权重内容哈希。

### LOAD 主机准备与通信初始化

[Native LOAD N0–N3](../experiments/2026-12-15-native-bootstrap.md) 使用同一份固定地址权重执行镜像。LOAD 进程启动前设 `EMBER_NATIVE_LOAD=1` 和 `EMBER_WEIGHT_TRANSFER_LIBRARY`。h20 已验证库位于 `experiments/runs/native-bootstrap-20261215/libember_transfer-v2.so`，在[原构建命令](../experiments/2026-12-13-dp-nvlink.md)上增加 `-pthread -DEMBER_NATIVE_LOAD`。保持 `EMBER_EARLY_CUDA_INIT=1`、`EMBER_EXECUTION_IMAGE=1`、`EMBER_WEIGHT_RESTORE=root`、索引直读、传输重叠与原生计划。SAVE 需有 `EMBER_RESIDENT_WEIGHTS=1` 的 VMM 布局。默认关闭。无合格归档或库时显式开启会报错。

- [Bootstrap](../../ember/distributed/bootstrap.py) 在同一 Worker 内保留主上下文。冷启动在 torch 导入前提交任务，映射随上下文启动，后端导入完成后允许密集读取。常驻首次和重载直接放行。预恢复请求仍不读取权重。新任务使用已校验描述符与每 rank 的 `EMBER_WEIGHT_CPU_THREADS`。原生地址由 WeightVMM 接管，停放只撤销物理映射，退出先等传输和图租约结束再释放地址。
- [传输回执](../../ember/weights/native_load.py) 的 `native_bootstrap`、`before_torch`、`mapped_monotonic`、`admit_monotonic`、`first_h2d_monotonic`、`adopt_monotonic` 和 `data_ready_monotonic` 区分提交、映射、放行、拷贝、接管和数据就绪。原生 `total_seconds` 从开始映射算起，含等待放行。开 `EMBER_MODEL_STAGE_PROFILE=1` 可查看 `graph_materialize.bind_gc_seconds` 与 `bind_full_gc`。

[无权重预恢复](../experiments/2026-12-15-prepared-image.md)使用 `ResidentRuntime.prepare_image(config)` 将带 VMM 权重的执行镜像直接恢复到未激活状态。相同配置的 `load()` 首次激活才读取分片并发布 Ready。SAVE 设 `EMBER_RESIDENT_SCRATCH=1` 后，激活区和浮点工作区可在停放时撤销物理映射。独立缓冲区通信使用 `EMBER_IMAGE_STARTUP=operators`，打包通信可用 `full`。

[Resident Runtime](../experiments/2026-12-15-resident-runtime.md) 由服务进程持有，在模型选择前调用 `prepare()`。`load(config)` 返回新的 `DistributedEngine`。SAVE 在执行镜像上启用 `EMBER_RESIDENT_WEIGHTS=1` 后，`unload()` 可排空服务、释放 KV 和权重物理页，保留虚拟地址与图。再次 LOAD 仅在配置、模型身份和归档计划匹配时复用。`close()` 释放所有组。

[通信与图外内核](../experiments/2026-12-15-image-startup.md)在上述镜像上增加 `EMBER_IMAGE_STARTUP`，缺省为 `off`。SAVE 设为 `full` 编译两组对称内存的布局和分配边界，并为每个 rank 生成 QKV、仅 KV、局部候选和全局选词的四个 cubin。LOAD 设为 `full` 启用两项，`comm` 或 `operators` 只启用一项，`off` 用于同归档对照。记录见 `stages.image_startup`、`collective_prepare`、`prefill_collective_prepare`、`image_kernels` 和 `image_kernel_bind`。

通信路径要求打包的 BF16 行缓冲区与 FP32 候选区，按 SAVE 的布局和游标恢复分配效果，使用本进程新建的组、映射和信号区。静态内核要求匹配的 PyTorch CUDA 启动接口、设备能力、源码、张量步长与二进制摘要。显式启用时缺少合格计划或核对失败将停止启动。

[执行镜像 v1](../experiments/2026-12-15-execution-image.md)覆盖已取得 tensor-core 注意力资格的稠密 Qwen3 BF16 TP 路径。按上述索引、AOT 和通信配置启用权重打包、算子资源、QKV 融合和独立 prefill 流。SAVE 另设 `EMBER_EXECUTION_IMAGE=1`，生成每 rank 的 `execution-image.json`，组计划的 `images` 按 rank 保存其 SHA-256。缺省 SAVE 继续生成原归档。

- 镜像归档 LOAD 自动直绑，可显式设 `EMBER_EXECUTION_IMAGE=1` 要求镜像，设为 `0` 可在同归档构造模型做消融。直绑默认使用 `root` 传输和已保存的 prefill 布局，主机准备独立于 `EMBER_EARLY_MODEL_META`。保留原生库、重叠与索引要求。记录见 `stages.execution_image`、`image_read`、`image_bound_monotonic` 和 `startup_plan.early_meta`。
- 旧归档沿用原入口。显式要求镜像但缺失、rank 摘要或传输身份不符、图形状和后端不合格时停止恢复。额外 mixed backbone、EP 和副本权重汇集尚未接入。

[P0-4 prefill 布局复用](../experiments/2026-12-15-graph-handover.md)由 `EMBER_SAVED_PREFILL_PLANS=1` 显式开启。合格 LOAD 从 `execution_resources.contracts.prefill_graphs.plan_layouts` 读取普通双槽预热布局。每槽绑定一次现场计划，核对后端与归档参数，错位拒绝启动。保留 SAVE 长短布局验证、通信映射和原图交接顺序。`stages.prefill_plan_source` 和 `prefill_plan_calls` 记录实际来源和调用数。额外 mixed backbone 沿用原流程，普通 mixed forward 可使用。

[Native LOAD 消融入口](../experiments/2026-12-15-native-load.md)使用 `EMBER_WEIGHT_RESTORE=model|host|layout|root`。`model` 默认按原回调传输。`host` 提前校验 RankArchive 并预绑定文件，`layout` 再从 `weight_layout` 恢复紧凑根和视图，`root` 进一步在根就绪后发起传输。后两者的传输器只借用最终存储。沿用现有归档、地址、别名、租约及全组 Ready 检查。各 rank 的 `stages.weight_restore` 记录实际选择和原因。要求原生索引直读、合并计划、紧凑 BF16 和传输重叠。旧库、无计划或副本汇集保留原路径。选中后验证失败停止 LOAD。新库可选 `ember_planned_clock` 报告读取派发、首笔 H2D 提交及最后流同步的单调时间。

[统一策略](../../ember/execution/startup.py) 将 LOAD 主机准备跟 DP 汇集分开。保留 `EMBER_EARLY_MODEL_META=1` 和已验证的 AOT 归档时，worker 在 CUDA 初始化期间导入符号形状、CuTe、TVM FFI 和 Jinja2。控制器根据 tokenizer_config 和已验证的 Transformers 5.19.0 直接解析 Qwen2Tokenizer，其他配置走 AutoTokenizer。启动统计中的 `preload_host`、`read_files`、`overlap_comm` 是运行期计划，实际读法见 `weight_pipeline.file_reads` 和 DP 的 `dp_transfer_overlap`。

- 符合条件的稠密副本、TP 和 EP 使用有索引的归档和导出 `ember_transfer_files` 的原生库。按原偏移、宽度和步长读取，专家 up/gate 分别读取后交错，保留词表补零。无索引或旧库仍可走原映射流程。同构副本汇集由下节的索引和拓扑规则决定。
- EP4 的 FlashInfer 0.7.4 使用已安装的 SM90 BF16 专家入口和原归一化实现，保留专家对象校验和现场 prefill 预热。TP4 在模型绑定后后台导入通信与注意力模块，主线程仍按原顺序执行对称内存分配、rendezvous、同步、ReduceNorm 工作区创建和图恢复。
- `EMBER_STARTUP_OVERLAP=0` 关闭统一准备。TP4 可单设 `EMBER_COMM_OVERLAP=0` 关闭后台导入。TP1 副本未设统一开关时继续读取 `EMBER_DP_STARTUP_OVERLAP`。SAVE 不受影响。见[分组实测](../experiments/2026-12-13-shared-ready.md)。

### TP2 统一启动与兼容性

- 已验证的 H20 TP2 形状为 BF16、64 槽、上下文 4096、页长 16、chunk 128、每卡 Q32/KV4、head_dim 128。新 SAVE 通过后端文件哈希和签名校验后选择 dedicated-tc，旧 dedicated 归档保留 SIMT。启用提前导入和重叠传输时，`startup_plan.prime_prefill` 在图构建期间准备图外算子，可通过 `EMBER_TP_PRIME=0` 单独关闭。见[实测](../experiments/2026-12-13-tp2-latency.md)。

- TP2 的非融合快速路径可使用上述索引、原生传输和 prefill 归档。SAVE 和 LOAD 均启用 `--overlap-weight-loading`，沿用 `EMBER_NONFUSED_INIT_PLAN=1`。未启用权重重叠的旧 TP2 归档保持原协议。TP2 可提前加载 exact CuTe 和注意力模块，沿用 two_shot 归约，无需加载 TP4 的 MNNVL 后端。
- 支持 `--prefill-decode-overlap`、`--worker-prepare-overlap` 和持久化 prefill 图。TP2 配置在 worker 提前准备并启用批次 token 预算时复用请求更替策略。实测参数及兼容性见[TP2 验证](../experiments/2026-12-13-tp2-ready.md)。

### TP4 主机模块预加载

满足 `overlap_comm` 且归档有 FlashInfer AOT 时，`startup_plan.early_backend` 默认开启。在 CUDA 初始化线程运行时选择 exact CuTe 主机模块并导入通信和注意力依赖。未指定架构时仅在导入期间设置 SM90a，按 rank 选卡后校验设备能力和归档。设 `EMBER_TP_EARLY_BACKEND=0` 回到建模后后台导入。[分组验证](../experiments/2026-12-13-tp-comm-ready.md)。

### EP4 图外 prefill 归档

- 在 SM90、FlashInfer 0.7.4、CuTe 残差主干、EP4 本地注意力与专家 AOT 上，Qwen3 MoE 的 head_dim 128 且无 rope_scaling 时 SAVE 默认启用。设 `EMBER_EP_PREFILL_AOT=0` 可关闭。要求 `EMBER_MOE_AOT=1`、InitPlan、FlashInfer 分页 prefill，不与 prefill 图或私有 FA3 库共用。
- v3 计划的 `group.startup.ep_prefill_aot` 缺省为 false。新归档按 rank 保存 flashinfer-aot 库清单与文件、prefill-norm.json 和 prefill-rms.o。LOAD 读取标记，在图交接后绑定，保留现场完整预热并核对库映射。设 `EMBER_EP_PREFILL_AOT=0` 可单独关闭。见[实测](../experiments/2026-12-13-ep-prefill-init.md)。
- 本地 EP 空闲入场时，目标至少 8 条且已到达至少 2 条可延长一次，时限仍为原窗口两倍。单请求不延长，活跃 decode 不进入该等待。

### DP4 启动期权重 AllGather

[DataParallelEngine](../../ember/distributed/dp_engine.py) 在 LOAD 时默认自动选择 NVLink 汇集。需要同机多个 TP1 稠密副本、同一权重索引摘要、连续无补齐且能按副本数均分的 BF16 视图、支持共享映射的原生传输库，以及 NVML 确认各卡之间均支持 NVLink P2P。新 SAVE 在权重索引回执中写入 stripe_unit，表示各连续视图 BF16 元素数的最大公约数，0 表示不支持条带传输。旧回执在 LOAD 读取一次索引推导。各 worker 仍校验自己的索引、参数与源文件。旧库缺失汇集接口、没有索引、拓扑不适用或探测不可用时沿用独立加载。显式 `EMBER_DP_WEIGHT_GATHER=0` 关闭，`1` 强制选择并由调用方保证硬件和库可用。运行时故障直接报错。

[映射与同步](../../ember/weights/replica_gather.py) 通过私有 Unix 域套接字交换 CUDA VMM 句柄，每卡两个 64 MiB 临时设备槽，对端只读。[原生加载器](../../runtime/weight_transfer/transfer.cpp) 只提交本卡负责的 H2D 份额，轮转读取各卡的槽，直接写入最终参数。第 N 轮发布进度前完成本轮 H2D 及上轮全部读取。各卡都进入本轮后，上一轮的设备槽才可复用。最后一轮读完后统一退出并解除映射。运行期指标中 `bytes` 为实际 H2D 字节，`dp_peer_bytes` 为按布局计算的对端接收字节，另用硬件计数验证。

汇集路径默认开启 `EMBER_DP_STARTUP_OVERLAP`。新库用原 SAVE 索引按偏移读取本卡分片，交替填充两个 pinned 槽，文件描述符随传输关闭。上一版 VMM 库仍可走原映射读取。双 AOT 和提前建模同时生效时，CUDA 初始化期间准备主机依赖。匹配已核对的 Qwen2Tokenizer 配置与 Transformers 5.19.0 时直接解析类名，保留每副本独立实例。其他版本走 AutoTokenizer。启动统计增加 `weight_gather`、`startup_stages` 和 `dp_transfer_overlap`。原归档无需重新 SAVE。详见[DP4 启动验收](../experiments/2026-12-13-dp-ready.md)。

## 单 GPU 现代 worker Runtime

`ember.cli --tp-size 1`默认使用`DistributedEngine`和共享 worker 的SAVE/LOAD、调度及图生命周期；`--legacy-single-engine`明确回到原`Engine`及其旧归档，两种归档不能混用。单rank`Collective`使用本地稳定buffer、无跨卡归约或候选gather，仍由共同`ExecutionResources`持有；非融合BF16/FlashInfer fastpath可使用TP1 InitPlan及权重加载/H2D流水。`EMBER_EARLY_CUDA_INIT`、`EMBER_MODEL_META_PREWARM`及已验证Qwen3-32B/H20签名的`EMBER_EXACT_CUTE_NORM`默认开启，旧v1 norm归档须按原合同关闭或重新SAVE。prefill/decode并发、worker准备、整段及页尾prefill图现允许TP1显式开启，单rank图资源登记跳过不存在的gather buffer。新归档与验收见[累计实验](../experiments/2026-12-10-tp1-full-optimizations.md)，原默认路径见[TP1实验](../experiments/2026-12-10-tp1-modern-runtime-startup.md)。

## 原生 DP 副本

`ember.cli --dp-size N --tp-size T` 在单个 HTTP 服务内运行 N 个 Ember `DistributedEngine`；未设置 EP 时每副本 T 个 rank，设置 `--ep-size E` 后每副本 `max(T,E)` 个 rank。每个副本的 worker 环境只暴露 `CUDA_VISIBLE_DEVICES` 中对应的设备，rank 仍为组内序号。DP 入口按在途请求数选副本、轮转处理平局，保留原请求结果和流式事件格式；`/stats`与`/profile`报告各副本，Ready须所有副本完成。启动前一次规划所有 rank 的 CPU，独立副本得到不重复的核心；tokenizer 首次懒导入与 GPU worker 启动重叠。启动线程保持存活到 worker 关闭，以满足 Linux 父线程死亡信号的生命周期要求。

DP SAVE 在根目录创建 `dp_i` worker 组归档，所有副本成功后提交 `ember-dp-v1` 的 `complete.json`；LOAD 先检验 DP 数量、组宽度、模型/执行配置及每个子归档 SHA256，再沿原归档合同恢复。设备 ID 不进入图归档身份，同型号硬件可以迁移；旧单 worker 归档与 DP 根归档不可互换。`--legacy-single-engine`不支持 DP。实现位于 `dp_engine.py`，GPU 资格与启动时间见[原生 DP 实验](../experiments/2026-12-10-native-dp-startup.md)。

## 原生 EP 专家分片

2026-12-11新增验收：EMBER_EP_VOCAB_SHARD=1使attention-DP复用TP VocabHead，只分片untied LM head、embedding继续复制。decode先收集各rank最终hidden，词表分片计算后复用精确FP32候选归约，取本rank输出行；prefill hidden原已复制，所有rank参与投影但不重复gather hidden。对称gather存储采用匹配输入dtype的view，保留候选ID位模式。model_output合同与参数资源布局区分新图，须用ep-vocab-shard-20261211/archive-vocab-shard-v2；旧归档不能混用。受控单项吞吐+1.00%、稳定间隔−2.01%、每卡少444MiB，见[验收](../experiments/2026-12-11-ep-vocab-admission.md)。当前四并发完整性能配置同时使用既有 --admission-window-ms 5及全部前述累计开关，已达647.162 token/s；窗口属运行时策略、不改归档。新词表开关默认0，单请求等待代价见报告末段。

2026-12-11新增验收：EMBER_EP_INPUT_STAGING=1在attention-DP复用TP pinned输入包，batch1每步32字节H2D，改变固定输入布局，须用ep-input-staging-20261211/archive-input-staging新SAVE。EMBER_EP_PLAN_REUSE=1在该路径复用相同indptr/物理页表的已审计SIMT计划，只上传末页长度；跨页/换页走完整plan，恢复后清空缓存键，DMA围栏覆盖末页上传。计划复用为运行时策略，同一新归档可开关；不适用于Tensor Core/step_resources。两项叠加已验收累计LOAD+6.02%、528token全同、零capture，见[图外开销验收](../experiments/2026-12-11-ep-decode-host-overhead.md)。后续本配置性能测试须同时开启这两项及原EXECUTION_FUSION/SMALL_EXPERTS等累计能力；新开关默认0保留消融入口。

2026-12-11新增验收：合格EP decode的完整softmax/top8/归一化合入共享路由kernel，ep_decode_moe v4；显式 EMBER_EP_SMALL_EXPERTS=1 进一步使用原生四token小行数专家，合同升v5，记录up=[16,32,64]、down=[16,64,64]、FP32固定slot顺序合并。资格沿用world4/hidden2048/intermediate768/128专家/top8的准备判定，使用原交错权重；prefill保留CuTe、通信和图生命周期不变。两项累计LOAD+10.46%、528token全同，见[验收](../experiments/2026-12-11-ep-route-small-experts.md)。最终须同时开EMBER_EP_EXECUTION_FUSION=1并用ep-next-small-20261211/archive-small-experts新归档；后续性能测试使用此完整累计配置。小专家默认0可回到v4路由归档；旧v3路由归档须重新SAVE。

已验收组合：EMBER_EP_EXECUTION_FUSION=1复用共享ResidualBackbone、复制词表及双阶段QKV准备融合；ep_execution合同v4标记BF16残差边界、CuTe精确归约与vector8布局、RoPE FMA次序。需新SAVE，最终归档ep-tp-reuse-fix-layout-20261211/archive-tp-reuse-cute-vector8。Qwen3-30B-A3B/H20/TP1×EP4完整累计LOAD吞吐+8.74%，528token及固定上下文logits与原累计基线全同，见[数值修复与验收](../experiments/2026-12-11-ep-tp-reuse-numeric-fix.md)。默认0保留旧归档入口；后续此配置性能测试须开启。TP原FP32残差、add-norm和准备融合默认模式保持。

2026-12-11：精确top-k进一步内联原8项归一化，使用`tl.sum`与`tl.div_rn`并以单warp执行；保留原全专家softmax和并列顺序。`ep_decode_moe`合同升v3，`routing=top8-exact-torch32-normalized-warp1-v2`，需新SAVE；4136行路由逐元素一致，完整LOAD吞吐再+2.76%，见[验收](../experiments/2026-12-11-ep-moe-followup.md)。专家GEMM与确定性finalize实现不变，旧v2记录如下。

2026-12-11：已验收的64行decode tactic且`norm_topk_prob`为真时，top-k选择/排序/int32 ID由固定128专家/top8 Triton kernel完成，保留原全专家softmax、sum/div及当前PyTorch并列顺序。`ep_decode_moe`合同v2加入`routing=top8-exact-torch32-order-v1`，需新SAVE；LOAD零capture，完整输出一致、吞吐+4.28%，见[路由验收](../experiments/2026-12-11-ep-router.md)。选中项softmax数值变换未通过整模型输出验收，不保留。

2026-12-11：已验收Qwen3-30B-A3B形状的fused EP attention-DP decode默认使用64行CuTe tactic；准备阶段选择，SAVE写入`ep_decode_moe`执行资源合同并捕获，LOAD恢复已有图且不调优。prefill策略不变；需要新SAVE，旧归档资源digest不匹配。完整累计LOAD吞吐+21.88%、输出一致，见[验收](../experiments/2026-12-11-ep-decode-tactic.md)。

`ember.models.adapter` 注册 `qwen3_moe`，配置解析支持官方 Qwen3 MoE 的 sparse-step、top-k、专家数和 router 归一化。`--tp-size 1 --ep-size 4` 为纯 EP4：每 rank 复制注意力、词表和 router，只装载四分之一专家；`--tp-size 4 --ep-size 4` 同时使用注意力 TP4 和专家 EP4。纯 EP 在 `ParallelConfig.attention_tp_size=1` 区分归档身份；其他模型原归档字段保持不变。每层专家局部输出通过既有 `Collective.all_reduce` 合并，执行形状固定并可捕获，checkpoint 的远端专家权重不读取到本 rank。纯 EP 暂用复制词表，不接入 expert-aware activation arena、operator resources 或 rank-packed weights。GPU 资格和边界见[EP 实验](../experiments/2026-12-10-native-ep.md)。

纯 EP4 BF16/FlashInfer SAVE/LOAD 可使用 `--overlap-weight-loading` 和 `EMBER_NONFUSED_INIT_PLAN=1`，InitPlan 后端身份为 `bf16-paged-ep4`，与 TP 归档及旧 EP 归档隔离；`EMBER_WEIGHT_TRANSFER_OVERLAP=1` 可在 LOAD 时并行 H2D 和图恢复。新 SAVE 必需，资格与实测见[EP4 启动优化](../experiments/2026-12-11-ep-initplan-startup.md)。

`--ep-fused-moe` 仅对 Qwen3 MoE BF16、SM90、专家宽度32倍数和 hidden宽度8倍数有效；专家 up/gate 由原 checkpoint 直接填充到 32 行交错的唯一参数存储，forward 调用确定性本地专家 fused 算子后沿用原 all-reduce。开关进入执行归档身份，需要新 SAVE；不生成额外权重文件。纯 EP4 实验见[本地专家 fused MoE](../experiments/2026-12-11-ep-fused-local-experts.md)。

已开启 `--ep-fused-moe` 时，可在 SAVE 或 LOAD worker 启动前设置 `EMBER_EP_EAGER_PREFILL=1`，使 prefill 从交错权重临时恢复原 BF16 专家计算，decode 仍调用 fused 算子。默认保持完整 fused；环境变量只切换图外 prefill 执行，不改变 decode 图或归档身份，现有 fused SAVE 可直接 LOAD。LOAD 启动与长输出吞吐的取舍见[EP 数值、启动与长输出验收](../experiments/2026-12-11-ep-three-gaps.md)。

`--ep-attention-dp` 显式开启纯 EP4 的请求本地 decode：要求 `attention_tp_size=1`、非 eager 且与 TP `decode_fastpath` 互斥。服务常驻请求上限由 `--max-batch N` 指定；每 rank 固定行数 `ep_local_batch=pow2ceil(ceil(N/world_size))`，coordinator 为每个请求固定 rank/行，空行执行独立哑任务。每 rank 的本地图只写自身 KV 并采样；专家层 AllGather 全局请求行，经本地专家与 AllReduce 后返回对应行。原生小专家仅处理全局四行，较大形状用 CuTe fused MoE。prefill 仍复制，模型图内贪心投影直接返回 token ID。容量改变图形状和归档合同，需新 SAVE。四槽资格见[原实验](../experiments/2026-12-11-ep-attention-dp.md)，十六槽资格见[新验收](../experiments/2026-12-12-ep-max-requests16.md)。

十六槽执行时，coordinator 按当前活跃请求最高本地行号选择1/2/4行已有图，保持固定 rank/行及归档合同，无需新 SAVE；C4因此仍走四行原生小专家。HTTP 服务等待连接队列设128；空闲接纳以 `admission_window_ms` 为基础窗口，大突发已进入至少半个目标容量且基础窗口耗尽时最多延至两倍窗口。活跃 decode 不等待接纳；上述运行时调整不改变归档身份。[C4/C16验收](../experiments/2026-12-12-ep-c4-c16-followup.md)。

`--ep-decode-relay` 是 attention DP 的运行时设备 token 接力，复用同容量 SAVE 归档。双缓冲按 `rank*ep_local_batch+row` 定位，下一轮跨环槽使用全局行数作为跨度；worker 完成围栏后合并各 rank 的采样结果。关闭时沿用同步 EP decode。四槽配对结果见[EP relay 实验](../experiments/2026-12-11-ep-relay-throughput.md)，十六槽结果见[新验收](../experiments/2026-12-12-ep-max-requests16.md)。

## 模型适配与数值

`ember.models.adapter` 注册 qwen3/llama/qwen3_moe，负责结构、权重分片迭代和执行组合检查。`models/dense.py` / `dense_tp.py` 共享 decoder、paged KV 与 packed/vocab 执行；Qwen3 和 Qwen3 MoE 保留 Q/K Norm，Llama 省略 Q/K Norm。原 Qwen3 导入入口为兼容包装。

Llama default/llama3 RoPE 在物化时建立固定 FP32 频率，前向不替换地址或按实时长度重建资源；scaled RoPE 不走默认 theta-only FlashInfer 入口。Llama 禁止 Qwen3 专用 decode_fusion，也未取得其免 forward 初始化资格。

`LlamaConfig.residual_in_fp32=True` 为静态 TP fastpath 策略。`ResidualBackbone` 和混合 dtype add-RMSNorm 原位维护 FP32 残差并返回 BF16 激活；权重、GEMM、KV、通信 dtype 不变。GraphManager 不感知该模型差异。真实 GPU 范围与数值门槛见[最终精度验收](../experiments/2026-12-05-bf16-residual.md)，不能外推未融合 Llama、8B 或长上下文。

`StopTokens` 按 tokenizer→模型 config→generation_config 读取 EOS；显式 null 表示无默认终止。请求入场冻结 `eos_token_ids`，所有完成路径遇任一 EOS 结束并释放请求页引用，缓存引用独立持有。

## Rank-local权重产物（显式实验候选）

`EMBER_PACKED_WEIGHTS=1`仅在InitPlan SAVE/LOAD生效：SAVE图capture后再次读取原checkpoint，按TP切分和packed参数映射写出每rank的`rank-weights.bin`与最后发布的`rank-weights.json`；LOAD先核模型参数签名、rank、dtype、原checkpoint配置哈希及分片大小/mtime，再mmap二进制文件，复用原`WeightPipeline`双槽pinned host/H2D和同一图归档。缺失或不匹配直接拒绝，不回退原始分片。产物约15.26GiB/rank，SAVE额外约15s；仅单配置LOAD启动改善0.410s，默认关闭，证据见[实验](../experiments/2026-12-10-rank-weight-packing.md)。

## Coordinator tokenizer/worker 启动重叠（显式候选）

`EMBER_TOKENIZER_OVERLAP=1`令coordinator在`_start_workers`完成控制通道派发后再加载`AutoTokenizer`和`StopTokens`，与rank模型存储、通信和权重准备重叠。`_receive_all`及全组`commit_ready`仍在tokenizer和所有rank就绪之后，未提前接受请求；worker不依赖coordinator tokenizer。默认关闭，不改变归档身份或执行热路径；Qwen3-32B TP4的同归档LOAD启动少4.535s，见[实验](../experiments/2026-12-10-tokenizer-worker-overlap.md)。

## 执行计划与初始化合同

### CUDA 初始化期间构建模型

在 Qwen3-32B BF16 TP4 LOAD 开启提前 CUDA、`pack_tp_buffers` 和 prefill AOT 时，设置 `EMBER_EARLY_MODEL_META=1` 可提前按 rank 与 world size 构建 meta 模型。词表分片和各层持有同一个 Collective，在 Gloo 就绪并完成 Foundry 初始化后核对拓扑并绑定流。GPU 存储、通信和图仍按原顺序准备。默认关闭，复用现有 SAVE。已验收的累计配置见[配对结果](../experiments/2026-12-12-early-meta.md)。

### LOAD 原生权重传输

BF16 TP4 dense fastpath 在 InitPlan、紧凑参数、重叠读权重、`EMBER_WEIGHT_TRANSFER_OVERLAP=1` 和 `EMBER_WEIGHT_ON_STORAGE=1` 下，可将 `EMBER_WEIGHT_TRANSFER_LIBRARY` 设为可信的离线构建库绝对路径。LOAD 将映射的 1D/2D 同类型权重视图批量交给 [C++ 传输循环](../../runtime/weight_transfer/transfer.cpp)，保持原双槽和最终参数地址。传输线程排空独立流后释放槽，主线程在图交接后检查传输错误并提交全组 Ready。默认关闭，无需新 SAVE，见[构建与实测](../experiments/2026-12-12-native-transfer.md)。

### TP4 对称内存布局

非融合 BF16 TP4 decode fastpath 可在 SAVE 和 LOAD 同开 `ParallelConfig.pack_tp_buffers=True`（CLI `--pack-tp-buffers`）。每条流的 BF16 归约区和 FP32 候选区共用一次 rendezvous 和同一底层存储，尾部按 16 字节对齐，两个视图不重叠。并行 prefill 仍独立创建通信组、存储、信号和流。开启时布局进入归档兼容性，需新 SAVE，默认关闭保留原归档。资源规划算法的精简不改变计划描述，见[验证数据](../experiments/2026-12-12-packed-tp.md)。

### 图外 prefill 离线准备与提前传输

Qwen3-32B BF16 TP4/H20、prefill InitPlan、QKV 融合及精确 CuTe 下，SAVE 与 LOAD 同开 `EMBER_PREFILL_AOT=1`，每 rank 随图归档保存两个动态行数、宽 5120 的归一化对象及 `prefill-norm.json`。LOAD 校验原 norm_dispatch、CuTe 和 TVM FFI 版本及对象哈希，绑定首层输入与残差路径。Triton 缓存键在本机与导入并行计算。叠加 `EMBER_FLASHINFER_AOT=1` 将 SAVE 用过的图外 attention、SiLU 库存入 `flashinfer-aot/`，LOAD 校验并在 Ready 前核实映射，与私有 FA3 互斥。两项均需对应的新 SAVE，只使用可信归档，缺失或不符时拒绝启动。

TP4 紧凑权重、InitPlan 和提前 H2D 已开启时，LOAD 可另设 `EMBER_WEIGHT_ON_STORAGE=1`，由 `allocate_dense_tp` 在最终参数视图与别名稳定后调用 `on_storage(model)`，复用 WeightPipeline。后续算子绑定和 RoPE 准备不读取参数内容。保留图交接后的传输完成检查及全组 Ready。三项默认关闭，见[实测与归档](../experiments/2026-12-12-first-use.md)。

### 整批 token 预算

`ParallelConfig.batch_token_budget=0` 保持原chunk轮转。正值要求coalescing及`mixed_forward`，须在`max_batch`与已有`prefill_capacity`之间，且不同时设置独立`mixed_prefill_tokens`。调度先选择并保护decode，再按活动请求顺序分配剩余预算给未完成prefill；单请求可超过原chunk128，但联合前向总行数不超预算。沿用原页/COW、设备token relay与完成围栏，纯decode保持原融合图。字段不进入compatibility，当前2048候选复用原归档，未命中采样图时使用已有eager路径，不允许LOAD捕获。默认关闭；C16平均TTFT/吞吐改善但流式P99回退，见[实验](../experiments/2026-12-08-token-budget-c16.md)。

[DP4 长输入](../experiments/2026-12-13-dp-turnover.md)的 TP1 副本在设定正数整批 token 预算、worker 准备重叠且启用 turnover 时使用 pack 和混合注意力选择。TP1 合批可设 `--coalesce-requests 1`，SAVE 容量为一块加 decode 行，短请求仍可合批。H20 Qwen3-32B 单卡 batch 4、context 4096、页长 16、chunk 2048、已验收后端与输入签名使用 FA2 Tensor Core decode。分块与容量进入归档身份，预算是运行参数。

[EP4 分片 prefill](../experiments/2026-12-13-ep-local-prefill.md) 使用 `--ep-prefill-dp`，需要合批、FlashInfer、fused MoE、attention DP、`EMBER_EP_EXECUTION_FUSION=1` 和 `EMBER_EP_VOCAB_SHARD=1`。新请求等长、完整、可均分且没有在途 decode 或旧 owner 时，按请求轮转切分注意力及 KV，保持同一 decode 槽位。分片 prompt KV 只在所属 rank 有效，不能发布为全局前缀。该开关不改变归档。小批量 MoE 的 `--ep-one-shot` 改变 decode 图并进入配置身份，需匹配 SAVE 和 LOAD。

[EP4 长输入](../experiments/2026-12-13-ep-production.md)在 fused MoE、attention DP、FlashInfer 下，省略 `prefill_chunk_size` 时 LOAD 读取归档容量，其他模式在 `max_context >= 2048` 且开启 turnover 时使用 2048。分块至少 2048 时自动启用 pack，`--disable-turnover` 可关闭。EP `--coalesce-prefill` 按 `coalesce_requests` 扩大 SAVE 容量，`--batch-token-budget` 在容量内合批。实验性 `--mixed-forward` 只合入尚未分配本地 decode 槽且持有主机 token 的行，整步需无待完成 decode。共享前缀只发布所有 rank 都写过的 prefill KV。

`ParallelConfig.optimize_turnover=True` 在 TP4、正整批 token 预算、弹性 KV 显存预算和 worker 准备重叠同时启用时生效，跳过 `mixed_backbone` 和 `ep_attention_dp`。调度按目标分块回收前缀，物理组按叶节点和驻留页数初筛。图外混合批中，单行查询过半且 FlashInfer 自动选择 FA3 时使用 FA2。开关不进入归档兼容键。设置 `optimize_turnover=False` 或 CLI `--disable-turnover` 可做[同归档消融](../experiments/2026-12-12-tp-production.md)。

### 空闲请求接纳与单次分词

`DistributedEngine.submit_token_ids`与文本提交共用Request/EOS/队列路径；`generate_stream(..., prompt_token_ids=...)`接收调用方已经分词的输入。HTTP完成长度校验后传入同一token ID序列，模型输入及usage计数保持一致，避免再次encode。

`ParallelConfig.admission_window_ms`为运行期参数，默认0，不进入归档身份。只有引擎空闲且pending decode已flush时，`_admit_idle`才按固定截止时间收集请求；合批容量达到后提前结束，活动prefill/decode仍非阻塞收队列。关闭/诊断标记终止收集，按原顺序处理。统计在 `execution.admission_coalescing`，窗口时间包含CPU接纳工作。4ms在C16[各一次LOAD](../experiments/2026-12-08-admission-coalescing.md)中实际0.904ms凑齐16请求，HTTP吞吐+3.70%、全段decode尾部改善，平均TTFT增加51.535ms；需显式启用，不外推孤立请求或持续负载。

### Decode通信与归一化融合（C16候选，默认关闭）

`ParallelConfig.decode_reduce_norm` / `--decode-reduce-norm`仅允许TP4、BF16、Qwen3非`decode_fusion`的fastpath，进入compatibility，需新SAVE。`Collective.reduce_norm_scope()`只在decode前向中推迟row GEMM的归约；128处残差norm边界使用FlashInfer MNNVL融合，embedding独立归约，prefill私有collective不变。

`ReduceNorm`将协议flags声明为external tensor，工作区handle保有当前multicast/local/peer-table地址；SAVE记录合同与源码哈希，LOAD重建peer映射并绑定，物化后重置Lamport状态，再发布Ready。图租约释放后才销毁工作区。PDL关闭、输出复用row storage、残差独立维护。固定同批C16吞吐+2.75%，HTTP C16持平、尾延迟并非全面改善，详见[验证记录](../experiments/2026-12-08-decode-reduce-norm.md)。

### 预算内物理 KV 前瞻

物理预算开启时，采样prefill/首个采样单token命令用 `Scheduler.decode_lookahead_groups()` 预览活动请求未来最多64token的需求。`PackedFreePages.lookahead_groups()`按原分配顺序扣除live空洞，最多4组且不超过预算余量，不分配逻辑页。

`KVResidencyTracker.reserved`临时保有这些backing组，与页引用共同决定原commit/release。实际活页优先，超预算先撤销无引用spares；idle/EOS排空及trim清除未使用预留。原worker drain/VMM写前读后边界保持。运行期物理预留不改变固定VA、图合同与SAVE/LOAD身份；原“按引用组”驻留另允许上述受预算限制的短暂预留。验证见[物理KV前瞻](../experiments/2026-12-08-kv-lookahead.md)。

### Mixed prefill 运行期预算（C16 LOAD 已验证，默认关闭）

`coalesce_requests` 将跨请求合批上限纳入 SAVE 规划，默认4维持旧归档身份；增大时进入 compatibility，并扩大既有输入/activation/通信容量。图形状保留原1–4请求档，再增加较大2的幂档；16请求配置新增1024×8和2048×16双槽图，需新SAVE。没有ready decode时调度可用该容量，有decode仍沿用原共享预算。[C16对照](../experiments/2026-12-08-framework-parity-c16.md)已验证4→16的LOAD输出与零capture；16之外的大档位未GPU验收。

`mixed_forward` 为独立运行期候选，要求已有prefill/decode私有存储和首token relay，mixed预算加max_batch不得超过prefill容量。联合命令将decode放在prefill输入前部，host占位token在H2D后由TokenRelay补齐；一次eager模型前向的输出依次对应decode、采样prefill，沿用原ticket/EOS生命周期。仅小型greedy候选表补齐到已有decode桶，模型/GEMM不补齐；不新增capture、不改变归档身份。固定C16已验证，默认关闭，未与16请求大合批组合验收。

`ParallelConfig.mixed_prefill_tokens=0` 保持既有共享预算；正值要求 `prefill_decode_overlap` 且不超过 `prefill_capacity`。有 ready decode 时先按原规则选择/保护 decode，再独立使用该 prefill 预算；无 ready decode 时沿用 coalescing。保持 chunk 上限、轮转、前缀和页引用规则。该字段不进入 compatibility，资源容量及持久化图不变；图形状规则由 CPU-only `prefill_shapes` 供 SAVE、LOAD 和诊断共用。

`profile_report().scheduling` 仅在 profile 开启时记录 coordinator 规划墙钟和形状资格统计；实际 GPU 重放数看 `execution.rank_final`。候选及验收入口见[CPU 实现记录](../experiments/2026-12-08-mixed-prefill-cpu.md)。

预算256的固定长度C16 LOAD输出及零capture已通过；单轮吞吐+1.41%，但最大输出间隔增加，图覆盖不变，继续默认0。结果及边界见[LOAD 对照](../experiments/2026-12-08-mixed-prefill-c16.md)。

### Paged decode 的调度元数据

`TokenTask.context_blocks`为可选页号tuple。TP引擎在FlashInfer且非native decode_fusion时启用`Scheduler.paged_context`：context_slots为空，write_slot与有效context_length保持；执行计划直接拼接页表及last_page_len。其他路径沿用完整context_slots。该选择仅影响本进程组host/RPC表示，不变更图资源、SAVE/LOAD合同或逻辑页申请；协调端与worker须同版。证据见[页表调度](../experiments/2026-12-08-decode-gap.md)。

### Decode 准备融合与输入包

Tensor Core decode合格且模型存在`prefill_prepare_contract`时，paged decode复用该准备kernel，新增`decode_qkv_prepare`合同（phase=paged-decode，operations=qk-rmsnorm/rope/kv-write）。Q/K norm维持BF16边界，KV按实际stride写入，Q由独立图池/eager存储持有；需新SAVE，沿用原资源/恢复路径，无新开关。

StepResources的paged decode只清零、上传四个max_batch长度字段（tokens/positions/slots/lengths），完整context尾部无消费者；inactive padding及原DMA event保持，dense fallback和prefill仍完整填充。固定布局/地址不变，此项可复用已有归档。完整模型及尾延迟证据见[实验](../experiments/2026-12-08-decode-prepare.md)。

### Tensor Core decode attention

合格H20/TP4/Qwen3-32B BF16执行签名（max_batch64/context4096/page16/chunk128、每rank Q16/KV2/head128、pinned输入、原后端hash及Torch版本）自动选择FA2 Tensor Core decode并允许动态split-KV，不增加CLI开关。`decode_attention`版本1合同记录后端、split策略与单token查询；`qo_indptr`加入原ExecutionResources、operator metadata绑定及SAVE/LOAD静态地址核验，需要新SAVE。整数workspace以同一split策略在上下文上界定容，CUDA Graph保持固定padded容量，运行期更新其内部元数据；图生命周期、KV及完成围栏不变。其他签名保持原路径。完整输出、恢复及吞吐资格见[实验](../experiments/2026-12-08-tensor-core-decode.md)。

### 既有执行资源

词表fastpath的`model_output`合同由`greedy_output.output_contract`定义并纳入`ExecutionResources` digest：生成结果为int64 token ID，候选为FP32 `[score,id,0,0]`，rank-major汇集与局部首索引最大值保持最小全局ID的并列规则，padding不参与。合同版本2记录`cuda_reduction=fused-candidate-and-select-v1`：GPU局部归约/候选生成、全局选择分别一个kernel，CPU沿用Torch参考，NaN优先并取最低全局ID。C64/TP4对称候选buffer为4096 B。`DecodeExecutionPlan`与正常`PrefillExecutionPlan`使用该结果，`logits_required=True`保留完整logits；后者通过显式CPU/Gloo诊断汇集，不占用词表大小的常驻对称buffer。`GraphManager`直接消费token ID，图输出租约沿用原合同。该输出行为在当前`dense-decoder-v5-prepared-norm`中保留，使用新SAVE；输出验证见[融合修复](../experiments/2026-12-06-greedy-fused.md)。

CUDA BF16优化模型在分配阶段建立共享`PreparedNorm`：固定现有norm后端、PDL和设备能力，所有norm消费已绑定调用。`norm_dispatch`合同版本1记录后端、PDL、capability、安装norm源码SHA256、2D输入及worker生命周期，进入原ExecutionResources digest；执行中不重新选择后端。对应fastpath身份`dense-decoder-v5-prepared-norm`，需新SAVE，GPU资格见[主机优化实验](../experiments/2026-12-06-prefill-host.md)。

`EMBER_EXACT_CUTE_NORM`默认`1`、显式`0`关闭；默认只对已验证Qwen3-32B BF16/TP1或TP4/H20静态签名选择精确CuTe路径，其他配置仍用原绑定。合格SAVE/LOAD直接导入已安装FlashInfer的原`rmsnorm_cute`与`fused_add_rmsnorm_cute`函数，绕开包级广入口；`norm_dispatch`升级为v2，增加两个原函数源码SHA256和绑定方式，因而需新SAVE。CuTe后端、PDL和运算参数保持原值；GPU图仍走原持久化归档。旧v1归档可显式设`EMBER_EXACT_CUTE_NORM=0`加载，不能用v2路径直接LOAD。固定配置的[精确绑定实验](../experiments/2026-12-10-runtime-exact-cute-norm.md)、[六轮对照](../experiments/2026-12-10-runtime-startup-switch-stability.md)和[默认开启验收](../experiments/2026-12-10-runtime-startup-default-on.md)见记录。

`ParallelConfig.worker_cpu_affinity=True`在启动阶段按调用方cpuset和GPU NUMA规划互异物理核；`commit_ready`携带各rank的`host_cpu`，worker只绑定当前执行线程后完成全组Ready。`rank_startup.host_cpu`记录实际选择；物理核不足时保留继承mask。该选项是当前主机放置，不进入GPU归档兼容身份；`--no-worker-cpu-affinity`保留继承mask，准备及图物化阶段仍沿用原放置。

`DecodeExecutionPlan` 拥有静态输入、attention workspace、填充及 forward；`PrefillExecutionPlan` 在 decode 图地址固定后建立 eager workspace。`GraphManager` 统一 capture/SAVE/LOAD/replay 与输出所有权，通过 execution resource providers 获取通信地址，不派生模型专属生命周期。

`InitContract` / `InitResource` 声明版本、有序依赖及资源恢复策略；`BoundInitPlan` 绑定当前 `prepare/reset` 回调和强 owner。`record_initialization` 保存 version=2、完整合同和真实 driver events；`restore_initialization` 先核合同再恢复分配。opaque 库内部状态不由该合同自动序列化。

合格 Qwen3 TP4 fused SAVE/LOAD 自动使用真实分配重放、KV/通信重置、CPU 权重双缓冲、提前 module/exec 预热及逐图交接。`WeightPipeline(model, shards)` 分离地址准备和数据填充。`bucket_restored_seconds` 仅表示图交接；权重/运行状态/prefill/全 rank 完成前不得执行或发布 Ready。其他后端保留通用 warmup。

非fused BF16 TP4 FlashInfer实验入口 `EMBER_NONFUSED_INIT_PLAN=1` 使用独立 `bf16-paged-tp` InitContract revision 1，沿同一记录/重放与权重流水线跳过LOAD decode warmup；再启用 `EMBER_PREFILL_INIT_PLAN=1` 且 `prefill_graphs` 已启用时修订为 revision 2，SAVE在图capture前记录 eager prefill 初始化事件，LOAD只绑定当前进程FlashInfer planner并跳过两次prefill前向。两版归档合同不互换，均需对应新SAVE；默认路径不变。固定Qwen3-32B TP4/B64/context4096的GPU资格与首次请求代价见[decode流水线](../experiments/2026-12-09-runtime-startup-pipeline.md)及[prefill流水线](../experiments/2026-12-09-prefill-init-pipeline.md)。

`restore_init.configure_runtime()` 固定合格 Runtime 策略，不接受 prepared/retained/source_graph 等旧实验选择。[活动补丁](../../runtime/native_restore/README.md)不包含这些失败或收益不稳定的分支。

## 统一资源合同与 workspace 规划

合格Qwen3非fused形状（context64及4096固定签名）通过`compact_decode_int_qualified`沿用后端文件hash与固定签名。`bind_decode_int_workspace`在首次plan/capture前按最大context查询并绑定独占整数工作区；各bucket计划内容不共享。尺寸通过已有ExecutionResources storage/view合同进入归档digest及图租约，LOAD重新创建同尺寸后匹配；float workspace与自动KV预算保持原合同，逐token不增加查询。GPU资格与数据见[定容记录](../experiments/2026-12-06-compact-attention-workspace.md)。

`resource_schema` 的 `ResourceSpec` 区分逻辑身份、owner、storage、地址策略、恢复策略和复用能力；`ResourceUse` 声明字节范围、访问模式和内容版本；`OperationSpec` 声明依赖与 address/content/backend/group 就绪要求。描述必须在 JSON 往返后保持相等，不持久化 tensor、event 或当前进程 handle。

`compile_plan` 是准备阶段的 CPU 分析：检查 alias 范围、依赖、内容产生/覆盖及无序冲突。只有后端明确授予 capability、完整范围、相同 owner/串行完成域且没有持久内容消费者的 scratch 才可共槽。`scratch` 不承诺覆盖所有字节，也不产生可供后续读取的内容版本；`discard_write` 则需要显式版本。串行域是调用方必须兑现的执行合同，不是由名称推导出的 CUDA 同步。

`BoundResourceSet` 以 rank/group/generation/device/context 绑定当前 owner，按首次使用通过现有 `ResourceCatalog` 物化槽位；校验跨槽实际重叠、强 owner、图地址 pin 和带 epoch 的完成凭据。地址已绑定不等于内容/后端/组就绪；这些状态由真实 provider 发布。当前热路径仍用保留 tensor 与已有 worker 同步，不逐 token 遍历注册表。关闭顺序为 drain、释放 prefill wrapper、销毁图/unpin、释放 slot、释放通信。

`DecodeExecutionPlan.prepare_resources` 在 bucket 分配前规划 float workspace，prefill 在图物化后绑定。`bind_execution_resources(entries)` 借用已分配的权重、模型 buffer、KV、通信、图输入/staging 与 int workspace，构建 `ExecutionResources`：按真实 storage 归并别名，描述 dtype/shape/stride/offset 和 device/host_pinned/host；分配与初始化仍由原模块执行。通信 provider 使用 `register_resources(resources)` 注册 storage 与当前进程 rendezvous owner。

GraphManager 在物化前绑定合同；图建立后同时 pin workspace 与全局/当前 bucket 的执行资源，`graph.reset()` 成功后才 unpin。外部 handle 与 storage 都参与图租约。权重消费、prefill 和全组同步完成后，worker 调用 `publish_ready()` 发布并核对 content/group 要求；地址就绪允许先于权重内容就绪，不改变延迟加载时序。CPU staging 地址不参与跨进程固定地址核对。`InitContract.resource_schema()` 继续导出后端初始化依赖。

`workspace_plan.production_workspace_plan` 根据受控执行形状、SM/Torch 与五份实际 FlashInfer 后端源码哈希选择已验收共享策略；其他配置使用独占槽位。每 rank `ember.json` 保存 workspace plan 和完整 `execution_resources` 合同，兼容身份包含两者 digest；TP 配置为 `resource_schema=execution-resources-v2`。必须新 SAVE，缺失或不匹配时拒绝 LOAD。范围与实测见[workspace 验收](../experiments/2026-12-05-resource-schema.md)和[执行资源扩展](../experiments/2026-12-05-execution-resources.md)。

## 图、通信与 rank 所有权

`GraphMemory`作为执行资源provider声明共享capture pool、`serial-worker`完成域及`until-next-worker-execution`输出内容生命周期。Foundry SAVE各bucket使用同一pool；归档输出后以CUDA array view借用地址，视图保留graph owner并释放原allocator Tensor，使后续capture可复用空间。LOAD沿用原地址/allocator事件恢复，采样在接受下一次执行前完成；所有bucket图的资源租约释放后再关闭owner。合同进入`ExecutionResources` digest，需新SAVE。当前验收见[共享图池](../experiments/2026-12-06-graph-memory.md)。

`ResourceSpec.reuse='transient'` 与 `compile_plan(..., share_transients=True)` 支持执行内内容生命周期规划：单个全覆盖 discard_write 生产者及显式版本消费者，经依赖偏序证明不重叠后 best-fit 共槽；provider capability 与 owner/dtype/初始化策略一致。原 scratch 共槽合同保持不变。

`ParallelConfig.activation_arena` 将 dense TP QKV、gate/up、SiLU 输出接入同一执行路径，在 capture 前建立固定 storage，GEMM/SiLU 使用 out。`ActivationArena` 的完整计划由 `ExecutionResources.contract` 纳入归档 digest，与原执行资源同时 pin/unpin；关闭时恢复模块并释放资源。它叠加在现有 workspace/自动KV/fastpath 上，不建立另一套引擎。`rank_startup.resource_memory` 提供按 owner/内存位置去重的 storage 账目；静态激活槽位差额不计入自动KV可用预算。CPU已验，GPU状态见[建设记录](../experiments/2026-12-05-activation-arena.md)。

该入口最新累积启用 `StepResources`：decode/prefill共享固定int64 host/device包，CPU int32 attention元数据单独物化；所有bucket保留同一字段基址。host改写先等前次H2D event，device读写依靠原worker stream顺序；attention `plan(non_blocking=False)` 保持同步消费边界，后端int workspace仍独占。完整布局进入execution contract，需要新SAVE。`DenseForCausalLM.prefill_chunk(..., positions=None)` 可消费staging提供的位置张量，默认语义不变。

`WeightPipeline` 的两个host槽位由同一schema/binder声明与持有，合同及live bytes写入已有metrics；close先排空DMA并结束producer，再清ready队列、关闭shard迭代器和释放槽位。它属于启动期，CPU地址不持久化、不被模型图pin。当前累计CPU/GPU状态见[step资源记录](../experiments/2026-12-05-step-resources.md)。

LOAD InitPlan 且已有权重流水时，`EMBER_WEIGHT_TRANSFER_OVERLAP=1` 在模型存储稳定后启动单独 CUDA stream 的权重消费线程；producer仍只写两个 pinned host 槽。图恢复只绑定地址，handover 后必须 join 传输线程及其 H2D event，再进入 warmup/Ready；失败关闭取消 producer 并等待 consumer。该运行期时序不进入归档身份，验证见[权重传输流水](../experiments/2026-12-10-runtime-weight-transfer-overlap.md)。

`EMBER_WORKER_CPU_THREADS`设worker常规PyTorch CPU算子线程数；LOAD可另设`EMBER_WEIGHT_CPU_THREADS`仅覆盖模型创建后到权重/图物化完成的阶段，随后恢复常规线程数。两者不进入归档身份；四线程服务、八线程权重的单配置验收见[阶段线程记录](../experiments/2026-12-10-runtime-phase-cpu-threads.md)。

`EMBER_EARLY_CUDA_INIT=1`在worker接收启动配置前通过Driver API的单后台线程保留对应设备primary context，`run`在`torch.cuda.set_device`前等待并传播初始化错误，worker关闭后释放本方引用。它只改变当前进程CUDA初始化时序，不修改模型、图或SAVE合同；验收见[冷启动记录](../experiments/2026-12-10-runtime-early-cuda-context.md)。

`EMBER_MODEL_META_PREWARM`与依赖的`EMBER_EARLY_CUDA_INIT`均默认`1`，分别可显式设`0`关闭；若提前CUDA关闭，meta预热没有可重叠窗口而不运行。worker在等待primary context时创建并丢弃两个小meta模块，提前触发PyTorch首次模块初始化；随后仍从当前配置正常构建模型。无持久化资源或SAVE合同变化，见[启动验收](../experiments/2026-12-10-runtime-meta-prewarm.md)与[默认开启验收](../experiments/2026-12-10-runtime-startup-default-on.md)。

2026-12-06资格更新：累计激活/step合同已通过Qwen3-32B TP4非fused新SAVE/LOAD与数值验收，但无新增收益，入口保持默认False；权重host路径及其他组合仍待GPU验收。见[实测](../experiments/2026-12-06-cumulative-schema-gpu.md)。

coordinator 通过有序私有 Pipe 提交同一计划，每次一个 RPC 在途。无采样的 `prefill_batch` 默认在各 worker 接收后返回 `queued` 回执，coordinator 可推进逻辑进度、前缀引用并准备一个后继命令，同时 worker 提交前向、GPU执行。`WorkerPipeline` 在前向末尾记录 owned-stream event；worker 接收下一条命令后，先 drain，再变更 VMM、attention plan、共享输入/workspace或关闭资源。显式开启`worker_prepare_overlap`时，仅DMA安全的host包及轮换槽prefill规划允许前移至drain之前（见下方）。COW引用的逻辑释放不允许越过该物理完成边界；最终结果完成后仍排出KV释放。任一 rank 异常整组失败，不发布未完成请求结果。

按用户要求已移除 `ParallelConfig.overlap_schedule` / `--overlap-schedule`，prefill流水成为默认行为。fastpath的greedy decode也默认接入一步前瞻：`Scheduler.submit_decode`将尚未回传的结果表示为`DeviceToken(slot,ticket)`，CPU规划后继step；worker回执携带上次已完成结果，`resolve_decode`补齐CPU token、判断EOS/上限并发布结果。有未决token的请求不被抢占重算；达到已知生成上限不再规划后继，提前EOS至多丢弃一轮已接收后继的结果。空计划、空闲、诊断和关闭均排空未决工作。

`TokenRelay`在Ready前分配两组`max_batch`大小的int64设备槽及rank0 pinned输出。执行流先把greedy结果写入本轮槽、异步D2H并记录完成event；后继在固定图输入填充后，以合并连续段的D2D复制替换设备token引用，再replay。CPU收集结果及穿插prefill不使设备引用失效，直到其两槽轮转代次过期；过期后使用已收集的CPU值。relay地址不进入图、不持久化，原图归档身份与Runtime v4不变。stats分别记录prefill/decode异步接收、总完成围栏及设备token复制计数；当前资格见[decode流水记录](../experiments/2026-12-07-decode-relay.md)。

当前 symmetric buffer、multicast、peer/signal 表在图前建立并纳入资源核对。push kernel 只嵌入 device 表地址，LOAD 绑定本进程 peer 内容，不使用旧 IPC handle。图、参数/输出 owner 保活至 drain/reset，图销毁先于通信资源释放。

GEMM/TP两块流水的`prefill_tp_pipeline`配置、CLI与生产实现已按用户要求撤回；历史合同与实验入口仅保留在[冻结记录](../experiments/2026-12-07-tp-row-pipeline.md)。

`prefill_segments`配置、CLI及MLP段图实现已按用户要求撤回；冻结合同与原始实验见[历史记录](../experiments/2026-12-07-prefill-segments.md)。

`decode_fastpath` 选择词表分片、残差、通信及 pinned input；`decode_fusion` 要求 BF16、fastpath、context≤256，并通过模型组合检查。`borrow_reduce_output` 限 TP4 fastpath，借用 row 输出只能存活到下一次 collective，必须由残差执行及时消费。它们是执行布局配置，不是恢复策略。

TP4 BF16非decode_fusion的fastpath在`PrefillExecutionPlan`两入口自动使用`collective.prefill_scope`：行投影结果直接借用`tp:buffer`，embedding输出仍独立；作用域退出恢复原`borrow_reduce_output`值，decode图策略保持原样。`prefill_row_output`合同版本1纳入原ExecutionResources digest，声明prefill阶段、有效行范围、残差/norm及后续投影消费、下次collective前失效和serial-worker-stream完成域。合同新增要求新SAVE；fastpath模型身份仍为`dense-decoder-v5-prepared-norm`，验收见[免复制记录](../experiments/2026-12-06-prefill-borrow.md)。

每 rank `rank_N/` 完成后原子发布 `complete.json`。格式 `ember-tp-v2`；执行布局 `batched-prefill-v1`；模型执行 `dense-decoder-v2-fp32-llama-residual`；具有 InitPlan 的后端使用 `restore_protocol=backend-init-plan-v3-batch-prefill`。身份或布局改变须新 SAVE，LOAD 禁止 capture 回退。完整 checkpoint 内容校验在服务外，配置/地址与实际 Runtime 身份核验仍在加载边界。

## 算子调用方资源

`ParallelConfig.operator_resources` / `--operator-resources` 扩展原 `ActivationArena`，同时使用原 `StepResources`。`dense_operator_plan` 声明公开输出的生产者、消费者和串行存活区间；`ArenaLinear`、`ArenaMLP`、`ArenaNorm`、`ArenaAttention` 将既有算子的 `out` 绑定到规划地址。QKV 的 V 存活到 KV 写入，Q/K norm 到 RoPE，attention 到行投影，gate/up 到 SiLU、SiLU 到 down。输入形状只改变视图有效范围，参数及原算子后端保留。

`activation_arena` 合同版本2与 `operator_resources` 版本1记录输出参数、形状、dtype、完成域、workspace plan digest及decode/prefill元数据映射。沿用原资源绑定、图租约和execution digest；开启需新SAVE，关闭时该配置字段从兼容身份中省略，原归档继续按原合同恢复。当前入口为BF16非decode_fusion FlashInfer fastpath，默认关闭；验证与覆盖边界见[专项记录末段](../experiments/2026-12-06-operator-resources.md)。

`ParallelConfig.shared_blas_workspace` / `--shared-blas-workspace` 要求TP4 `operator_resources`和合格128 MiB attention共槽布局。`compute_workspace_plan`在原计划添加32 MiB `blas.float`、统一完成域及256字节对齐；容量预算仍沿用原attention计划。`BlasWorkspace`在worker stream首次GEMM前通过离线构建库绑定原Torch/cuBLAS工作区缓存，后续GEMM使用原分派。`blas_workspace`合同版本1持久化Torch身份和库SHA256，进入execution digest；新SAVE、LOAD零capture。图reset可先清除缓存，关闭阶段只删除仍由本binding持有的条目，然后释放原workspace owner；同槽地址由原图租约保活。构建入口与验证范围见[绑定说明](../../runtime/compute_workspace/README.md)和[实验末段](../experiments/2026-12-06-blas-workspace.md)。

## 动态 KV、prefix 与调度

`ParallelConfig.elastic_kv` / `--elastic-kv` 在原非fused FlashInfer fastpath中使用固定VA的物理按需映射。`KVResidencyPlan`版本4声明`token-kv-layer-head-dim`连续布局、CUDA粒度、常驻group0及serial-worker完成域；目标32 MiB的slab按完整逻辑页和CUDA粒度对齐。`KVVirtualMemory`通过CUDA Driver绑定保留外部VA，每slab一个映射，原`[layer,token,head,dim]`接口由stride表达；映射改变不重建graph。Foundry通过已有`note_reserved_allocation`登记外部地址，完整布局与owner进入原ExecutionResources、图租约和SAVE/LOAD合同。

`KVResidencyPlan.description`增加`allocation_policy=pack-live-physical-groups-v1`并进入原归档digest。coordinator在全部rank确认几何后、请求入场前调用`BlockAllocator.configure_residency`，以schema的`blocks_per_group`建立`PackedFreePages`：位图优先选择有活页组的空位，再选择完全空闲组，group0常驻优先；无迁移、无逐token全表扫描。COW源pin释放前页不能回到空闲池。非elastic路径沿用FIFO；合同升级要求新SAVE。见[实现与GPU资格](../experiments/2026-12-06-kv-packing.md)。

`BlockAllocator`仅在逻辑页引用0↔1转换时通知`KVResidencyTracker`；请求、prefix及COW源复制pin共用原引用计数。coordinator把组级增量附于下一条有序RPC，worker在前次GPU操作完成后解除无引用映射、提交新增映射；完成迭代后也排出释放增量。仅常驻group0在owned stream上零初始化，保留padding与tensor基址。其余有效KV由模型写入或COW有效前缀复制生产，attention仅读取页表/末页长度指定区间；弹性KV恢复内容为`discard`，显式`zero()`仍供诊断调用。版本4合同需新SAVE；验证见[初始化精简](../experiments/2026-12-06-kv-initialization.md)。关闭顺序为GPU drain → graph销毁/unpin →资源合同关闭 →KV unmap/VA free →通信关闭。

`engine.kv_memory()`为空闲只读快照，保留prefix；`engine.trim_kv_cache()`要求idle，逐出prefix并回收无引用组。模型诊断临时提交所需页，完成后恢复原驻留集合。`ExecutionResources.residency`注册实际驻留查询，`memory_report.storage_bytes`按真实backing计数，`virtual_bytes`另报storage地址跨度；VMM页不进入Torch allocated。当前显式开启、固定Qwen3长上下文GPU资格及新SAVE要求见[映射成本记录](../experiments/2026-12-06-kv-mapping-cost.md)。

`ParallelConfig.auto_kv_capacity` / `--auto-kv-capacity` 开启 schema 预算转 KV：`capacity_plan.plan_kv_capacity` 对同一 workspace schema 编译独占与选定计划，差额除以 `kv_resource_specs` 的每 block 字节数，最多补足 `1 + max_batch × ceil(max_context/block_size)`，且不缩减 `num_blocks`。worker 在 KV 分配前完成规划，将同一 workspace plan 交给 ExecutionPlan；coordinator 用 `agreed_kv_capacity` 核对全部 rank 后以实际 blocks 构造 scheduler。`engine.num_blocks` 是实际容量。

完整 `kv_capacity`、实际 `kv_geometry` 与 workspace digest 纳入每 rank 归档兼容信息；LOAD 重新计算并匹配后才恢复图，不在运行中改变 KV 地址。Qwen3 TP4 的受控非 fused FlashInfer 形状新增 workspace 共享资格，后端文件哈希要求沿用；验证范围见[自动 KV 记录](../experiments/2026-12-05-auto-kv-capacity.md)。

`BlockAllocator.grow` 原子追加页，已分配 slot 不变；KV tensor 地址/逻辑尺寸固定，block0 保留 padding；elastic模式的物理backing按上述合同变化。入场只分配所需页，压力下回收未入选请求并重算历史，已提交 token 不再次采样或推送。

`ParallelConfig.device_memory_budget_mib` / `--device-memory-budget-mib` 在同一elastic路径启用预算驱动接纳，默认0。准备阶段将固定虚拟容量扩大至配置的batch/context需求；workspace节省账目仍单独计算。各rank完成最大prefill准备后，以设备实际占用扣除已驻留KV得到非KV开销，按最紧rank余量及schema的物理组粒度绑定共同KV上限。`PackedFreePages`限制同时存活组数；请求接纳按最大页需求扣除已完成共享整页，超出并发预算的请求留在队列。执行继续使用原有序RPC、COW pin、VMM增量和固定图地址。

预算模式的prefix索引记录物理组、缓存引用与访问年龄；仅当组内全部活页均由可逐出缓存持有，且没有组外后代时才直接整组逐出。按丢失页数与年龄选择可释放slab，不能释放整组时沿用LRU叶回收。

`trim_kv_cache(target_mib=...)`在idle边界回收到目标物理容量并保留其余prefix，无参数仍清空缓存；group0常驻。运行统计包含`admission_deferrals`、`reclaimed_kv_groups`及`memory_budget`。请求预算进入配置/归档身份，运行时绑定的slab额度不持久化；启用需新SAVE。验证见[预算与物理组回收](../experiments/2026-12-06-memory-budget.md)。

已有预算型elastic归档允许用`ParallelConfig.load_device_memory_budget_mib`／`--load-device-memory-budget-mib`在LOAD重新绑定物理额度，默认0继承保存的预算。覆盖字段仅允许LOAD且要求原`device_memory_budget_mib>0`，不进入兼容身份；原SAVE字段、KV虚拟几何和图合同保持。绑定仍按最紧rank的准备后非KV占用、设备总量、32MiB组粒度和保存VA上限取共同容量，不在请求热路径查询或改变地址。24→32GiB在[冷C64](../experiments/2026-12-09-kv-capacity-throughput.md)各一次LOAD吞吐+27.63%、实际峰值增加5.248GiB/卡；这是显式吞吐配置，流式间隔增大。预算是物理KV推导额度，不等同NVML整设备硬上限。

`PrefixCache.match` 至少留最后一个 token 重算 logits，只能 `publish` 已完成 KV。缓存/请求各持引用，LRU 叶节点回收或 clear 只释放对应引用。prefix 元数据不持久化到执行归档，LOAD 后为空。

chunk调度通过`PrefixCache.generation`感知新发布节点，在上一轮GPU完成后为未完成prefill的在途请求重新匹配；`match(after=processed)`仅统计实际跳过的新增token。仅当匹配超过当前进度时，`BlockAllocator.replace`先retain新页再drop旧页，更新请求页表与进度；沿用原COW及物理驻留增量。decode不重新匹配，缓存无新发布时跳过查询。验收见[在途前缀复用](../experiments/2026-12-06-prefix-refresh.md)。

`plan_iteration`在既有prefix刷新后建立当轮待产出内容表：键为processed、已完成整页ID及当前页前缀/待算chunk窗口token；选中的生产者只有在chunk完成会发布KV时登记。相同键消费者暂不分配或COW，下一迭代经原刷新获得已完成KV；不同键继续并行。最后prompt token逐请求独立执行，generated历史重算沿用原路径。生产者使用原protected及serial-worker完成域，表随本轮计划结束丢弃，无新增归档状态。见[去重实现与资格](../experiments/2026-12-06-prefix-dedup.md)。

`attach/retain/drop/copy_on_write` 共用引用计数。COW 将源请求引用变为 copy pin，并分配私有目标页；`PageCopy` 只复制有效前缀，全部 rank 完成后 coordinator 的 `complete_copies` 才释放源 pin。缓存逐出不能提前复用复制中的源页。

`Scheduler.plan_iteration` 返回不可变 `IterationPlan(decode,prefills,copies)`。分配完成后提交；副本在首批执行前复制一次，不捕获进图。decode 优先，prefill 轮转共享 `max_batch + prefill_chunk_size` 预算；单 chunk 不超过 chunk size。先逐出缓存，再回收未入选请求；选中请求受保护到迭代结束。

`PrefillExecutionPlan.batch` 展平 token、RoPE position、write slot 和最终采样行；FlashInfer query/KV indptr 隔离请求，一次 forward 完成投影/attention/MLP/通信。Torch 参考仅 attention 逐请求 SDPA。每迭代一个 `prefill_batch` RPC，通信容量为 `max(bucket, config.prefill_capacity)`，关闭跨请求合批时等于原 `max(bucket, max_batch + prefill_chunk_size)`。

默认流水调度覆盖无采样prefill与fastpath greedy decode。`ParallelConfig.prefill_decode_overlap` / `--prefill-decode-overlap`显式开启不同请求的独立prefill/decode提交：要求TP1或TP4、operator resources、chunked prefill；私有prefill stream、通信signal/buffer、activation及StepResources在Ready前绑定，复用原资源plan，原decode图地址保持不变。COW/VMM更新先于ready event，decode与prefill均完成后原worker围栏才允许下一次修改。同迭代一次RPC，decode ticket沿用原延迟回收，采样prefill正常返回实际结果；开启需新SAVE，默认关闭。[单轮LOAD](../experiments/2026-12-07-prefill-decode-overlap.md)吞吐+3.79%、每卡多174 MiB。

同forward的prefill/decode混合未接入。CPU中的设备token引用只承诺队列依赖，实际读取与释放仍受worker完成event约束。跨 batch 或冷/热前缀可以因 BF16 形状与舍入分叉，需独立数值审计；同配置 SAVE/LOAD 逐位一致不放宽。[多请求验证](../experiments/2026-12-05-prefix-batched-prefill.md)与[TinyLlama 修正](../experiments/2026-12-05-bf16-residual.md)分别记录其版本资格。


## 紧凑权重布局

`ParallelConfig.weight_packing` / `--weight-packing` 在meta模型阶段用 `WeightLayout` 声明唯一 `weights.storage` 和256-byte对齐参数视图；不同参数不重叠，tied权重复用原别名关系。原checkpoint loader直接写最终视图。`weight_layout`版本1持久化shape/dtype/offset及plan，进入execution digest；图销毁后解除根存储租约，计账按真实storage去重。开启要求新SAVE，关闭时配置身份不增加字段；执行热路径不查询schema。

默认关闭；CPU及Qwen3-32B TP4/C64新SAVE/两LOAD通过，单轮实际少224 MiB/卡、吞吐+1.74%。配置资格与单轮边界见[对照](../experiments/2026-12-07-weight-layout-load.md)。

`ParallelConfig.overlap_weight_loading` / `--overlap-weight-loading`在non-fused TP4 fastpath SAVE/LOAD中复用`WeightPipeline`：先分配最终模型存储，CPU线程填充两个64 MiB pinned host槽，主线程继续资源准备并消费分片；DMA event完成才复用槽。全部权重就绪、staging释放后进入原GraphManager物化；不改变权重地址或允许提前推理。开启进入原归档身份、需新SAVE，默认关闭；原fused InitPlan保持原样。[103 CPU与GPU验证](../experiments/2026-12-07-weight-load-overlap.md)通过，单轮LOAD启动少0.445s，吞吐/显存持平。

## Worker 准备流水（2026-12-07）

`ParallelConfig.worker_prepare_overlap` / `--worker-prepare-overlap`默认关闭，要求TP1或TP4/operator_resources/chunked SAVE/LOAD并进入归档身份。`StepResources.prepare_decode/prepare_prefill`只改host包，复用前等H2D event；设备上传仍在drain后，提前准备的decode强制追踪DMA。`WorkerPreparation`在独立stream轮换prefill attention整数/元数据状态，执行stream等待ready event；经安装后端hash及H20资格检查后共享原浮点scratch。decode图attention计划、VMM/COW、模型执行和结果完成边界不提前；这些执行态不持久化CUDA handle，Ready前重建。单轮GPU资格与限制见[实验记录](../experiments/2026-12-07-worker-preparation.md)。

## 整段 prefill 图（2026-12-07）

`ParallelConfig.prefill_graphs` / `--prefill-graphs`要求已有worker准备流水、prefill/decode独立并发及chunk≥max(128,max_batch)，默认关闭，进入原归档身份。`PrefillGraphs`为单请求chunk行、双请求chunk+max_batch行的非采样批次各建立两个固定FA3 wrapper；规划布局、设备元数据、私有通信与activation地址纳入原ExecutionResources。开启时提前创建prefill资源，再由GraphManager统一warmup/capture或build/handover；LOAD不capture，其他形状和采样保持原eager路径。

`WorkerPreparation`选择对应形状的下一槽，提前更新计划；`PrefillExecutionPlan.batch`等待ready并上传原输入包，再重放整图。prefill单独图池，decode保留原池；两者共享权重和受调度保护的KV，但不共用临时执行区。资源关闭前先销毁prefill图、解除原资源及私有arena/step图租约。短query自动FA2形状不纳入本轮图路径；实测资格与边界见[记录](../experiments/2026-12-07-prefill-graphs.md)。


## 页尾 prefill 图（2026-12-07）

`ParallelConfig.prefill_tail_graphs` / `--prefill-tail-graphs`默认关闭，要求`prefill_graphs`和page≤64，开启进入归档身份、需新SAVE。在原`PrefillGraphs`添加page×1/2/4/5形状（受batch和输入容量限制），各双槽；准备检查原auto后端与固定计划布局，选择时排除跨FA2/FA3边界和采样输入。原资源合同记录新增形状及计划，原GraphManager统一恢复，输入不补齐。四种page16形状已通过所选模型的完整输出验证，结果及边界见[记录](../experiments/2026-12-07-prefill-tail-graphs.md)。


## Prefill QKV 准备融合（2026-12-07）

`ParallelConfig.prefill_qkv_fusion` / `--prefill-qkv-fusion`默认关闭，要求非decode_fusion的BF16 operator_resources；模型绑定限制Qwen3、head_dim128及未缩放RoPE。`PackedAttention.prefill_chunk`在paged attention入口使用预绑定函数，直接读取packed QKV、生成独立query并按真实token stride写K/V；norm→RoPE保留BF16边界。无paged attention与decode保持原实现。配置及`prefill_qkv_prepare`合同进入原归档身份，需要新SAVE，原GraphManager/资源生命周期不分叉。所选模型验证、少量中间舍入差异及范围见[记录](../experiments/2026-12-07-prefill-qkv-fusion.md)。


## 非采样 prefill 末层裁剪（2026-12-07）

`ParallelConfig.prefill_kv_only` / `--prefill-kv-only`默认关闭，要求`prefill_qkv_fusion`及新SAVE。`prefill_batch`仅在采样行为空且有attention时启用末层提前结束；`ResidualBackbone`在末层input norm后执行原packed QKV GEMM和KV-only准备，不再执行末层attention/输出投影/MLP及最终norm。原准备kernel保持K/V公式与token stride，仅不启动Q head。混合采样、decode及单chunk诊断保持完整执行；退出边界加入原prefill准备合同，SAVE/LOAD路径保持。验证及启动回退见[记录](../experiments/2026-12-07-prefill-kv-only.md)。


## 跨请求合批与流水联合调度（2026-12-07）

`ParallelConfig.coalesce_prefill` / `--coalesce-prefill`默认关闭，要求`prefill_graphs`及其准备/并发依赖，开启进入归档身份、需新SAVE。`prefill_capacity=max(max_batch+chunk,min(4,max_batch)*chunk)`统一输入、activation与通信容量；原PrefillGraphs增加2/3/4个完整chunk形状双槽，按seed页表扩展capture诊断映射。LOAD恢复原归档资源，运行不capture。

`Scheduler.plan_iteration(coalesce_tokens=...)`只在不存在ready decode（包括DeviceToken）时扩大总token预算；每请求chunk大小、公平轮转与原prefix/COW/保护逻辑保持，不等待新请求凑批。有decode恢复原`max_batch+chunk`预算，保持decode优先、独立prefill/decode联合提交及原完成event。graph报告新增按形状重放计数。吞吐与等待资格见[实验](../experiments/2026-12-07-prefill-coalescing.md)。


## 采样 prefill 首 token 直连（2026-12-07）

`ParallelConfig.prefill_token_relay` / `--prefill-token-relay`默认关闭，要求greedy fastpath和chunked prefill；运行时策略不进入归档身份，无新增图或设备buffer。Worker对含采样prefill提前回执，`TokenRelay.capture_rows`把输出写入原双槽，联合命令按decode行数偏移追加prefill样本。总样本数受原max_batch限制。

`Scheduler.submit_prefill`把最终prompt位置登记为待完成采样，复用`submit_decode/resolve_decode`及DeviceToken代次管理；联合命令合并同一待完成计划。下一decode可直接消费首token设备值，EOS和最大长度在真实完成时处理，已接收的EOS后继不发布结果。worker完成event、VMM/COW、槽位复用和关闭协议保持原样。含预热的`prefill_sample_submissions`统计新增采样异步批次。验证与计时边界见[实验](../experiments/2026-12-07-prefill-token-relay.md)。
