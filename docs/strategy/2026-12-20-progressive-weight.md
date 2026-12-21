# 渐进式权重加载与首请求预填充

2026-12-20 · `progressive-weight` · 基于 `941c46e` · 设计与历史数据复核

**建议把首请求的预填充推进到权重传输期间。** 以连续层组为单位，后续权重继续写入最终地址，已到齐的前层在现有预填充流上计算。首轮在保留图重载时验证，随后把相同机制用于新进程 LOAD。主指标是从触发 LOAD 到交付首个正确 token 的时间，同时看 Ready 和首条 32 token 完成时间。

## 启动窗口在哪里

在 h20 复核了两组历史记录。取同机单调钟，每个依赖按四个 rank 最晚时刻统计。

| Qwen3-32B BF16 TP4 | 观测 | 设计含义 |
| --- | --- | --- |
| [新进程](../experiments/2026-12-18-package-layout.md) | 最晚首笔 H2D 提交 3.112 s，预填充通信准备 4.159 s，预填充图绑定 4.349 s，DMA 完成 4.458 s | 通信准备至 DMA 完成相隔约 298 ms。实际还要扣掉初始化、资源隔离和调度成本。 |
| 同一次新进程 | 权重任务结束 4.477 s，图恢复提交 4.577 s，交接 4.777 s，Ready 4.843 s，首 token 4.931 s | 图交接比 DMA 晚约 319 ms。只移动图交接后的 `finish_transfer()` 无法提前计算。该轮首请求在 Ready 后约 1.75 ms 才提交。 |
| [保留图重载](../experiments/2026-12-15-native-bootstrap.md) | 相对 Ready，最晚首笔 H2D 提交 −1209.0 ms，DMA 完成 −26.6 ms，权重任务结束 −3.3 ms，首 token +26.0 ms | 图、通信和算子已准备，适合直接验证边传边算。原短请求从 Ready 到首 token 只有约 26 ms，传输窗口不能等同于可节省时间。 |

原始证据在 h20 的 `experiments/runs/`。新进程用 `structure-20261218/tp-new` 的 `clock.json.start`，重载用 `native-bootstrap-20261215/N_cycle2/resume` 的 `marks.json.ready` 作相对零点。读取 `engine.json → rank_startup` 下的 `stages.weight_pipeline`、`stages` 和 `graph_materialize`，以 `first.json` 核对请求时刻。两组各自分析。

## SAVE 生成层组依赖

逐 rank 读取 `service-20261217/archive-p17a` 和 `resident-20261215/archive` 的 `execution-image.json` 与 `weight-transfer.bin`。从 [执行镜像](../../ember/execution/image.py) 中取实际操作数，按 [传输计划](../../ember/weights/weight_transfer.py) 合并后的完整写入计算。两份归档各四个 rank 的结果相同。

| 依赖已覆盖至 | 词嵌入 | 第 1 层 | 第 8 层 | 第 32 层 | 第 56 层 | 第 64 层及最终归一化 | 输出头 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 累计 H2D 序号，从 1 开始 | 6 | 10 | 35 | 123 | 210 | 239 | 245 |

优先保留既有权重布局、双缓冲和 245 次合并传输。首版选 **8、56、64 层** 三个边界，先让少量层尽早执行，再用一次大段计算覆盖尾部传输，最后把输出头传输与末层计算重叠。序号只描述写入顺序，实际层组完成时间需要埋点。

1. [SAVE](../../ember/weights/weight_transfer.py) 将每次非零 `copy_bytes` 还原为区间 `[dst + bytes − copy_bytes, dst + bytes)`，每次补零也算一次写入。按视图的字节范围验证完整覆盖，处理跨块、融合权重、共享别名和填充。任一操作数的依赖是覆盖它的最后一次写入。
2. 由执行次序做前缀最大值，加入词嵌入、首层 norm、最终 norm 和输出头。合并相同依赖的相邻边界。层组切点全组一致，写入序号按 rank 保存。通过 [StartupPlan](../../ember/execution/startup.py) 和 GroupPlan 的可选版本化字段绑定镜像、传输摘要及组表，沿用现有完整性验证。旧归档保持原行为。
3. 新 SAVE 在保存同一组表后可分别走开关两侧。LOAD 按选中能力直接绑定实际地址和流，在启动回执记录命中原因、切点及写入序号。关闭时不创建事件，不额外加载实现。

## LOAD 如何执行一个真实请求

### 1. 先把请求送到启动中的引擎

在 [ResidentRuntime.load](../../ember/engine/resident.py) 和 [DistributedEngine](../../ember/engine/coordinator.py) 增加可选 `initial_request`，保留已有返回类型，首请求沿用 Future 和流式 sink。调用方在触发 LOAD 时交付文本、到达时刻和生成参数。原来的 `submit_*` 继续要求 Ready。没有等待中的请求时保持原路径。

- 只在选中时进入两阶段握手。Worker 先按原顺序启动传输，完成固定地址接管、scratch 恢复、KV 第 0 组映射和清零后发送内部 `prefill_bound`。附带现有 KV 容量、驻留布局、预算快照与代次。协调器同时准备 tokenizer 和请求。
- 把原有调度器初始化抽成共享函数，依据全组一致的早期回执初始化一次。沿用预算、页分配、`plan_iteration` 和原有 ticket。首版只选择单条贪心、单个采样 chunk、所分页全部落在已映射组内的请求。以实际页号判定，保留 padding 页。若不满足，协调器统一下发跳过指令，请求留给正常队列，禁止重复入队。
- 协调器向所有 rank 下发相同的代次、请求 ID、ChunkPlan、块表和层组编号。发出前校验所有 rank 能执行同一序列。正式回执复核预算和代次，复用同一调度器及页引用。早期回执仅用于这一条请求，外部健康检查仍等待原全组 `commit_ready`。
- 预算快照前完成常驻缓冲绑定，记录临时峰值。资格检查应在调度器变更前完成，若试规划后发现页组不合适，保留原计划在 Ready 后执行。若最终容量无法覆盖已分配页，整组启动失败并释放引用。

### 2. 让传输流按组发布数据依赖

在 [bootstrap.inc](../../runtime/weight_transfer/bootstrap.inc) 的每次 Load 生命周期内管理少量独立事件。在 [transfer.cpp](../../runtime/weight_transfer/transfer.cpp) 已提交对应合并拷贝或补零后，对同一传输流调用 `cudaEventRecord`，成功后才发布已记录的组号。保留原 ABI，新增带组表的入口及等待接口，由 [NativeLoad](../../ember/weights/native_load.py) 绑定。

- 消费者先等待生产者确认事件已记录，再在私有预填充流执行 `cudaStreamWaitEvent`。未记录的事件代表空工作集，提前等待会放过未写完的权重。见 [CUDA Event](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html) 与 [Stream API](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html)。
- 首版在每个切点用已有 CPU 通信组汇总各 rank 的记录成功或失败，防止某卡尚未派发就让其他卡进入 TP 通信。设备完成依赖由本卡事件保证。记录跨卡等待和通信耗时，禁止逐层全设备同步。任一卡失败唤醒等待者，超时由协调器终止整组，禁止单卡自行跳过。
- 最终输出头可直接沿用全量传输完成检查。第 64 层及最终 norm 已提交后，主机调用原 `finish_transfer()`，GPU 同时推进已提交的末段。事件句柄归本次激活所有，所有 wait 提交后才能销毁。退出、取消及卸载先排空参与流，再释放映射。

### 3. 在原计算循环内分段

[采样 chunk](../../ember/execution/prefill_shapes.py) 本来就走图外前向。复用 [PrefillExecutionPlan](../../ember/execution/prefill.py)、[私有流及通信区](../../ember/execution/prefill_overlap.py) 和 [Stack._run](../../ember/execution/image_ops.py)。将块循环提取为共享的区间执行函数，常规路径一次执行全区间，启动路径只在组间等待。保留绝对层号及原计算顺序。

```text
传输流    写入 1..35    → 36..210      → 211..239    → 240..245
预填充流  等 35 → 嵌入与层 1..8 → 等 210 → 层 9..56 → 等 239 → 层 57..64 与最终 norm
主机      准备一次页表和 attention 计划 → 提交各段 → 收尾传输 → 全组 Ready → 原投影与接力
```

跨段仅保留 `value`、`residual`、原输入、位置、写槽及 attention 计划的有效引用。私有激活缓冲、借用的规约输出和通信域在整条预填充完成前独占。每层只写该层 KV，禁止段间复用其槽。最终按原 [设备 token 接力](../../ember/scheduling/scheduler.py) 处理首个样本，协调器只提交一次进度。部分层结果对前缀缓存、其他请求和 decode 不可见。取消时各 rank 保持相同通信序列，丢弃结果并回收页。

## 分两步实施

**第一步，保留图重载。** 在 [ResidentBinding.reload](../../ember/distributed/resident_worker.py) 恢复资源后、原 `pipeline.finish_transfer()` 前插入首请求执行。由 [WorkerRuntime](../../ember/distributed/worker_runtime.py) 提供现有 prefill 和准备对象，将 [dispatch](../../ember/distributed/dispatch.py) 创建的 token relay 提前到该代次并交还原服务循环。显式建立 KV 清零流到私有流的依赖。检查工作区、通信计数器和历史请求状态。保持统一 Ready、完整权重校验和原 decode 图。

首版将预填充算到最终归一化，在私有流上将最后一行隐藏状态复制到独占的单行槽，记录完成事件。在权重和全组提交条件通过后，用原服务循环的首条命令等待该事件并完成投影和接力，避免 Ready 等待采样或首样本越过 Ready。将 `prefill_ticket` 交给原 `submit_prefill` 逻辑，保留 `_pending_decode`，禁止再次执行同一 chunk。Ready 前若仍有 GPU 工作，保留原排空要求并单列等待时间。首 token 计到客户端实际收到，不能以隐藏状态或设备采样完成代替。

**第二步，新进程 LOAD。** 先测 `_create_prefill()` 返回和首个可安全执行时刻。候选位置在私有通信、工作区和执行镜像绑定之后、预填充图及 decode 图全部交接之前。首要障碍是 [InitPlan.reset](../../ember/execution/execution_backend.py) 会清空 KV，[预热](../../ember/execution/prefill_prime.py) 会写暂存区，Foundry 还需按 SAVE 顺序恢复地址。将本次 KV 初始化前移且只做一次，提前绑定需要的 AOT 算子，确认私有缓冲与后续恢复、预热无写冲突。复核分配游标和全部资源地址。先用该边界实测剩余传输时间，再决定是否推进并发提交。若实际可算时间已晚于 DMA，停止该配置的渐进加载，单列请求与图恢复重叠的机会。

## 最小实验与取舍

假设为同一份 SAVE 下，层组就绪后提前执行能让首 token 和首条 32 token 提前，且不会拖慢权重传输或后续服务。第一步仅测 h20 H20 4–7、Qwen3-32B BF16 TP4、保留图重载、热页缓存、32008 MiB 规划预算、原生传输、完整累计优化。

1. **CPU 与正确性。** 测跨组拷贝、别名、缺失写入、补零、迟到 rank、传输失败和代次隔离。GPU 先对照同一提示的各切点残差、有效 KV、首样本和完整输出，确认零 LOAD 捕获、无重复预填充、无提前发布。注入延迟只用于正确性。
2. **同归档 LOAD 对照。** 两组在触发重载时收到相同文本，沿用相同分词、调度、页表和接力。A 在完整权重就绪后执行同一请求，B 按组执行。只切换层组等待策略。每组一次，首条选单个采样 chunk，生成 32 token，随后按 [C64](../experiments/2026-12-18-package-layout.md) 补齐 5 条短请求并跑 128 条长请求，取中间 65536 个输出 token。
3. **判定。** 在 h20 同机记录触发到 Ready、首 token、首条完成的墙钟，分卡记录首笔 H2D、各组写完和首末算子、全量 DMA、跨卡等待与图交接。用 CUDA event 校验前层计算和后续 DMA 的实际重叠。记录请求显存峰值、空闲驻留、有效并发、抢占、稳态吞吐、输出一致性、版本和归档指纹。若首 token 未提前，先查传输争用、组间等待或 Ready 阻塞。若确认吞吐回退则修复或撤回。新进程独立对照，另计 SAVE 与预恢复成本。

**相关工作与边界。** [PipeSwitch](https://www.usenix.org/conference/osdi20/presentation/bai) 已提出模型分组传输与 GPU 计算流水化。Ember 要验证的是持久化执行镜像能否直接提供组依赖，并在 TP、弹性 KV 和全组 Ready 约束下交付更早的正确输出。首版按连续层、已知权重读集、原生有序传输和独立预填充资源选择能力。TP1、其他 TP 和独立副本可复用规划逻辑，DP 汇集需等对端写入，EP 需覆盖全部可能路由的本地专家，在线 LoRA 需完成权重更新。长提示跨 chunk 还需验证各层历史 KV 和激活保存成本。这些组合暂不启用。本文为设计，历史时序和归档分析不能证明新增性能收益。
