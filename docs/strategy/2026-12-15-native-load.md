# Native LOAD 实现计划

2026-12-15 · 设计阶段 · [启动契约](../team/interfaces.md#启动计划) · [已有工作](2026-12-14-startup-related-work.md) · [权重传输实验](../experiments/2026-12-15-weight-transfer-plan.md)

**先让权重恢复只依赖归档和最终存储，再让模型接管这块存储。** 首版在同一个 GPU worker 内复用现有 PyTorch 分配器、Foundry v4 和 C++ 传输器。研究问题是 SAVE 提供的布局能否消除 LOAD 上“先绑定全部参数，才能启动传输”的依赖，并让图准备和首条正确结果一起提前。

## 一、从 5.5 秒倒推

复核 h20 的 `weight-transfer-20261215`，基于 `a316e8972228` 加实验改动 `0d81deea538d`，归档 `8d8d2a7f2268`。以下是两次开启传输计划的历史 LOAD，从新进程启动前计时，阶段取最后完成的 rank。[逐 rank 记录](../../experiments/results/weight-transfer-20261215/analysis.json)

| 组别 | 权重到齐 | 图交接 | Ready | 首 token | 正确完成 32 token |
| --- | ---: | ---: | ---: | ---: | ---: |
| plan_gc | 4.997 s | 5.117 s | 5.193 s | 5.238 s | 5.478 s |
| plan_gc_r | 5.032 s | 5.142 s | 5.220 s | 5.265 s | 5.505 s |

**权重比图交接早 110–119 ms 到齐。** 以首条完成 5 秒为探索目标，沿用实测 361–363 ms 收尾和请求成本，两条路径都需在约 4.64 秒前完成。权重需提前约 359–395 ms，图交接需提前约 478–505 ms。优先消除两条路径分开前的准备工作。

- [worker](../../ember/distributed/worker.py) 已经在 CUDA 初始化期间创建 meta 模型。当前串行依赖位于 [allocate_dense_tp](../../ember/models/dense_tp.py) 的存储与视图绑定、buffer 创建及 `on_storage(model)`。两组八份 rank 记录中，存储阶段为 39–43 ms，回调为 106–113 ms，归档和 Runtime 校验另占约 38 ms。
- 四份 `rank_*/ember.json` 各有 515 个权重视图。逐项用保存地址减视图偏移，每个 rank 都得到唯一根地址，距本次 Foundry 区域基址 100 MiB，根大小 16,382,076,928 B。按归档核对这一关系，保留前置分配顺序。
- [图交接](../../ember/graphs/graph_manager.py)窗口内，图外算子准备 `prime_eager` 为 248–284 ms，随后等待及交接为 3–42 ms。前者与异步构图重叠。后续用独立时间戳判断哪一侧更晚。原始字段见 h20 的 `experiments/runs/weight-transfer-20261215/{plan_gc,plan_gc_r}/engine.json`。

## 二、V1 的数据与所有权

| 现有对象 | LOAD 如何消费 |
| --- | --- |
| [GroupPlan](../../ember/execution/planning.py) 和 [StartupPlan](../../ember/execution/startup.py) | 读取每 rank 的权重传输摘要，按紧凑布局、InitPlan、原生直读、库入口和副本传输方式决定是否适用，记录选择理由。 |
| [RankArchive](../../ember/graphs/persistence.py) | 一次校验，同一快照。提前读取 `execution_resources.contracts.weight_layout` 的根、视图、别名和计划，以 `resources` 核验目标地址。保留 GraphManager 最终消费及文件变更检查。 |
| [weight-transfer.bin](../../ember/weights/weight_transfer.py) | 沿用现有头部和相对偏移指令。主机绑定源文件、分片与槽容量，设备侧仅补入最终根地址、有效字节数和本进程的 stream。 |
| [WeightLayout](../../ember/weights/weight_layout.py) 和 [BoundResourceSet](../../ember/resources/resource_runtime.py) | 同一个对象先持有根，再绑定参数视图并交给模型。传输器借用根，执行资源继续按根计账，图销毁并解除租约后释放。 |

首版沿用现有 SAVE。归档保存静态布局，LOAD 重建文件描述符、CUDA 上下文、通信句柄与物理映射。沿用现有 `address`、`content`、`backend`、`group` 就绪条件。恢复图可用地址，首次读取权重须等传输完成，全组保持原 Ready 条件。

## 三、按依赖顺序实现

### 1. 固定对照，补齐时间线

扩展[现有驱动](../../experiments/weight_transfer_plan.py)与[复算脚本](../../experiments/weight_transfer_report.py)。在 h20 统一用单调时钟记录设备就绪、归档验证、文件就绪、根分配前后游标、参数绑定起止、首个真实文件读取、首笔 H2D 提交、最后 DMA 完成、通信就绪、图提交、图外准备结束、交接和请求完成。现有 `reader_start_monotonic` 发生在预绑定前。首笔提交在 [transfer.cpp](../../runtime/weight_transfer/transfer.cpp) 的实际拷贝点采集，完成时间沿用传输流末次同步。诊断字段保持原生库 ABI 兼容，正式组使用同一构建。

### 2. 将主机准备移入 CUDA 初始化窗口

拆分 [IndexedWeights.bind_plan](../../ember/weights/weight_index.py) 和 [prepare_plan](../../ember/weights/native_weights.py)。主机阶段一次完成摘要、rank、分片、槽容量、布局及源清单核对，打开文件并保存读取表。复用 `RankArchive.verify`，在加载 CUDA 二进制前确认文件未变。主线程仍在当前设备和 Foundry 区域就绪后申请锁页槽与设备存储。先保留原参数回调，量出纯主机前移的贡献。

### 3. 让传输从最终根存储启动

1. 将 WeightLayout 拆成归档布局解析、根分配、视图绑定。沿用原 worker 主线程的 Gloo、`prepare_foundry`、`collective.bind_group` 和原分配顺序，在原权重分配位置仅绑定一次 `weights.storage`。核验大小、对齐、恢复地址和范围。
2. [WeightPipeline](../../ember/weights/weight_pipeline.py) 增加接收已验证布局和根存储的构造方式。复用现有两块 64 MiB 锁页槽、传输线程、独立 stream 与 `ember_transfer_planned`，传输启动无需遍历 `model.named_parameters()`。记录传输提交与参数绑定的实际先后。
3. [模型适配器](../../ember/models/adapter.py) 传入该布局。由 meta 参数建立同一根上的视图，核对名字、形状、dtype、连续性、偏移和 tied 参数身份。继续创建原 buffer、准备 RoPE 和算子。保留图资源摘要与固定地址校验，所有路径共用同一个传输完成点。
4. 建模、通信或恢复失败时，先结束在途传输，回收文件和主机槽，按图租约释放根。已选计划出现不匹配时拒绝启动。旧归档缺能力在选择阶段沿用原路径。

### 4. 用最新时间线选择下一项

| 观测 | 接下来的工作 |
| --- | --- |
| 图交接仍最晚 | 先拆分通信分配、跨 rank 建连、prefill 规划与图外首次调用。选墙钟上最晚且可消除的一项。优先验证由 SAVE 固化通信布局或算子静态需求、LOAD 只绑定当前 peer 和运行句柄的方案。 |
| 权重成为最晚路径 | 先区分主机填槽和设备等待。若根分配过晚，研究 Foundry 提供的地址区间和所有权交接。用新 SAVE 记录合法分配顺序、根偏移、分配前后游标，原生层按合同映射，PyTorch 零拷贝接管。 |
| 两者都提前，首条完成不变 | 检查全组等待、Ready 收尾和第一条实际请求，定位成本转移。 |

### 5. 从同一分配器的原型走向独立原生恢复

前四步构成 V1a，验证传输与参数对象解耦。若时间线证实存储建立时机仍限制首条结果，再做 V1b，验证 Native Runtime 能在完整模型建立前独立恢复权重。

- **SAVE 编译分配顺序。** 在现有权重合同中记录根的分配方式、相对区域偏移、对齐、有效范围、前后游标和视图摘要。追踪根之前的实际分配，区分必要前置对象与可后移对象。若需要调整顺序，在 SAVE 和 LOAD 成对调整并重新捕获，建立新的对照归档。
- **LOAD 建立唯一所有者。** 在同一 worker 进程中，保持 Foundry hook 和当前设备主上下文。由 Runtime 在已验证的区域上取得根存储租约，复用原生传输器。框架通过现有资源 provider 接收同一块存储的外部张量视图，统一计账，最后一个图租约和在途使用均结束后由原生所有者释放。若早于 Gloo 建组，显式用 worker 的 rank 和组宽创建绑定域，建组后核对，避免 [workspace_scope](../../ember/resources/resource_runtime.py) 在未建组时采用单卡身份。
- **验证独立性。** 在单独的正确性检查中延迟创建模型，让原生层先完成根绑定和首笔传输，再接入模型并验证输出。正式计时移除延迟。若更改布局，先在新归档上复现同顺序的框架分配对照，再只切换原生接管，单列布局变化成本。

后续把已经证明有用的操作写入现有 [资源合同](../../ember/resources/resource_schema.py)。SAVE 确定约束和合法顺序，LOAD 按短序列执行。以通信与图外算子为下一批对象。等首次执行所需的所有输入、KV、peer 和同步状态都能从合同恢复，再评估独立 Decode。

## 四、怎样区分机制收益

先做 CPU 测试，覆盖归档往返、布局等价、别名、补零、交错、范围、文件变化与取消清理。用无模型输入的传输测试证明不再依赖参数对象。GPU 先确认地址、游标、实际传输字节和输出，再计性能。下面各组在同一实现和归档上顺序运行，每组一次。

| 组 | 相对上一组唯一变化 | 回答的问题 |
| --- | --- | --- |
| A | 当前完整累计 LOAD，保留合并传输和提前 GC | 当前基线是多少？ |
| B | 仅提前归档和文件准备 | 通用主机并行省了多少？ |
| C | 直接消费已保存的根和视图布局，仍在参数绑定后发起传输 | 消除在线布局推导省了多少？ |
| D | 只把传输触发点移到根就绪 | 解除参数对象依赖是否让首条结果提前？ |

**关键比较为 D 对 C。** 另外报告 D 对 A 的累计差值。先验证 D 能在参数视图尚未完成时提交真实 H2D，再看图交接、权重到齐和首条正确结果是否前移。若只缩短局部阶段，记录机制可行性并依据上表调整。确认稳态回退则修复或撤回。

- 固定 Qwen3-32B BF16、H20 TP4、热页缓存、新进程、同卡组与 CPU 亲和性。沿用实测 `load_device_memory_budget_mib=32008`，核对 449 组 KV。保留十桶 Decode、22 张 prefill 图、双 InitPlan、资源直绑、AOT、图外准备、混合前向、动态 prefill 及现有通信和权重优化。
- 首条 32 token 加四条短请求，随后 128 条 2048→1024、C64，取中间 65,536 个输出 token。核对 133 条 token 和文本、零在线捕获、零纯 Decode 回退，记录 Ready、首 token、首条完成、有效并发、抢占、稳态 token/s 及启动和请求显存峰值。保留同机计时、版本、未提交差异、Runtime、传输库、归档摘要和实际开关。
- 实验前用 gpu-scheduler 确认有效分配与实时进程，优先 GPU 4–7。测量期间冻结 h20 主工作区，结束清理作业并释放本任务 claim，保留 reserve。条件异常或下降时先定位，再按需反序验证。新 SAVE 的耗时、空间和临时显存单列。

**范围。** V1a 验证同进程、同分配器下的权重恢复解耦，保留 Python、PyTorch、现有图恢复、通信、Prefill 和 Mixed Forward。5 秒仅为目标。TP2 和其他紧凑单根路径共用选择规则，按实际受影响配置分别验收。DP 条带汇集和非紧凑 EP 继续原路径。完整原生执行、增量服务和跨 rank 模板留在本轮之外。本文为计划，尚未实现或进行新 GPU 测量。
