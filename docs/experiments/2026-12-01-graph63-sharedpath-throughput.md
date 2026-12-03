# Graph 63 同二进制、同服务入口吞吐归因

日期：2026-12-01。状态：h20 GPU 4–7 固定配置补充实验完成，四 rank 输出通过。

## 结果与归因

三组都使用相同 SGLang commit `b8eab207d843333be3a5a6739678dd59fe47e89a`、Foundry `ops.so` SHA256 `ad71dcf0815436e4ea2181135b1f1c3939173eb50b77f4770095eecf8d368148` 和 `Graph63SharedPathBridge.execute()` SHA256 `a3862d2587ed2fcab37e1c13fa91b834812a96e825588d53bd088e5d7e3e72c4`。请求准备、输出处理、同机 benchmark 代码一致；底层图对象使用各自的最薄 replay 适配器。各组预热一次，四次测量中的前三次计服务吞吐，第四次触发 CUDA event 汇总同步，不计入吞吐对照。每次完整 32 token，Custom AllReduce capture 与当前图的 token ID 逐项相同；四 rank profile 均写满 140 次 replay。以下 CPU/CUDA 数是每 rank 第 32–124 次 replay 中位数，再取四 rank 最大值，不把 TP rank 时间求和。

| 图来源与通信 | 图 63 节点 | 三次服务中位 token/s | CPU `load_batch` | CPU replay enqueue | CUDA event replay |
| --- | ---: | ---: | ---: | ---: | ---: |
| 当前 rank 模板图，Custom AllReduce push | 1,095 | **116.665** | 0.441 ms | 0.075 ms | **7.293 ms** |
| 64-bucket 完整 capture，Torch symmetric memory | 1,353 | 102.659 | 0.453 ms | 0.094 ms | 8.171 ms |
| 64-bucket 完整 capture，Custom AllReduce push | 1,095 | **116.216** | 0.443 ms | 0.091 ms | **7.297 ms** |

普通 capture 与当前图同二进制、同服务入口，仍相差约 13.64%，但**不是同一执行图**：普通 capture 的四 rank 每图均有 1 个 event、1,094 个 kernel 和 **258 个 10 KiB device-to-device memcpy**；当前图没有这些 memcpy。其通信 kernel 是 `CUDASymmetricMemoryOps` 的 `multimem_all_reduce_kernel`，当前图使用 SGLang `all_reduce_1shot_push_kernel`。Foundry pin 源码（本地材料，未纳入 Git：`experiments/results/h20-2026-12-01-graph63-sharedpath-64/pins-overlay-fast.py`）在普通模式禁用 Custom AllReduce 并选择 Torch symmetric memory，故同 `ops.so` 不等于同通信路径。CUDA event 差约 0.878 ms/token，和同机 token 间隔差接近；CPU `load_batch` 基本相同。因此最初的 13.67% **不能归因于跨 rank 模板重建**。

把完整 capture 切到相同 Custom AllReduce push 后，四 rank 图 63 均变为 **1,095 节点、1,094 边、1,094 kernel、1 event、0 memcpy**，129 个 push kernel 均存在。与当前图使用的[代表 rank 原始 JSON](../../experiments/results/h20-2026-11-30-s1-single-bucket-oracle/graph_63_FULL_t1_r1_UX_pcN.json)相比，四 rank 的 `topology_key`、逐节点类型和 kernel 符号序列全部一致；这检查结构与函数名，不等于比较逐字节参数或每个地址。当前图对同结构 capture 的服务吞吐比为 **1.00386**，GPU replay 仅差 **0.004 ms**，属于本次固定负载下近似持平；CPU enqueue 仍有约 0.016 ms 的适配器差异。**没有观察到模板重建本身带来的实质稳态收益。**

这组证据支持的 co-design 收益是恢复 Custom AllReduce push，绕开普通 Foundry pin 的 Torch symmetric memory 与附加 memcpy；它是通信路径收益，不能再重复记作跨 rank 模板收益。当前图仍有免目标 rank 完整 capture 的架构价值，但启动约 52.0 s；同通信的 64-bucket 完整 capture 约 47.0 s，该覆盖范围的单次启动也尚无净收益。只测固定 Qwen3-32B BF16 TP4、batch 1、单 prompt，更多输入与 batch 未证明。

本地 compact 原始记录（本地材料，未纳入 Git：`experiments/results/h20-2026-12-01-graph63-sharedpath-64`）包含三组 summary/server log、四 rank CPU/CUDA profile、普通通信对照（本地材料，未纳入 Git：`experiments/results/h20-2026-12-01-graph63-sharedpath-64/comparison-symm.json`）、同通信对照（本地材料，未纳入 Git：`experiments/results/h20-2026-12-01-graph63-sharedpath-64/comparison-customar.json`）和四 rank graph 63 JSON。完整 64 图 SAVE 归档约 876 MB 留在服务器 `/home/kanascale/Ember/experiments/runs/graph63-current-native-20261201/results/sharedpath64-20261201-1810`，未复制到本地。早期两次 capture 失败分别是隔离包遮住 `experiments.foundry_tp4_pull_probe` 和误开不完整的 TP4 观察标志；随后普通通信 capture 成功，最终同通信 capture 成功。失败日志保留，未计入性能。

最终 claim `c_f1838e7f56e54358b6e5dc8bad2ea7d0` 和前面各阶段 claim 均在作业结束后释放。18:24 北京时间监控 GPU 4–7 无本任务进程，用户预约 `r_c4a1e3e6337945ebb07037e638a1f699` 仍有效至 19:00。为此实验临时修改的服务器 SGLang `model_runner.py`、隔离 probe、runner 和包入口均由事先核 hash 的备份恢复，原始档案和新实验脚本保留。

## 假设与控制

先前 116.35 对 102.35 token/s 的差异混入了 `ops.so` 和服务入口差异，不能归给模板重构。本实验用同一个 SGLang fork、同一个 Foundry `ops.so`（目标 SHA256 `ad71dcf0815436e4ea2181135b1f1c3939173eb50b77f4770095eecf8d368148`）、同一个 `Graph63SharedPathBridge.execute()`、同一 batch 1 请求输入和输出处理；唯一主要变量是图的来源：普通完整 capture 或各 rank 当前参数生产的 native 图。两种图对象的底层 replay API 不同，分别以最薄适配器调用。当前图仍只在隔离 disposable worker 中跳过重复全图检查，不作为生产安全方案。

Qwen3-32B BF16 TP4、固定 32-token greedy prompt，同机预热一次、测四次。前三次用于服务吞吐；桥在后续 replay 达到 140 次时同步 CUDA events 并写每 rank 的逐 replay CPU `load_batch`、CPU replay enqueue 和 CUDA event graph 执行时间，此同步只可能影响第四次测量，不计入前三次。服务器单调时钟记录端到端；CUDA event 只围住图 replay 调用，不含请求准备和输出处理。捕获路径只创建 batch 1，当前图的静态准备仍保留 1..64 bucket 配置、但只建 graph 63，启动覆盖范围不同，不比较启动净收益。

先验收两组各四 rank 的真实 graph replay、完整 32 token 与相同 token ID；若不一致或图对象不能接到同一入口，停止性能归因，保留失败记录。若正确，则对比前三次同机服务吞吐与逐 rank CPU/GPU 计时，分别给出已验证结果、尚不能区分的 backend 差异。不得把新结果直接外推更多输入或 graph。GPU 实验前查询和 claim 4–7，结束释放本次 claim，保留用户预约。
