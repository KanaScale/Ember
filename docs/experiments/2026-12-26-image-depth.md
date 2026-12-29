# Qwen3 TP4 的层数如何影响模型构造与执行镜像恢复

**层数越多，镜像节省的 CPU 时间越多。** 从 16 层增至 256 层，扣除两边共有的归档校验，模型构造与镜像恢复的差距从 20.6 ms 增至 342.7 ms。按两端差值除以 240，平均每增加一层分别多花 1.44 和 0.097 ms。把权重和激活区绑定也计入后，深层模型最大的额外开销来自运行时重新规划激活区。

![分项及整体 CPU 墙钟时间](../figures/2026-12-26-image-depth.svg)

## 最慢 rank 耗时

单位为 ms。前两列为各自独有的工作，后两列分别从该路径入口连续计至绑定完成。每列独立取四个 rank 的最大值。[分段数据](../figures/2026-12-26-image-depth.csv) · [40 份逐 rank 数据](../../experiments/results/image-depth-20261226/measured/)

| 层数 | Meta 模型构造 | 镜像恢复 | 模型路径含校验与绑定 | 镜像路径含校验与绑定 |
|---:|---:|---:|---:|---:|
| 16 | 22.01 | 1.42 | 58.87 | 31.63 |
| 32 | 43.61 | 2.29 | 96.61 | 38.43 |
| 64 | 87.11 | 4.08 | 182.36 | 54.81 |
| 128 | 172.01 | 12.29 | 440.43 | 85.28 |
| 256 | 367.30 | 24.62 | 1,382.21 | 152.14 |

- **结构**　模型侧按 [Worker](../../ember/distributed/worker_runtime.py#L208) 建立适配器、拓扑和分片 Meta 模型。镜像侧用 [ExecutionImage](../../ember/execution/image.py#L87) 读取并校验镜像、还原激活计划、工作区和 KV 容量描述，建立相同拓扑。两侧逐 rank 扣除 [RankArchive.verify](../../ember/graphs/persistence.py#L82)，再取最大值。
- **公共校验**　两边都解析 `ember.json` 并核对 Foundry 身份。保留校验、尚未绑定时，64 层两条路径为 128.5 / 45.5 ms，256 层为 476.5 / 124.8 ms。前表含绑定列再覆盖权重布局恢复、主机映射、权重视图和主执行流激活区的准备。
- **激活区**　64 → 128 → 256 层，[重新规划并绑定](../../ember/resources/activation_arena.py#L55)耗时 35.5 → 156.7 → 810.2 ms，[按已恢复的计划绑定](../../ember/resources/activation_arena.py#L98)耗时 1.6 → 3.0 → 6.7 ms。镜像的计划解析已计入结构一列。

## 为什么深层的绑定开销增长很快

对 256 层普通路径另做一次 [rank 2 分段诊断](../../experiments/results/image-depth-20261226/diagnostic.json)。激活区准备共 781.7 ms，其中 [compile_plan](../../ember/resources/resource_plan.py#L47) 用了 637.6 ms。仅 [_share_transients](../../ember/resources/resource_plan.py#L175) 就用了 376.0 ms，它要检查候选存储槽内已有张量的生命周期，随着层数增加，需要比较的对象也越来越多。实际分配与创建激活视图只用 6.7 ms。激活区准备期间累计 GC 222.2 ms，其中一次第 2 代回收 115.7 ms。GC 与上述计时有重叠。

## 配置与复算

h20，Xeon Platinum 8457C，Ember `0d2268b5a0`，Python 3.12.16，PyTorch 2.14.1+cu130，Foundry v4。固定 Qwen3-32B BF16、TP4、隐藏宽度 5120、FFN 25600、64 个 Q 头、8 个 KV 头、头宽 128、上下文 4096、B64、激活区 2048 行。仅修改 `num_hidden_layers`。每组 4 个新 CPU 进程，分别绑定 154、162、166、172，单线程。统一用 2 层预热两条代码路径，预读元数据后回收垃圾，保留自动 GC，同步起跑。每个深度先模型后镜像，各一次。源码、环境和归档摘要逐组前后核对一致。

64 层直接读取 `service-20261217/archive-p17a`。其余深度从实际分片模型生成权重布局、激活计划与镜像，按层数调整配套清单。64 层额外核对生成结果与原件一致。40 份回执均通过全部权重形状、类型、偏移和逐层输入权重、输出缓冲区引用检查。服务器仓库根目录运行 `bash experiments/results/image-depth-20261226/run.sh <新数据名> <新结果名>`，再用同目录的 `report.py <新结果名>` 复算。[测量脚本](../../experiments/results/image-depth-20261226/probe.py) · [启动脚本](../../experiments/results/image-depth-20261226/run.sh) · [版本与指纹](../../experiments/results/image-depth-20261226/measured/identity.txt) · [诊断](../../experiments/results/image-depth-20261226/diagnose.py) · [复算](../../experiments/results/image-depth-20261226/report.py)

仅测热元数据 CPU 工作，4 个本地 rank 使用逻辑拓扑，权重用稀疏主机虚拟映射，GPU 归一化句柄用占位对象。缩放清单只用于 CPU，不可用于服务。未计进程启动、依赖导入、权重内容、CUDA、真实通信、图恢复、独立 Prefill 流及请求执行。各项最大值可能来自不同 rank，不相加。单次趋势不确定复杂度或实际启动加速，不能套用[历史 LOAD](2026-12-15-execution-image.md)的等待时间推断重叠耗尽的层数。
