# Ember 启动优化与 Cairn、IgniteServe、HydraServe 的区别

2026-12-14 · [论文规划](../Ember_论文规划.md) · [启动归因](../experiments/2026-12-14-startup-fairness.md) · [免预热对照](../experiments/2026-12-14-startup-counterfactual.md) · [跨框架移植](../experiments/2026-12-14-sglang-port.md)

**最值得写的是持久化图恢复时，如何让新进程安全地省掉模型预热，又让图外算子及时就绪。** 一个算子即使完全不读权重，也可能因为分配了新的显存而改变下一张图的地址。框架知道它需要什么数据、哪些工作区暂时空闲，Runtime 知道哪些地址必须复现、何时才能结束重放。两边的信息共同决定它能在哪个阶段运行。

## 一、三项工作已经解决什么

| 工作 | 已经覆盖的机制 | Ember 还要解决的具体问题 |
| --- | --- | --- |
| [Cairn §4、§6](https://arxiv.org/html/2611.16180v1) | 暖容器提前完成通用初始化，共享池提供权重、编译缓存、元数据及图显存估计。§4.2 明确区分参数地址、形状与数值，异步传权重，与编译、分析、捕获并行，首请求前确认完成。磁盘加载也可用。 | Cairn 仍在新进程捕获图。Ember 接收一张已写入旧地址的图，必须复现 SAVE 时的地址关系。怎样在传输进行时完成最终可执行图的交接，并让新进程的图外路径也可用？ |
| [IgniteServe，ATC 2026](https://doi.org/10.1145/3828523.3857102) · [作者团队介绍](https://grid.hust.edu.cn/info/1053/3069.htm) | 将启动建模成状态感知执行图，按真实依赖拆分阶段内外的屏障，支持子图编译并行与复用、按需物化 CUDA Graph。这与 Ember 的启动编排主张重合最多。 | 固定需要恢复的图集，要求 LOAD 和服务期零现场捕获时，如何跳过产生副作用的前向，并保证首次使用正确？Ember 用版本化、有序的[后端约定](../../ember/graphs/init_contract.py)和明确的执行位置。 |
| [HydraServe，NSDI 2026 §4–8](https://www.usenix.org/system/files/nsdi26-lou.pdf) | 容器创建前预取到节点共享内存，尽早初始化 CUDA，后台解析参数并用多流传输，与导入重叠。先以流水线并行服务，再合并为独立副本。实现还估算激活占用以跳过 profiling。 | Ember 让各 rank 的权重写入图最终引用的存储。DP 可先分片传输、再经 NVLink 补齐，全部就绪后才服务。如何改变传输顺序而保持最终地址、图和服务拓扑稳定？[DP4 实测](../experiments/2026-12-13-dp-nvlink.md) Ready 8.783 → 5.719 秒。 |

**最容易撞车的三句话**分别是“知道地址就能先做准备”“把串行启动拆成真实依赖”“让权重和 CUDA、库初始化重叠”。三篇工作已分别提供直接先例。Cairn 的 Qwen2.5-7B 优化后 16.0 秒 TTFT 里仍有 3.7 秒图捕获，说明图恢复有互补价值。[Cairn §6.3](https://arxiv.org/html/2611.16180v1#S6.SS3)　HydraServe 公开[启动入口](https://github.com/LLMServe/hydraserve/blob/main/scripts/image/app.py#L424-L465)的两条分支启用 eager，[worker](https://github.com/LLMServe/hydraserve/blob/main/vllm/worker/worker.py#L147-L175)可跳过显存分析。做同功能对照时需要重新对齐图覆盖。

### 再扣掉 Foundry 与 Medusa 的已有贡献

[Medusa §4–7](https://minhui-xie.github.io/papers/asplos25-medusa.pdf)已有分配序列重放、图指针恢复、离线 KV 容量分析以及权重加载与预热重叠。[Foundry §4.1](https://arxiv.org/html/2604.06664v1)已有固定地址、捕获窗口分配重放、内核恢复、预分配和异步构图。[SGLang 集成](https://github.com/foundry-org/foundry/blob/main/docs/sglang/memory-lifecycle.md)还恢复池配置和存活区间。[vLLM 集成](https://github.com/foundry-org/foundry/blob/main/docs/vllm/hooks.md)已跳过部分预热，并记录了提前构图与权重加载争用 CUDA 驱动、总时间反而变长的反例。

因此，最有竞争力的假想对手是 **Foundry 加异步权重、并行初始化、算子缓存和简单地址预留**。论文需要解释这套组合还会在哪些真实路径上失败或延迟第一次出词。

## 二、Ember 的增量在哪里

### 1. 把模型预热的副作用拆开处理

| 需要保留的效果 | Ember 如何处理 |
| --- | --- |
| 已被图引用的地址和捕获前分配 | SAVE 在捕获前单独记录预热引起的驱动分配。LOAD 对照[后端版本和资源顺序](../../ember/execution/execution_backend.py)，由 [Runtime](../../runtime/native_restore/apply.py) 核对重放前后的地址偏移。符合条件的路径省去复现这些分配所需的模型前向。[记录入口](../../ember/graphs/restore_init.py) |
| 只在当前进程有效的状态 | 重新建立通信关系和 cuBLAS 工作区，重置可变 KV 与通信状态，单独绑定 FlashInfer 的 prefill 计划。[worker](../../ember/distributed/worker.py) · [图交接](../../ember/graphs/graph_manager.py) |
| 首请求仍会用到的图外算子 | SAVE 收集[实际使用的模块](../../ember/execution/flashinfer_aot.py)。LOAD 用私有 KV 槽和空闲工作区[准备首次调用](../../ember/execution/prefill_prime.py)，避开真实权重和活跃 KV。依[已验证的布局](../../ember/resources/workspace_plan.py)选择在构图期间或重放结束后执行。 |
| 本次部署才能确定的内容和容量 | 最终图可以先交接。权重、算子和各 rank 就绪后，在启用弹性 KV 时按[最紧张 rank 的余量](../../ember/cache/capacity_plan.py)确定共同物理额度，再[统一发布 Ready](../../ember/engine/coordinator.py)。同一归档的[受控额度对照](../experiments/2026-12-14-kv-ceiling.md)覆盖 225–289 组。 |

**最能解释协同设计的反例。** DP4 在构图期提前调用图外算子，四个副本的分配游标都多出 2 MiB，Foundry 拒绝恢复。保留校验，把调用移到地址重放结束后、权重等待前，恢复成功。TP4 可借用现有工作区，在构图时执行。该轮短请求 TTFT 由 224.23 降至 45.85 毫秒，稳态 1883.16 → 1882.60 token/s。[跨配置实验](../experiments/2026-12-13-parallel-capabilities.md)

**图交接后还剩多少工作。** 历史 TP4 同归档中，仅加入图外算子准备，HTTP Ready 提前 0.217 秒，首条正确的 32 token 结果提前 1.402 秒。[首次使用对照](../experiments/2026-12-12-first-use.md)　MoE EP4 选择保留真实前向，改为提前准备路由及归一化，Ready 6.126 → 5.220 秒。[EP4 对照](../experiments/2026-12-13-ep-prefill-init.md)

### 2. 用真实时间线检验哪些重叠产生收益

| 证据 | 可以支持的主张 |
| --- | --- |
| [同归档等待消融](../experiments/2026-12-14-startup-fairness.md) | Qwen3-32B TP4 从拉起进程到首条正确 32 token 结果，10.593 → 6.580 → 5.746 秒。主机侧两处并行贡献 4.013 秒，延后等待权重再省 0.834 秒。 |
| [图与权重顺序](../experiments/2026-12-14-startup-fairness.md) | TP2 两卡图交接分别比权重到齐早 221、68 毫秒。TP4 最晚权重到齐和图提交均约 5.168 秒，主要重叠在提交前。[旧版冷权重](../experiments/2026-12-12-p02-external.md)四卡均先交接图，最晚时刻相差约 12.12 秒。 |
| [同图集预热消融](../experiments/2026-12-14-startup-counterfactual.md) | 固定主机并行、索引、AOT、异步传输、10 张 decode 与 22 张 prefill 图。完整预热 7.839 秒，精简预热 6.283 秒，InitPlan 5.696 秒。后一步省 0.587 秒（9.35%），稳态 +0.12%，请求峰值 +40 MiB/卡。 |
| [SGLang + Foundry 移植](../experiments/2026-12-14-sglang-port.md) | 原版 32.289 秒，加入主机并行、索引传输和提前 CUDA 后 21.159 秒，延后等待后 20.088 秒。三对从权重绑定算起省 0.653–0.882 秒，权重均在图准备前到齐。可迁移的是传输与模型收尾、KV 和注意力准备之间的并行。 |

### 3. 逐事件重放是否值得单列

[连续区间预留](../experiments/2026-12-14-startup-counterfactual.md)两次为 5.642、5.637 秒，逐事件为 5.696、5.710 秒。对齐进入初始化阶段的时间后，逐事件只领先 8.7、0.8 毫秒。建议将逐事件重放写作实现选择。

本次只读核对 h20 的六份既有归档，**20/20 份 rank 记录都只有连续分配，且刚好接到第一张图**。每行给出每个 rank 的分配次数和总量。标识为根目录 `complete.json` 文件 SHA-256 前 12 位。

| 配置 | 记录数 | 每 rank 分配 | `experiments/runs/` 下的路径 | 标识 |
| --- | ---: | ---: | --- | --- |
| TP4 | 4 | 3 次，60 MiB | `default-buckets-20261214/archive` | `eb71a008f4e4` |
| TP2 | 2 | 5 次，94 MiB | `tp2-latency-20261213/archive-tc` | `aa100d6423f7` |
| EP4 | 4 | 1 次，20 MiB | `startup-integration-20261213/archive-ep-late` | `1e99d57ccea9` |
| EP4 加 prefill AOT | 4 | 1 次，20 MiB | `ep-prefill-init-20261213/archive` | `9d7f810f4e4a` |
| DP4 | 4 | 11 次，230 MiB | `startup-integration-20261213/archive-dp-v1` | `9e88468fe7e8` |
| DP2 | 2 | 11 次，230 MiB | `capabilities-20261213/archive-dp2` | `86575154d8a4` |

复核方法为递归读取 `ember.json` 的 `restore_init_plan.memory`，从配置基址加 `start_offset` 起逐项检查。事件必须为 alloc，指针等于当前游标，游标按 size 推进。终点同时等于基址加 `end_offset` 和首张图 `graph_0_decode_1.json` 的 `allocator_events.start_base_addr`。

## 三、最能区分论文贡献的一组对照

**2026-12-14 已完成[五组实验](../experiments/2026-12-14-startup-prime.md)。** 直接申请临时张量使游标多出 20 MiB，改用独立 CUDA 异步内存池后，通用并行对照也能在相同的构图窗口内完成准备。共享空间降低了启动采样峰值，未测到稳定的额外加速。另在服务计时后核验了 22 张独立 prefill 图。以下为原实验设计。

优先用 Qwen3-32B TP4 同一归档、同一图集、同一权重缓存和 C64 稳态负载。保留通用并行、索引传输、AOT、后端重绑与边界检查，先固定连续区间预留。只改变图外首次调用的位置，分别放在首请求、权重和图均就绪后但发布 Ready 前、已验证安全的构图期间。再与完整 InitPlan 对照。同步报告从进程创建到首个正确 token、32 token 完成、首批达标数、稳态吞吐与显存。用独立正确性请求覆盖混合负载没有重放的 prefill 图。

如果提前准备只改善请求内 TTFT，进程到首条完成不变，收益是移动等待。若该总时间也下降，才能量化安全并行隐藏的成本。若简单预留也能达到相同效果，保留状态区分与安全调度的贡献，把事件序列作为实现细节。

**证据范围。** Cairn 和 HydraServe 核对了论文全文。IgniteServe 依据作者团队说明和公开摘要，[仓库](https://github.com/CGCL-codes/IgniteServe)仍提示代码更新中，未取得可核对的论文全文，细节重合待复核。以上为机制对照，三套系统未在 h20 复现。Cairn 使用预热容器和模拟共享池，HydraServe 面向集群扩容，各自计时、缓存、负载与 Ember 不同。Ember 近期 TP4 数值来自热权重页缓存、新进程 LOAD。历史组不跨版本加总。9.35% 含预热及绑定顺序差异，移植没有覆盖完整 InitPlan。20 份记录只证明捕获前分配的地址连续性。简化预留仅在 TP4 实测，该轮混合前向未执行 22 张独立 prefill 图。当前机制由已验证的后端和布局规则选择，自动推导通用调度仍有待研究。
