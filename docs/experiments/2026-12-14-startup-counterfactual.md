# 免预热需要逐事件恢复吗

**同一份 Qwen3-32B TP4 归档，完整 Ember 比完整预热早交付 2.143 秒（27.34%），比精简预热早 0.587 秒（9.35%）。用首张图的地址边界预留连续区间，两次都达到了同一启动水平。** 现有数据支持减少在线预热的价值。逐事件恢复相对简化方案的独立时间收益仍未测出。

[矢量图](../figures/2026-12-14-startup-counterfactual.svg) · [论文 PDF](../figures/2026-12-14-startup-counterfactual.pdf) · [逐组数据](../figures/2026-12-14-startup-counterfactual.csv) · [逐 rank 记录与证据摘要](../../experiments/results/startup-counterfactual-20261214/analysis.json)

![保留通用优化后，四种初始化方式的首条正确结果和反序复测](../figures/2026-12-14-startup-counterfactual.png)

## 留给协同设计的增量

[前次消融](2026-12-14-startup-fairness.md)里，主机侧两处并行合计省 4.013 秒，属于可移植的调度优化。延后等待权重省 0.834 秒，取决于原先把等待放得多早。另有 4.923 秒同时包含权重加载、AOT 和 InitPlan。[原启动配置](../../ember/execution/startup.py)把部分开关绑定，直接关掉 InitPlan 会一起失去其他优化。

本次给所有组同一套分词器和 CUDA 并行初始化、提前建模、原生异步 H2D、权重索引、FlashInfer 和 CuTe AOT、通信与后端预加载、算子准备和 Foundry 图恢复。预热组先发起图构建，直到真正执行模型才等权重，并提前绑定 AOT 供预热使用。四组均恢复 10 张 decode 图和 22 张 prefill 图，图覆盖保持一致。

| LOAD 路径 | Ready 秒 | 首 token 秒 | 32 token 完成秒 | 稳态 token/s | 整批 token/s | 请求峰值 MiB/卡 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 完整预热 | 7.550 | 7.594 | 7.839 | 1902.7 | 1894.4 | 32511.7 |
| 精简预热 | 6.009 | 6.041 | 6.283 | 1889.6 | 1886.7 | 32511.7 |
| Ember InitPlan | 5.411 | 5.455 | 5.696 | 1891.9 | 1886.9 | 32551.7 |
| 连续区间预留 | 5.347 | 5.398 | 5.642 | 1886.8 | 1884.0 | 32551.7 |
| 反序 · 连续区间预留 | 5.349 | 5.396 | 5.637 | 1885.7 | 1881.1 | 32551.7 |
| 反序 · Ember InitPlan | 5.424 | 5.469 | 5.710 | 1888.2 | 1884.7 | 32551.7 |

- **完整预热**在 LOAD 真实执行全部 10 个 decode 和 22 个 prefill 形状，以及两次额外 prefill 预热。
- **精简预热**只真实执行一次 B64 decode 和两次额外 prefill。两种预热均在交接前核对分配位置。减少预热覆盖就省下 1.556 秒，占完整预热到 InitPlan 时间差的 **72.6%**。
- **Ember InitPlan** 按后端合同调用 [Foundry 初始化事件重放](../../ember/graphs/restore_init.py)，无需用模型前向复现分配过程。比精简预热稳态高 0.12%，请求峰值高 40 MiB/卡。
- **连续区间预留**利用[已有的图恢复映射](../../ember/graphs/graph_manager.py)。四个 rank 的初始化各自只有三次连续 20 MiB 分配。计时前根据 SAVE 记录检查适用性，计时内从第一张普通图的 `allocator_events.start_base_addr` 读取目标地址，调用 Foundry 已有的 `set_current_alloc_offset` 预留这 60 MiB，再读回校验。此路径保留地址与执行依赖约束，跳过初始化逐事件重放和模型预热。

## 反序排查 54 毫秒的差距

共同分界点取四个 rank 最晚的 `prefill_graphs_ready`，即本轮切换初始化路径之前。以同机单调时钟换算成相对于创建进程前的时刻。末列为从此处到首个完整正确结果的墙钟时间，包含未结束的权重传输。

| 顺序 | 组别 | 到分界点秒 | 分界点到完成秒 |
| --- | --- | ---: | ---: |
| 首轮 | Ember InitPlan | 4.8633 | 0.8325 |
| 首轮 | 连续区间预留 | 4.8005 | 0.8412 |
| 反序 | 连续区间预留 | 4.7764 | 0.8605 |
| 反序 | Ember InitPlan | 4.8502 | 0.8596 |

区间预留的端到端时间分别短 54、73 ms，进入分界点已早 63、74 ms。只看分界点之后，InitPlan 分别短 8.7、0.8 ms。两条免预热路径的稳态输出相差不到 0.3%，请求峰值相同。

**论文建议。** 将主张聚焦到如何依据持久化地址和初始化依赖安全跳过预热。精简预热是更有竞争力的实测对照。若要主张通用事件合同不可替代，优先寻找自然出现的非连续分配、释放或需要恢复其他状态的真实路径，让简化方案和事件方案接受同样的正确性检验。

## 复核

- h20，Qwen3-32B BF16，TP4，4096 上下文，每卡 32 GiB，内部 32008 MiB、449 组 KV。沿用[十桶归档](2026-12-14-default-buckets.md) `eb71a008f4e4` 和 Runtime v4，动态 prefill、混合前向、请求更替、4 ms 接纳与有效行路径相同。权重页缓存全热，直接引擎文本 API。从进程创建前计到首条正确的 32 token 文本，随后 4 条短请求，再用 128 条 2048→1024 贪心请求测 C64，取第 32768 到 98304 个输出 token。
- 六组共 798 条 token ID 和最终文本均正确。平均在途约 64，零在线捕获、零 KV 抢占、零纯 decode eager 回退。每组每 rank 有 132 次混合前向，22 张独立 prefill 图均未在服务时重放。所有组前后身份一致，参数、归档、依赖、源码与补丁按组核验。
- h20 `experiments/runs/startup-counterfactual-20261214`。HEAD `a316e89` 加未提交改动。[补丁](../../experiments/startup_counterfactual.patch)仅用于实验，按 warm、full、short、span，再 span_r、full_r 的顺序执行[采集脚本](../../experiments/startup_counterfactual.py)，参数为分配 ID、初始化方式、目录名。反序沿用 span 和 full 两种方式。用 `python -m experiments.startup_counterfactual_report` [复算](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/startup_counterfactual_report.py)。插桩已撤回，worker 和图管理器恢复原哈希，相关 CPU 测试 48 项通过。
- 使用既有预约 `r_29fd524948ac4eaaa8aacffb12693b34`，2026-12-14 北京时间 18:00–20:00，GPU 4–7，CPU 90–179。实验进程均已退出，原预约保留。

**适用范围。** 每组一次，因前段波动仅对两个免预热组反序复核。所有组都保留 Ember 的框架、SAVE 产物和 Foundry，无法据此算出只有协同设计才能取得的比例。9.35% 衡量两套实际初始化流程，包含预热、等待、AOT 绑定顺序和对照组的边界校验。连续区间方案仅验证这份纯连续分配归档与本轮请求，不能据此替换通用恢复协议，也未验证其他模型、拓扑或独立 prefill 图的执行正确性。历史消融的差额不能与本轮相加。
