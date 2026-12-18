# 算子资源规划开关：实际显存少4 MiB/卡，单轮吞吐+0.36%

2026-12-06，按用户要求完成Qwen3-32B同配置LOAD对照，每组一次。开启后请求期实际显存 **24351→24347 MiB/卡**，吞吐 **70.541→70.797 token/s**，进程至Ready **19.735→19.541s**。保留当前实现和默认关闭状态。

## 配置与口径

假设：原算子的公开out统一规划后，临时存储复用可转化为实际显存下降，并保持模型吞吐。两组使用相同生产源码，仅切换`operator_resources`；原prefill通信借用、norm预绑定、绑核、greedy、共享图池、弹性KV及调度优化全部保留。

Qwen3-32B BF16，TP4/GPU4–7，C64、context4096、chunk128、64×2048→32；相同240个物理KV组、7680 MiB/卡，执行线程同CPU90/112/134/156。关闭/开启顺序各一次LOAD，分别使用此前合格的SAVE归档。统一单请求预热→清全部prefix/KV→冷批→显存采样→图诊断。h20单调时钟测量进程创建至Ready、整批请求和同步RPC累计时间。

## 结果

| 指标 | 关闭 | 开启 | 变化 |
| --- | ---: | ---: | ---: |
| 请求后NVML（MiB/卡） | 24351 | 24347 | −4 |
| Ready时NVML（MiB/卡） | 16703 | 16699 | −4 |
| 输出吞吐（token/s） | 70.541 | 70.797 | +0.36% |
| 整批耗时（s） | 29.033 | 28.928 | −0.105 |
| Prefill RPC累计（s） | 24.466 | 24.431 | −0.035 |
| Decode RPC累计（s） | 1.856 | 1.860 | +0.004 |
| 进程至Ready（s） | 19.735 | 19.541 | −0.194（−0.98%） |

四卡合计少16 MiB；Torch reserved同样少4 MiB/卡，allocated反而增加5.091 MiB/卡。当前385个逻辑输出共用7.125 MiB固定arena的能力已成立，但本次整体显存净收益很小。整批少104.9ms，其中prefill少35.1ms、decode多4.0ms，其余调度/tokenization等少73.9ms。

两组完整64×32输出、28图结果及逐调用执行序列一致，LOAD零capture。均为131072 prefill token/765次RPC、1984 decode token/125次RPC，前缀命中0、抢占0、接纳等待626；物理KV驻留、提交/回收计数及CPU放置相同。Prefill最大43.24/41.69ms，均无超过50ms的调用。

## 为什么只省4 MiB

1. **原路径已有复用。** 385是跨64层的逻辑输出数量，原forward逐层消费临时张量，全部decode bucket也已使用共享图池。规划报告中的613.875 MiB是每个逻辑输出都独占最大容量的假设账目，不能作为关闭组实际占用；本次把已有动态复用显式化，没有释放613 MiB的独占存储。
2. **此次输出范围本身很小。** TP4分片、chunk128与C64使单次最大输入只有192行。原SiLU计算时gate/up输入4.6875 MiB与输出2.34375 MiB必须同时存活，合计7.03125 MiB；当前三槽7.125 MiB只高96 KiB。在保留这些独立输出和计算接口的前提下，继续改槽位排列的空间很小。
3. **固定arena抵消部分池容量下降。** 新增7.125 MiB输出常驻存储；设备输入从4.098缩至2.127 MiB，减少1.971 MiB。最终allocated增加5.091 MiB，reserved内未计入allocated的余额减少9.091 MiB，两者合计reserved减少4 MiB，与NVML一致。
4. **大资源没有缩容。** 每卡权重15623.182 MiB、物理KV7680 MiB保持不变，合计约占原NVML的95.7%；attention浮点workspace仍为128 MiB。workspace与输出arena仍分别规划，公开资源纳管没有自动形成跨资源共槽；RoPE输出、后端私有临时存储及局部logits保持原路径。

本阶段已建立明确的资源所有权与绑定入口，实际增量收益主要受原有复用和覆盖范围约束。进一步选题应寻找原本同时保留、实际可共享的不同资源池，或能改变中间结果物化方式的算子接口，而不是继续优化这三个输出槽。账目见`evidence/memory-accounting.json`；本次分析使用既有数据，未新增GPU运行或修改生产代码。

## 证据

- 86份生产源码与`operator-resources-20261206/source-v2.tar.gz`逐字节一致，SHA256 `2924c149a12904490de7709f39c558cfc8c813896c9884be6fe584176b6c8d8b`。本轮仅增加实验脚本及其参数，生产未改，未使用probe overlay。
- 关闭归档：`prefill-borrow-20261206/model/archive`；开启归档：`operator-resources-20261206/model/archive`。两组由同一当前源码执行并通过原资源合同校验；Runtime v4、归档元数据和脚本哈希见`identity.json`。
- 入口：[单轮对照](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_operator_resource_comparison.py)、[统一计时](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/compare_vocab_greedy_load.py)。本地证据`experiments/results/operator-resource-load-20261206/evidence/`，含`comparison.json`、`analysis.json`、两组`summary.json`、日志和调度清理记录；服务器同名目录位于`/home/kanascale/Ember/experiments/runs/`。
- GPU4–7本任务作业已清理，claim `c_8e54966a2e994e49bca85c74a2a04c11` 已释放，未取消reserve；原分配北京时间2026-12-06 22:21:32至23:00，作业提前结束后释放。

适用说明：每组一次，+0.36%吞吐及−0.194s启动只表示本次趋势，不足以证明稳定提速或通用无回退；本轮不继续调优或扩大实验。NVML为Ready/请求后采样而非瞬时峰值，4 MiB净收益不能外推其他配置，也不能把7.125 MiB arena容量当作节省量。reserved−allocated是池内余额，不等于全部可释放碎片；未采集allocator块级快照，不能把9.091 MiB逐块归因于某个算子或池。当前默认关闭，开启需要对应新SAVE，图恢复加速研究继续暂停。
