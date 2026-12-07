# 在途前缀计算去重：单生产者与完成后共享

结论：在当前优化主线上保留。Qwen3-32B TP4/C4同配置单轮对照，prefill **3075→2051 token（少33.30%）**，吞吐 **128.226→142.653 token/s（+11.25%）**，整批耗时少10.11%；显存保持17043 MiB/卡。新旧完整输出一致。

## 实现

已有前缀刷新复用已完成KV；本次进一步阻止同一迭代内多个请求重复生产相同的待算前缀。在`Scheduler.plan_iteration`中，以处理位置、已完成整页的物理页身份、当前页前缀及接下来chunk窗口的token构成内容键。第一个成功入选且将在完成时发布KV的chunk成为当轮生产者；同键请求等待下次迭代，通过原prefix刷新取得已完成KV。不同内容键继续并行，每条请求最后一个token独立执行并生成logits。

依赖表仅存活于当前计划，生产者使用原protected集合保活；只在`complete_chunk`会发布的整页边界或末chunk登记承诺。消费者等待期间不借用未完成KV，不创建COW；准备结束后继续沿用原COW pin、物理组映射及serial-worker完成域。生产者每轮重新选择，保留轮转；没有新增GPU同步、用户开关或归档字段。生产只改`scheduler.py`，原workspace、自动KV、定容、弹性KV、紧凑分配全部累计保留。

## 单轮模型对照

假设：减少重复prefill可降低同批长公共前缀的计算时间。主要变量仅当轮生产者去重。h20 GPU4–7，Qwen3-32B BF16 TP4、context4096/max batch64、page16/chunk128、4993逻辑页/79872可用KV token；C4相同2048-token输入，各32输出。旧/新各新SAVE与LOAD一次；LOAD预热一次、清缓存后正式请求一次，两组启用相同轻量调度/RPC计数。时间由服务器单调时钟采集。

| LOAD指标 | 原累计优化 | 加入在途计算去重 |
| --- | ---: | ---: |
| 吞吐 token/s | 128.226 | 142.653 |
| 整批完成 s | 0.998235 | 0.897283 |
| 实际prefill token | 3075 | 2051 |
| prefix新增复用token | 5117 | 6141 |
| prefill RPC次数 / 耗时 s | 17 / 0.601673 | 17 / 0.501773 |
| decode RPC次数 / 耗时 s | 32 / 0.344330 | 32 / 0.344177 |
| 调度计划累计耗时 s | 0.038510 | 0.037530 |
| 请求后NVML / 物理KV MiB/卡 | 17043 / 160 | 17043 / 160 |
| trim后NVML / 物理KV MiB/卡 | 16915 / 32 | 16915 / 32 |
| 进程→Ready s | 18.040137 | 18.258325 |

归因：当前固定输入达到一份2048-token prompt加三个请求各自最后一个token，共2051。prefill RPC数量相同，每次处理的重复token减少；其耗时少99.899ms，占整批节省100.952ms的98.96%。decode耗时基本不变，调度计划耗时没有上升。收益主要来自避免重复模型计算，当前物理KV已紧凑分配，显存保持原水平。启动慢0.218s，不计作收益。

## 验证与版本

85项远端CPU检查通过；新增不同前缀并行、不同已完成上下文隔离、未发布部分chunk不阻塞，以及同批总prefill精确计数。原压力/分叉/真实slot内容验证接入紧凑分配，检查COW源pin、物理组引用及回收后无泄漏。本地20项调度/前缀检查和同配置CPU trace通过：3075→2051 token、COW均3次、重算均0。

两组新SAVE/LOAD、预热/正式及跨版本全部4×32输出token精确一致，并与此前原始SG输出一致；四rank LOAD零capture，trim仅保留group0。基线为`current-stock-mean-20261206/source`，候选为`prefix-dedup-20261206/source`；Runtime沿用合格v4。81份生产源码仅`scheduler.py`有语义差异，完整文件身份见`identity.json`，验收见`acceptance.json`。

证据：服务器`experiments/runs/prefix-dedup-20261206/`，本地`experiments/results/prefix-dedup-20261206/`；入口`run_prefix_refresh_validation.py --previous-source …/current-stock-mean-20261206/source`。源包SHA256 `4b4530fe11d18443f9d0e7c2e09e8505caaa57edeeb755f3016ad416c97c141c`；证据包SHA256 `8aa528d5b54371e45739621d74603f922e3e5c5a5383de683fad173cfad5e6f0`。GPU4–7已清空，本次直接使用预约`r_2c415f22f2864f04a971c48645681ccc`（北京时间2026-12-06 15:00–18:00），无新增claim，预约保留。

适用说明：固定模型/配置各一次，+11.25%为本轮趋势，未重测取均值；RPC含IPC、worker及GPU完成，不是纯kernel时间。去重限chunked prefill中已完成上下文和待算窗口完全相同的请求；窗口内分歧、尚未发布的部分chunk、重算generated历史及任意长度公共前缀未全面去重，跨迭代仍是原串行执行。没有本轮SGLang性能复测，不能把本次吞吐与此前SG五轮均值拼为同期优势；其他模型、形状和延迟公平性尚未GPU验收。
