# 非 fused 权重加载流水：单轮 LOAD 启动少 0.445 秒

结论：在已保留的prefill/decode并发上继续尝试第5项，复用现有CPU双缓冲权重加载器。LOAD进程→Ready **19.278→18.834s（少0.445s，2.31%）**；吞吐78.382→78.396 token/s（+0.02%，持平），请求后同24265 MiB/卡。保留`--overlap-weight-loading`显式入口，默认关闭；此前两项默认流水与本轮并发方案均保留。

## 实现与对照

假设：将现有fused InitPlan使用的WeightPipeline接入当前non-fused路径，CPU读取/整理分片与H2D拷贝重叠，减少串行加载等待。模型先分配最终权重存储，启动生产线程填充两个64 MiB pinned host槽；主线程继续准备KV、activation和通信资源，再消费分片。CUDA提交只在主线程，event完成后归还槽；全部权重就绪后才进入原GraphManager物化和Ready。权重地址、计算路径和Runtime二进制不变，staging在Ready前释放。

开启要求非fused TP4 fastpath SAVE/LOAD，字段进入现有兼容身份，需新SAVE。原fused InitPlan路径保持原样。该项没有改变图恢复算法，也未开放未完全加载模型的提前推理。

配置、fixture、预热和计时沿用[前一轮](2026-12-07-prefill-decode-overlap.md)：Qwen3-32B BF16 TP4/C64，64×2048→32，GPU4–7，原全部累计优化开启，固定240物理KV组。两组均开启`prefill_decode_overlap`，只切换权重加载方式；候选新SAVE一次，关闭→开启各一次LOAD。关闭使用前轮并发归档，开启使用新归档。服务器单调时钟记录Popen→Ready、同步生成API入口→返回。

## LOAD 结果

| 指标 | 并发基线 | 累计权重流水 |
| --- | ---: | ---: |
| 进程→Ready s | 19.278 | 18.834 |
| 输出吞吐 token/s | 78.382 | 78.396 |
| 整批生成 s | 26.128 | 26.124 |
| 请求后NVML MiB/卡 | 24265 | 24265 |
| 前缀命中token / 抢占 / 接纳延后 | 0 / 0 / 627 | 0 / 0 / 627 |

两组decode batch分布与prefill工作量相同。候选每rank提交717个chunk、16,382,076,928字节，host staging128 MiB，Ready时live为0。各rank加载流水总时长5.603–5.624s，其中host整理4.594–4.603s、显式copy等待0.118–0.126s；阶段计时含并行，不相加当端到端收益。SAVE单独记录：Popen→Ready19.955s，整作业49.777s（含验证）。

## 验证与证据

103项服务器CPU检查通过，含权重packed/tied/padded分片逐值一致、地址保持、错误传播、取消释放及配置合同。新SAVE/两LOAD完整64×32输出与fixture精确一致，28个decode图检查通过；所有LOAD rank零capture，EOS与清缓存复用通过，两个LOAD均实际使用prefill/decode并发。

- 基线提交`70450d2`，未提交本轮改动；91份生产源码，相对前轮仅修改CLI、TPConfig和worker。Runtime v4与BLAS库哈希前后相同。
- 服务器`/home/kanascale/Ember/experiments/runs/weight-load-overlap-20261207/`；本地`experiments/results/weight-load-overlap-20261207/evidence/`。入口`comparison.json`、`commands.json`、`identity.json`、各组`summary.json`、`cpu-tests.log`及`cleanup.json`。驱动：[run_weight_load_overlap.py](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_weight_load_overlap.py)。
- 本地冻结包`experiments/runs/weight-load-overlap-20261207/`：baseline SHA256 `1d1997eef8edc57cf8b1a1bbfadb2f23007315d6bb5969620fea6a723684c462`；candidate `93ad458e15dfb3ff06bc225e08bda88b99821d68d5d4a051a8e4f2e067724050`；evidence `5f4cefdb6a549427d919a4cd8afb89c856934cce863c99f858a9aa727db25a6d`。
- GPU4–7 claim `c_e59cfd4df856471d8fe4b7b07f0372e1`，北京时间2026-12-07 12:13:58–13:00，已释放，任务进程清空；reserve未取消。

适用说明：固定配置各一次，0.445s为小幅启动正向趋势，未证明稳定幅度；不把+0.02%当吞吐收益，不将不同轮次百分比累乘。未测冷文件缓存与完整host临时峰值；128 MiB只指已知双缓冲容量。第5项本轮只覆盖CPU准备/H2D流水，不代表完成按层恢复与首次推理重叠；图恢复算法、跨rank模板和资源schema研究继续暂停。
