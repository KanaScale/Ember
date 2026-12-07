# 当前 Ember 与原始 SGLang + Foundry：C64 五轮 LOAD

结论：Ember平均吞吐 **70.000** 对 **32.076 token/s（+118.23%，2.18倍）**，平均启动 **19.512** 对 **31.550 s（短38.15%）**。请求后每卡少 **12.51–13.22 GiB**，四卡合计少 **52.02 GiB**。五轮中Ember均更快，每张卡的显存读数均完全一致。

## 配置与测量

Qwen3-32B BF16、h20 GPU4–7、TP4、C64、64条不同2048-token输入、各32输出，greedy/ignore EOS；context4096、max running64、page16、chunk128、decode bucket1/2/4/8/16/32/64。输入沿用最近权重布局实验的固定fixture。

两边可用逻辑KV上限同为262144 token。Ember保留此前累计优化，并开启operator resources、shared BLAS workspace和weight packing，沿用24576 MiB设备预算及固定240组物理KV上限（7680 MiB/卡）；原SG保持常驻KV分配，日志确认262144 token、K/V各8 GiB/卡。

用户明确要求多轮平均，本次各5轮独立进程LOAD；顺序为SG/Ember、Ember/SG、SG/Ember、Ember/SG、SG/Ember。每轮预热一条2048→32请求，清空缓存后测一次完整C64批次；不剔除任何轮次。SG先新SAVE并验证完整输出，Ember复用刚通过验证的权重布局SAVE；每个引擎五轮复用同一归档。

服务器`time.monotonic`计时：启动为进程创建前→Ready；生成覆盖同步API入口→返回，含分词和调度。请求后先采NVML，再做诊断和最终清缓存；SAVE不参与LOAD均值。±为5轮样本标准差（ddof=1），均值为逐轮指标算术平均。

## 五轮结果

| 指标 | 原始 SGLang + Foundry | 当前 Ember |
|---|---:|---:|
| 吞吐 token/s | 32.076 ± 0.421 | **70.000 ± 0.586** |
| 吞吐范围 token/s | 31.357–32.470 | 69.334–70.749 |
| 进程→Ready s | 31.550 ± 0.480 | **19.512 ± 0.202** |
| API构造→Ready s | 21.848 ± 0.297 | 19.456 ± 0.202 |
| 整批生成 s | 63.857 ± 0.850 | 29.259 ± 0.245 |
| 请求后NVML MiB，GPU4/5/6/7 | 37480 / 37624 / 37624 / 36904 | **24091 ×4** |
| 清缓存后NVML MiB，GPU4/5/6/7 | 37456 / 37600 / 37600 / 36880 | 16485 ×4 |

| 轮次 | SG吞吐 | Ember吞吐 | SG启动 s | Ember启动 s |
|---|---:|---:|---:|---:|
| 1 | 32.470 | 70.103 | 31.386 | 19.540 |
| 2 | 32.160 | 70.749 | 32.337 | 19.469 |
| 3 | 32.224 | 69.334 | 31.316 | 19.199 |
| 4 | 31.357 | 69.494 | 31.626 | 19.609 |
| 5 | 32.169 | 70.318 | 31.086 | 19.745 |

吞吐变异系数：SG1.31%、Ember0.84%；按总输出/总耗时计算为32.071、69.996 token/s，与算术均值接近。两边前缀命中均为0；Ember每轮抢占0、预算接纳延后626次，请求后KV7680 MiB/卡、trim后32 MiB/卡。当前C64差距发生在无前缀命中的负载上。

## 隔离、正确性与证据

- 原SG固定commit `b8eab207d843333be3a5a6739678dd59fe47e89a`，原始Foundry0.1.0rc5 wheel；沿用Custom AR关闭、Torch Symm开启、FlashInfer allreduce fusion关闭的原pins。SG进程只加载原SG/stock-runtime路径，未导入Ember，也未注入Ember的运行库或资源优化。
- 原SG源码、Foundry文件及26项wheel RECORD前后核验一致；共享FlashInfer0.7.4的14707项记录一致。Ember88份生产源码及原生库前后匹配，生产未改，源包仍为`weight-layout-20261206/source-v2.tar.gz`（SHA256 `0021a743a4fae23367bc554aea2db492718da113de238965c8c4bf6605ecd968`）。
- SG新SAVE及10次LOAD的输入、预热输出和全部64×32正式输出精确一致。SG每次四rank各恢复7图；Ember每次零capture、28图检查通过，CPU放置和执行计数跨轮一致。
- 服务器：`/home/kanascale/Ember/experiments/runs/current-stock-c64-mean-20261207/`。本地：`experiments/results/current-stock-c64-mean-20261207/evidence/`；入口`aggregate.json`、各`round-*/summary.json`、`comparison-commands.json`、`preflight.json`及`postcheck.json`。证据包SHA256 `8212767ecc432cf70884509ce400deceddc74f641bb2d31b5e9729a84122b7b1`。
- GPU4–7 claim `c_9882bbc67de94a17be032e3909b765ef`，北京时间2026-12-07 00:20:19–00:36:30；作业清空、claim已释放，未取消reserve。

适用说明：本次对齐逻辑容量，保留各自物理分配和调度策略；整体显存、吞吐及启动差距不能全部归因schema。本轮是C64不同输入，与历史C4相同前缀的均值不是同负载对照，不把差额扩大直接归为新增优化。五轮降低波动影响，不证明其他配置或通用排名；显存为阶段NVML快照而非采样峰值，未清磁盘/JIT缓存，启动是新进程LOAD而非机器冷启动。Ember最终trim显存采于图诊断之后。此次五轮为用户明确要求，不改变默认每组一次的原则。
