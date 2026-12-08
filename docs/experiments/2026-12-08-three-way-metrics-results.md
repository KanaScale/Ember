# Qwen3-32B 三组指标对照结果（2026-12-08）

**结论：** Ember 在七个场景中的五个吞吐领先；64 并发长 prefill 为 101.109 token/s，相对普通 SGLang 的 32.386 和 SGLang + Foundry 的 33.103，分别提高 212.20% 和 205.44%。21 次正式启动的进程到 Ready 均值为 Ember 19.961 秒、普通 SGLang 35.026 秒、SGLang + Foundry 33.693 秒，Ember 分别缩短 43.01% 和 40.76%。短单请求及预热公共前缀场景，Ember 吞吐分别低于普通 SGLang 6.36% 和 7.03%。

补充归因：[原C64出词时间线复核](2026-12-08-c64-stream-review.md)。两种SG每轮63次长等待均在第1→2token，占累计等待约98.3%；第2→末token约0.54s。该服务吞吐差不能解释为decode kernel倍率，原始三轮测量与结论范围保持。

## 配置与计时

Qwen3-32B BF16，H20 GPU4–7，TP4，context 4096，逻辑 KV 上限 262144 token；普通 SGLang 与原始 Foundry 共用隔离的 SGLang `b8eab207` 源码和 Python 环境，Ember 使用本地 `651b516` 工作树的 94 份生产 Python 源码快照及 Runtime v4。三组各独立进程；Foundry 和 Ember 各做一次 SAVE，正式指标只比较普通组原生启动和两组 LOAD。七个固定请求场景，每组交错三轮、每轮新进程，共 63 次正式启动。吞吐、TTFT、TPOT 均由 h20 本机 HTTP SSE 客户端用单调时钟采集；启动为进程创建前至 `/health` Ready；显存由 NVML 采样。实际路径、配置和摘要见本地私有证据 `experiments/results/three-way-metrics-20261208/config.json` 与 `identity-before.json`。

## 吞吐与启动

| 场景 | 普通 SG | SG + Foundry | Ember | Ember / 普通 SG | Ember / Foundry |
| --- | ---: | ---: | ---: | ---: | ---: |
| 短单请求 `short_decode` | 113.493 | 113.253 | 106.278 | −6.36% | −6.16% |
| 中等并发 `balanced_c16` | 327.600 | 401.553 | 719.795 | +119.72% | +79.25% |
| 长 prefill `long_prefill_c64` | 32.386 | 33.103 | 101.109 | +212.20% | +205.44% |
| 冷公共前缀 `shared_prefix_c16_cold` | 203.797 | 203.991 | 462.717 | +127.05% | +126.83% |
| 热公共前缀 `shared_prefix_c16_warm` | 1194.682 | 1191.520 | 1110.660 | −7.03% | −6.79% |
| 混合输入 `mixed_c16` | 131.696 | 132.559 | 268.574 | +103.94% | +102.61% |
| 长上下文 `long_context_c4` | 71.005 | 71.771 | 162.382 | +128.69% | +126.25% |

吞吐单位为输出 token/s，数值是三轮算术均值。启动均值及样本标准差：普通 SG `35.026±0.316` 秒，SG + Foundry `33.693±0.267` 秒，Ember `19.961±0.484` 秒。`long_prefill_c64` 的平均 TTFT 为 `31.964 / 31.273 / 16.812` 秒，平均 TPOT 为 `1.009 / 0.987 / 0.036` 秒，顺序同表头。该场景四卡采样峰值最高一张分别为 `35366 / 37622 / 24555` MiB，Ember 分别少 `10811 / 13067` MiB。

## 正确性、波动与证据

两次 SAVE、三次资格启动及 63 次正式启动完成。正式波次全部请求达到指定输出长度；相同场景同轮的两组与普通 SG 共 42 项比较，完整 token ID 逐位一致。普通 SGLang 源码、原始 Foundry wheel 的 26 个 RECORD 文件及运行前后身份核验通过；作业结束本任务 GPU 进程列表为空，未取消 reserve。`balanced_c16` 普通 SG 三轮吞吐为 `185.865 / 394.770 / 402.166`，Ember 为 `662.124 / 735.998 / 761.263`，均触发预设的 5% 波动检查；对应服务日志未见明确异常，原始轮次全部保留，不补测或剔除。完整逐轮启动、TTFT、TPOT、显存和输出比较在本地私有汇总 `experiments/results/three-way-metrics-20261208/aggregate.json`；同目录的 `qualification.json`、`run-complete.json`、`cleanup.json`及服务器原始事件和日志位于 `/home/kanascale/Ember/experiments/runs/three-way-metrics-20261208e/results/`。失败的初次 C64 连接波次保留于该目录 `runs/failed-round-01-long_prefill_c64-ember-connection-reset/`，修正服务监听队列后从缺失波次继续完成正式实验。

适用范围：三组物理 KV 策略、框架实现和配置并不相同，结果衡量当前完整服务而非单个优化的因果收益。`balanced_c16` 普通 SG 首轮明显偏低，+119.72% 是保留全部三轮的均值对照，不能作为稳定倍率；SSE TPOT 包含服务端发布和同机 HTTP 传输，不等同 GPU kernel 间隔。显存峰值受采样频率限制。本次逐 token 相等属于固定输入、greedy、固定长度的指标波次；独立的吐词正确性专项及 FP32 分叉审计尚未执行。
