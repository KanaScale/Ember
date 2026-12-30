# Mooncake Tool & Agent 离线推理性能

**Ember + Native Ops 用 28 分 33.47 秒完成 2,048 条请求，比原生 vLLM 少用 249.67 秒，含启动吞吐高 14.57%。** Ember + vLLM Ops 比原生 vLLM 少用 96.09 秒，其中启动节省 41.02 秒，Ready 后处理节省 55.06 秒。

2026-12-30，Qwen3-32B BF16，4 × H20，TP4，每卡 32 GiB，模型默认上下文 40,960。五组按同一份[离线清单](../data/inputs/traces/toolagent.csv)连续回放 14,549,860 个输入 token 和 367,212 个输出 token，保留公开的共享前缀和请求顺序。每组独立验收后启动新进程，Ready 后立即提交，最多 64 条在途，完成一条补一条，最后自然排空。

## 启动、整批耗时与吞吐

从父进程创建子进程前计至引擎 Ready，再计至最后一条完整回复。吞吐以输出 token/s 计，按处理时间和整批时间分别计算。

| 引擎 | 启动 (s) | 处理 (s) | 整批 (s) | Ready 后吞吐 | 含启动吞吐 |
|---|---:|---:|---:|---:|---:|
| Ember + Native Ops | 4.53 | 1,708.95 | 1,713.47 | 214.88 | 214.31 |
| Ember + vLLM Ops | 4.58 | 1,862.48 | 1,867.06 | 197.16 | 196.68 |
| vLLM | 45.60 | 1,917.55 | 1,963.15 | 191.50 | 187.05 |
| SGLang | 44.51 | 2,411.40 | 2,455.90 | 152.28 | 149.52 |
| SGLang + Foundry | 33.19 | 2,460.17 | 2,493.36 | 149.26 | 147.28 |

![五组引擎的启动时间、整批用时和输出吞吐](../figures/Mooncake-toolagent/toolagent-offline.svg)

Native Ops 比 vLLM 早 41.08 秒就绪，Ready 后处理时间还少 208.60 秒。SGLang + Foundry 比 SGLang 早 11.32 秒就绪，处理时间多 48.78 秒，整批晚 37.46 秒完成。

## 累计完成时间

按完整回复的到达顺序排序，表中为从创建进程前计至完成第 N 条回复的秒数。[全部 2,048 个观测点](../data/Mooncake-toolagent/completions.csv)中，两套 Ember 始终占据前两名，Native Ops 在 1,928 个点率先达到相应完成数，vLLM Ops 在其余 120 个点领先。

| 引擎 | 1 | 16 | 64 | 128 | 512 | 1,024 | 2,048 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ember + Native Ops | 9.93 | 18.85 | 78.43 | 125.02 | 486.29 | 930.89 | 1,713.47 |
| Ember + vLLM Ops | 10.02 | 18.99 | 74.04 | 122.29 | 517.70 | 1,001.60 | 1,867.06 |
| vLLM | 50.67 | 59.67 | 119.24 | 172.17 | 571.41 | 1,073.38 | 1,963.15 |
| SGLang | 50.97 | 61.92 | 130.65 | 195.99 | 709.39 | 1,333.59 | 2,455.90 |
| SGLang + Foundry | 40.40 | 51.32 | 120.53 | 178.15 | 700.86 | 1,348.84 | 2,493.36 |

![五组从进程创建到累计交付指定数量回复的时间](../figures/Mooncake-toolagent/toolagent-milestones.svg)

## 请求延迟

每格按 P50 / P95 / P99 排列。TTFT 和请求总延迟从提交请求起算，包含引擎内排队。TPOT 取首末 token 到达时差除以（输出 token 数 − 1），排除 9 条仅生成一个 token 的请求。

| 引擎 | TTFT (s) | TPOT (ms) | 请求总延迟 (s) |
|---|---:|---:|---:|
| Ember + Native Ops | 33.13 / 51.44 / 55.04 | 111.44 / 300.28 / 326.95 | 44.56 / 103.64 / 137.79 |
| Ember + vLLM Ops | 35.96 / 55.36 / 60.68 | 123.71 / 330.84 / 344.14 | 48.19 / 114.65 / 149.05 |
| vLLM | 38.55 / 58.82 / 63.39 | 116.55 / 331.52 / 347.46 | 50.54 / 113.88 / 147.03 |
| SGLang | 50.53 / 77.80 / 84.07 | 139.74 / 439.18 / 473.17 | 64.97 / 138.88 / 182.29 |
| SGLang + Foundry | 56.18 / 85.30 / 92.13 | 114.93 / 432.72 / 470.95 | 70.11 / 132.81 / 163.25 |

![离线持续供给下的 TTFT、TPOT 与请求总延迟](../figures/Mooncake-toolagent/toolagent-latency.svg)

## 并发、显存与前缀复用

平均在途数为所有请求在途时间之和除以首条提交至整批结束的时长。峰值取正式请求期内四卡最大的显存采样值。前缀命中和抢占列采用各引擎的原生计数。

| 引擎 | 平均在途 | KV 容量 (token) | 单卡峰值 (MiB) | 命中 token | 抢占次数 |
|---|---:|---:|---:|---:|---:|
| Ember + Native Ops | 63.16 | 228,864 | 32,539.69 | 5,345,693 | 0 |
| Ember + vLLM Ops | 63.17 | 232,448 | 32,547.69 | 5,336,424 | 0 |
| vLLM | 63.18 | 208,896 | 31,899.69 | 5,072,800 | 29 |
| SGLang | 63.29 | 196,608 | 31,946.50 | 未提供 | 未提供 |
| SGLang + Foundry | 63.21 | 163,840 | 32,156.50 | 未提供 | 未提供 |

## 验收与复现

五组独立验收均有 128 / 128 条受控输出与参考 ID 匹配。总长度最大的第 1,600 条请求为 39,918 个输入、507 个输出 token，正式回放与独立验收的输出 ID 摘要在各组内均相同。五组正式请求的输出长度逐条符合清单。十组两两对照中，完整输出 ID 相同的请求有 1,581–1,645 条。

两套 Ember 在 GPU 0–3 上完成。暂停后，三组外部引擎在 GPU 4–7 上续跑。服务端为 `0d2268b` 加现场改动，沿用 [Azure 五组配置和归档](../data/azure/evidence.json)。每次正式启动前 17 片权重全部驻留，各进程前后身份记录一致。Ember 逐卡从归档恢复 22 项 prefill 计划，启动期间零在线图捕获。SGLang + Foundry 每卡恢复 7 张 decode 图。

- [整批汇总](../data/Mooncake-toolagent/summary.csv) · [逐请求记录](../data/Mooncake-toolagent/requests.csv) · [累计观测点](../data/Mooncake-toolagent/milestones.csv) · [排空耗时](../data/Mooncake-toolagent/breakdown.csv) · [各卡显存](../data/Mooncake-toolagent/memory.csv)
- [输出比对](../data/Mooncake-toolagent/agreement.csv) · [独立验收](../data/Mooncake-toolagent/controls.csv) · [版本、参数、分配和原始证据](../data/Mooncake-toolagent/evidence.json)
- [吞吐图 PDF](../figures/Mooncake-toolagent/toolagent-offline.pdf) · [累计时间图 PDF](../figures/Mooncake-toolagent/toolagent-milestones.pdf) · [延迟图 PDF](../figures/Mooncake-toolagent/toolagent-latency.pdf)

在 h20 的 `/home/kanascale/Ember` 下使用实验环境复算。原始记录位于 `experiments/runs/evaluation-serving-20261229/toolagent/`。以下命令按五组证据清单核对事件、验收、输出和显存，结果写入新目录。

```bash
/home/kanascale/ember-baselines/envs/sglang-foundry-seeded-b8eab/bin/python -B evaluation/02-serving/scripts/azure_report.py experiments/runs/evaluation-serving-20261229/toolagent/exports-checked/evidence.json experiments/runs/toolagent-verify --trace toolagent
```

从本地仓库根目录运行 `python evaluation/02-serving/scripts/azure_plots.py --trace toolagent` 可用汇总表和累计观测点重绘三张图，依赖见[复现指南](reproduction.md)。

**适用范围**　每组一次，卡组和时段不同。离线延迟包含饱和供给下的排队，不能外推在线到达下的延迟。匿名轨迹按长度和公开前缀回放，不评估语义质量。vLLM 独立验收前有一片权重未完全驻留，正式计时前已补齐。两组 SGLang 的 KV 容量、prefill 图和通信配置有差异，时间差不能单独归因于图恢复。显存采样的最大间隔为 5.31 秒，可能漏掉瞬时峰值。
