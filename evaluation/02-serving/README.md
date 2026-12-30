# 2.6 服务性能

Qwen3-32B BF16，4 × H20，TP4，每卡 32 GiB。五组共用同一份请求清单。离线实验从创建进程前起算，人工负载从提交首条正式请求起算。

| 实验 | 报告 | 数据 | 论文图 |
|---|---|---|---|
| Azure LMM 离线 · 4,096 条 | [整批与累计完成时间](docs/azure.md) | [五组汇总](data/azure/summary.csv) · [全部完成点](data/azure/completions.csv) | [吞吐](figures/azure/azure-offline.pdf) · [累计时间](figures/azure/azure-milestones.pdf) · [延迟](figures/azure/azure-latency.pdf) |
| Mooncake Tool & Agent 离线 · 2,048 条 | [整批与累计完成时间](docs/toolagent.md) | [五组汇总](data/Mooncake-toolagent/summary.csv) · [全部完成点](data/Mooncake-toolagent/completions.csv) | [吞吐](figures/Mooncake-toolagent/toolagent-offline.pdf) · [累计时间](figures/Mooncake-toolagent/toolagent-milestones.pdf) · [延迟](figures/Mooncake-toolagent/toolagent-latency.pdf) |
| 人工 C64 · 128 条 | [吞吐与延迟](docs/c64.md) | [五组汇总](data/c64/summary.csv) · [工作簿](data/c64/results.xlsx) | [吞吐](figures/c64/c64-throughput.pdf) · [分段耗时](figures/c64/c64-timeline.pdf) · [延迟](figures/c64/c64-latency.pdf) |

**Azure LMM**　Ember + Native Ops 用 2,082.72 秒完成整批，比 vLLM 少用 9.61%。Ember + vLLM Ops 和 vLLM 在 Ready 后的处理时间相差 0.09%，整批早 42.85 秒完成。两组 Ember 在全部 4,096 个累计完成点分列第一、第二。

**Mooncake Tool & Agent**　Ember + Native Ops 用 1,713.47 秒完成整批，比 vLLM 少用 249.67 秒。Ember + vLLM Ops 早 96.09 秒完成，其中启动节省 41.02 秒，Ready 后处理节省 55.06 秒。两套 Ember 的含启动吞吐分别比 vLLM 高 14.57% 和 5.15%。

## 实验与复现

- [实验方案](docs/protocol.md)说明负载、计时和对照条件。[复现指南](docs/reproduction.md)提供数据来源、核验和绘图命令。
- [实验配置](config/serving.json)与[模型配置](config/qwen3-32b.config.json)记录预算和上下文。真实负载沿用模型默认值，人工 C64 使用 4,096 token 上下文。
- [固定输入](data/inputs/)分为[人工请求](data/inputs/c64/)和[真实轨迹](data/inputs/traces/)。[来源与统计](data/sources/)记录原始文件、摘要、覆盖率与采样前窗口。原始下载放在本机 `data/raw/`。
- [排期](data/paper/matrix.xlsx)与[耗时估算](data/paper/costs.csv)仅用于安排实验。实测结果按 [Azure](data/azure/)、[Tool & Agent](data/Mooncake-toolagent/) 和 [C64](data/c64/) 分类。
- [脚本](scripts/)负责样本准备、运行、复算和绘图。[图表](figures/)按实验分类，另有[负载覆盖率](figures/workloads/context-coverage.svg)。

Mooncake Conversation 和 BurstGPT 两份离线样本与六个在线窗口已准备，尚无实测结果。
