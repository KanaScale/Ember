# 固定24 GiB预算的三框架结果复核

结论：本轮Ember具有明确的吞吐和流式尾延迟优势。相同服务期显存上限下，吞吐比vLLM高14.61%、比SGLang高23.74%；KV容量更大，并采用较保守的接纳避免抢占。平均TTFT仍落后vLLM，SGLang的典型出词间隔更短，不是所有指标领先。

## 配置与主结果

用户完成实验后离线复核，未新跑GPU。H20 GPU0–3，Qwen3-32B BF16/TP4，context4096、最多64活动请求、冷64请求/C64、2048输入/1024输出；相同fixture、greedy、忽略EOS、AIPerf0.14.0。Ember为当前融合归档LOAD＋整批2048/mixed/4ms接纳；vLLM0.35.0、SG1.0.0原生服务，实验记录于北京时间2026-12-09 11:12核验当时最新稳定版。三组各一次有效正式波次。

| 指标 | Ember | vLLM | SGLang |
|---|---:|---:|---:|
| usage输出吞吐 token/s | **1505.398** | 1313.549 | 1216.622 |
| 整批HTTP时间 s | **43.534** | 49.892 | 53.867 |
| 平均TTFT s | 17.337 | **15.641** | 21.364 |
| TTFT P99 s | **31.546** | 35.529 | 42.258 |
| 请求完成均值 s | **32.538** | 39.136 | 37.566 |
| 请求完成P99 s | **43.531** | 49.877 | 53.851 |
| 内容间隔均值 ms | **14.860** | 22.966 | 15.837 |
| 内容间隔P50 ms | 11.760 | 13.622 | **11.397** |
| 内容间隔P95 ms | 14.473 | 16.733 | **11.678** |
| 内容间隔P99 ms | **75.970** | 277.221 | 289.470 |
| 最大内容间隔 ms | **300.058** | 17114.640 | 528.449 |
| >100ms间隔次数 | **616** | 1827 | 1001 |
| 每卡Ready NVML GiB | **17.744** | 23.656 | 22.536–22.770 |
| 每卡请求峰值 NVML GiB | 23.746 | 23.841 | 23.305–23.774 |
| 每卡结束3秒 NVML GiB | 23.746 | 23.841 | 23.305–23.774 |
| 服务期预算合规 | 是 | 是 | 是 |

吞吐按65536个有效输出token／最早请求开始到最后SSE包重算。每卡实际峰值均低于24GiB，且最满rank相差不到0.1GiB；不存在给Ember更多实际显存才胜出的情况。最终预算参数分别为Ember LOAD覆盖23812MiB、vLLM utilization 0.2372951385、SG static fraction 0.2116408333。

Ember相对vLLM：平均TTFT慢1.696s（+10.84%），但完成P99少6.347s（−12.72%）、内容间隔P99低72.60%。相对SG：平均TTFT快4.028s（−18.85%）、完成P99少10.321s（−19.17%）、内容间隔P99低73.76%。

## 容量与调度证据

| 项目 | Ember | vLLM | SGLang |
|---|---:|---:|---:|
| 最终物理KV额度 GiB/卡 | **6.031** | 5.375 | 4.311 |
| KV token容量 | 约98800可用（扣padding页） | 日志88064 | 日志70624 |
| decode批量证据 | 32请求共1962步，另有入场/收尾小批 | 采样日志曾36请求，之后27等 | decode采样日志主要22、20请求 |
| 压力证据 | 容量推迟1057次、抢占0 | cache usage到99.5%，日志记录13次抢占 | token usage接近0.95、仍有请求排队 |

vLLM日志先报6.87GiB可用KV，但预热后弹性KV重新绑定为**1376块／5.38GiB／88064token**；比较采用最终额度，不能用初始估计掩盖容量差异。Ember为193个32MiB组，实际峰值也达到193组；SG最终池为70624token。Ember比vLLM多约12.2% KV容量、比SG多约39.9%，说明同预算下确实能容纳更多KV。

Ember按最大输出需求限制接纳，主要形成32请求的两波，无抢占重算。vLLM的接纳更积极，平均TTFT更早，但有限KV下发生抢占。独立核对installed `vllm/v1/metrics/loggers.py`，`num_preemptions`按日志窗口累加并重置，两个窗口5＋8为13次已记录事件。raw SSE中12条请求各出现一次3.036–17.115秒停顿，停顿从批次第12–23秒开始、在第26–29秒集中恢复；与容量压力和重新推进的现象一致。

SG的较小KV池使decode活动集合主要为22／20，后续请求继续排队。典型decode内容间隔P50/P95比Ember更小，但整个负载需要更多批次推进，TTFT和整批耗时更长。Ember本轮prefill共130459token、157批，prefix命中613token；这些是框架级效果，不等同“Ember单个kernel更快”。

因此，当前证据支持**更高KV承载能力＋较少容量压力下的执行中断，共同提高有效吞吐**。此前低并发下显存少约一半还包含其他框架KV池的预分配；本轮应以6.03／5.38／4.31GiB的最终容量差和14.6%／23.7%的系统吞吐差描述实际优势。

## 独立验证与证据

三组192条请求均2048输入/1024输出，HTTP/SSE正常结束、无流内错误；每组65536非空内容chunk。全文逐prompt一致，CPU tokenizer复核每条输出1024个回分词ID，且与历史前32token文本一致。所有三组`normalize`与原始计时重算一致，NVML原始采样重算一致；服务期按Ready到末包后3.1秒逐卡检查预算。实验前后身份相同，Ember所有rank零LOAD capture，实验cleanup记录无GPU作业。

原`result.json`的`startup_peak_bytes`覆盖了后续请求期：从raw样本按Ready时间重新切分，真正启动期最大NVML分别为Ember17.818、vLLM23.656、SG22.770GiB。修正值写入独立复核文件，原记录保留。NVML请求期最大采样间隔分别22.51／33.13／30.22ms。

`formal/vllm-interrupted`停在启动阶段，没有完整客户端结果；不进入对比。采用`formal/vllm`的有效波次。实际参数以`formal-parameters.json`及各组`command.json`为准，不采用中间`calibrated-parameters.json`中的旧值。

服务器原数据：`experiments/runs/fixed-memory-c64-20261209/`；核心证据为三组`client/measure/profile_export_raw.jsonl`、`memory-samples.jsonl`、`server.log`及Ember `load-evidence/final.json`。本地保存同目录打包副本：[独立复核JSON](../../experiments/results/fixed-memory-review-20261209/fixed-memory-c64-20261209/independent-review.json)、[CPU复核脚本](../../experiments/results/fixed-memory-review-20261209/review.py)。Ember基于`a91a1bcc1e9aa0faf6fa2219751ad70a3dec4e03`及实验身份文件记录的累计dirty源码；本次仅离线分析与文档更新。

适用说明：各框架一次冷C64波次，结论为本负载下幅度明确的单轮趋势，不是统计显著性或所有负载的普遍排名。SG本轮显式禁用prefill图并指定FlashInfer/图桶，未证明是该版本最佳配置；预算公平不等于已穷尽三者调优空间。vLLM已使用原生弹性KV，不能把它描述成只有固定预分配的旧实现。抢占事件与12条长停顿尚未逐request-ID做服务端追踪匹配，无法把全部吞吐差归因于抢占；SG无撤回日志不等于已证明零撤回。Ready显存差不能单独当作非KV开销差，NVML采样不是硬件预算隔离；本轮未测业务SLO goodput或持续到达稳态吞吐。
