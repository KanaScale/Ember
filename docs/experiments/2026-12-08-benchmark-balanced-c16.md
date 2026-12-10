# AIPerf 三框架均衡 C16 单波跑分

结论：固定本轮负载下，Ember输出吞吐849.41token/s，比正常SGLang高5.61%，比vLLM低5.42%；Ember的有效SSE内容间隔尾部更低，vLLM的首token更早、整批完成更快。

## 配置与范围

Qwen3-32B BF16，H20 GPU4–7，TP4，context4096，512输入/128输出，16条不同prompt，固定并发C16，每组一波、共48条请求。AIPerf0.14.0同机loopback统一Completions接口，greedy、ignore_eos、streaming、include_usage；独立新服务进程，无额外请求预热，启动不计入吞吐。冻结历史balanced_c16输入，三组suite/dataset身份一致；旧三方runner继续负责SAVE/LOAD计时，本次仅测Ready后的请求期。

执行前假设：新benchmark在C16下仍能可靠计数/计时并取得完整输出；关注整批吞吐、TTFT和流式尾延迟，沿用已验收模型配置，不按结果调参。复用服务器`/home/kanascale/Ember`，HEAD `a91a1bc`及本任务未提交benchmark代码；未改变`ember/**`。

| 框架 | 输出token/s | 批次秒 | TTFT均值ms | TTFT P99ms | 请求平均ITL均值ms | 内容间隔P99ms | 最大间隔ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ember | 849.407 | 2.411 | 1057.789 | 1208.867 | 10.369 | 39.465 | 44.505 |
| SGLang | 804.282 | 2.546 | 1105.382 | 1416.729 | 11.238 | 132.788 | 280.171 |
| vLLM0.33.0 | 898.084 | 2.280 | 751.134 | 1126.458 | 11.928 | 208.742 | 268.816 |

吞吐分子统一为每组2048个usage输出token；分母统一从最早请求发出到最后收到SSE packet，包含批次排空。请求平均ITL是每请求首末内容跨度除以输出token数−1的统计；尾部分位数使用有效SSE内容chunk间隔，不能当GPU kernel耗时。AIPerf原始输出token/s约848.33/803.14/896.77，因计时边界与上表略有差异，报告不混用。

## 输出与计时复核

48条请求全部成功，每条输入512、输出128，finish_reason/usage/[DONE]完整；每组2048个内容chunk、2032个相邻内容间隔。三框架输出文本及重新分词后的token ID全部与comparison-v2对应历史参考一致。Ember各rank LOAD零capture，生产源码/Runtime身份前后相同。新增CPU检查确保按prompt关联参考，避免按完成顺序错配。

直接从raw SSE重算TTFT、P99和全批测量区间，与导出一致。16条请求发出跨度分别为Ember0.600ms、SG2.320ms、vLLM0.524ms，无法解释几十到数百毫秒的尾部差异。

基本SLO（TTFT≤2秒、请求平均ITL≤30ms）三组均16/16达标。补充观察：最大内容间隔超过100ms的请求，Ember0/16、SG12/16、vLLM12/16；SG/vLLM长间隔集中于第2–5/6个token附近，首→次间隔均值分别约157/172ms，Ember约33ms。因此vLLM较早出首token并不意味着整条流更平稳；这些数据不单独证明prefill或通信的具体kernel因果。

## 启动配置与资源

- Ember：既有comparison-v2归档LOAD、chunk128和全部累计优化，24GiB物理显存预算，原生HTTP适配层。
- SG：同一冻结正常SG源码，chunk2048、mixed-chunk、正常通信路径，prefill图关闭，mem-fraction-static0.6、max-total-tokens262144。
- vLLM0.33.0：已安装环境，native、max-num-seqs64、max-num-batched-tokens2048、gpu-memory-utilization0.4，默认通信/编译路径。
- Ember/SG：Torch2.14.1+cu130、Transformers5.19.0、FlashInfer0.7.4；vLLM：Torch2.14.0+cu130、Transformers5.20.2、FlashInfer0.7.2.post1。完整参数和版本见各`server.json`，本次不报告未采集的实际峰值显存。

## 证据与复现

服务器原始目录：`experiments/runs/benchmark-balanced-c16-20261208/`，重点为`results.json`、`raw-audit.json`、`report/summary.{json,md}`、`cleanup.json`和各框架`client/measure/profile_export_raw.jsonl`、`output-check.json`。本地证据归档：`experiments/results/benchmark-balanced-c16-20261208/artifacts.tar.gz`。入口为[benchmark compare](../../benchmarks/compare.py)，配置/命令见[README](../../benchmarks/README.md)。

本次复用reserve `r_b77081e892dd4acdbf597e8dbadc5539`（GPU4–7，2026-12-08 14:00–18:00北京时间），无新claim。三组作业均已清理，scheduler复核四卡进程为空，原reserve及后续预约保留。

边界：每组只有一波16条请求、约2.3–2.5秒，只代表该短批次，不等于长期稳态/饱和吞吐或稳定尾延迟估计；TTFT P99仅16个样本。不同框架采用各自已验收环境/执行策略和不同显存预算，尚非等资源容量实验；Ember LOAD与SG/vLLM native只在Ready后的服务期比较，不混作启动或SAVE/LOAD优化结论。不从HTTP结果外推GPU算子差距、其他负载或通用排名。
