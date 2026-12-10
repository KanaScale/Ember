# 最新稳定版三框架 C16 对照

结论：SGLang 1.0.0异常复核800.82、vLLM 0.34.0为885.54、既有Ember为849.41 token/s；Ember对SG **+6.07%**、对vLLM **-4.08%**。Ember内容间隔P99更低，vLLM首token更早。旧环境、旧结果均保留，后续默认测试准备时核实的最新稳定版。

## 配置与结果

2026-12-08核实官方最新稳定版：[SGLang 1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0)、[vLLM 0.34.0](https://github.com/vllm-project/vllm/releases/tag/v0.34.0)，安装前及运行前与PyPI再次核对。Qwen3-32B BF16，H20 GPU4–7/TP4，context4096，固定同批16条不同prompt，每条512输入/128输出，C16一波，greedy/ignore_eos。AIPerf0.14.0同机loopback Completions，额外请求预热为零，保留框架自带启动预热。计时从首请求发出到末SSE packet，启动/JIT/capture在Ready之前的部分不计入；Ready后的首次使用准备仍计入TTFT。Ember复用[上轮结果](2026-12-08-benchmark-balanced-c16.md)，本次不重测Ember。

| 框架/轮次 | 输出token/s | 整批秒 | TTFT均值ms | TTFT P99ms | 请求平均ITL均值ms | 内容间隔P99ms |
|---|---:|---:|---:|---:|---:|---:|
| Ember（沿用上轮） | 849.41 | 2.411 | 1057.79 | 1208.87 | 10.369 | 39.47 |
| SGLang 1.0.0（异常复核，新进程） | 800.82 | 2.557 | 1115.85 | 1428.71 | 11.242 | 133.29 |
| vLLM 0.34.0 | 885.54 | 2.313 | 781.80 | 1156.35 | 11.940 | 208.66 |
| SGLang 1.0.0（首次使用，保留） | 240.05 | 8.532 | 7090.98 | 7403.96 | 11.237 | 133.80 |

旧SGLang冻结源码804.28→新版复核800.82（-0.43%）；vLLM0.33.0的898.08→0.34.0的885.54（-1.40%）。本轮没有看到版本升级带来明确吞吐收益。

## 首次使用异常复核

先按计划各跑一次。SG首轮TTFT均值7.091秒、吞吐240.05，出词后平均ITL仍为11.237ms，与旧版11.238ms接近；日志将额外等待定位到第一批prefill完成之前。为检查首次使用因素，原样新启一个SG进程，只复测一波，不改变参数、不复用模型KV。保留磁盘编译缓存后TTFT变为1.116秒、吞吐800.82；额外约5.98秒等待未重现。首轮完整保留，不以复测覆盖。结果支持首次使用的一次性准备因素，未对具体kernel/JIT/CPU路径作插桩归因；不能把首轮240.05解释为持续decode吞吐退化。

新增共48条请求（SG两波、vLLM一波）均正常完成，每条usage128、finish_reason=length、[DONE]齐全；文本及重新分词token ID全部与历史参考一致。原始SSE独立重算TTFT、P99及全批区间，与导出一致。各新组请求发出跨度0.71–0.81ms；SG复核/vLLM仍各12/16请求有超过100ms的内容间隔，Ember上轮0/16。基本SLO（TTFT≤2s、请求平均ITL≤30ms）新版两组正式对照各16/16通过，SG首次使用0/16。

## 环境与入口

- 新环境分别为`/data/nvme2/kanascale/envs/sglang-upstream-1.0.0`和`vllm-upstream-0.34.0`；官方wheel及依赖通过本地下载上传、两端SHA256校验，`uv pip check`均通过。旧环境不变。
- SG：Torch2.14.1、Transformers5.19.0、FlashInfer0.7.4；vLLM：Torch2.14.0、Transformers5.22.2、FlashInfer0.7.3。
- 保留上一轮CLI资源/调度设置：SG chunk2048、mixed-chunk、max-running64、mem-fraction0.6、max-total-tokens262144、FlashInfer、decode full graph、prefill图关闭；vLLM max-seqs64、max-batched-tokens2048、gpu-memory-utilization0.4，其余使用新版本原生默认行为。新环境不继承旧SG环境中的Foundry相关overlay及TORCHDYNAMO_DISABLE等历史限制；本轮是新版原生安装对照，不是逐个依赖/环境变量的消融。
- [compare入口](../../benchmarks/compare.py)默认读取[版本配置](../../benchmarks/configs/baselines.json)，运行前核验实际安装与PyPI最新版本，不符合则停止准备；`--historical-baselines`仅用于明确的旧版复现。规则已写入[AGENTS](../../AGENTS.md)。[用法](../../benchmarks/README.md)。
- 本任务仅改benchmark和文档；两个新run的Ember源码/Runtime身份前后完全一致。服务器29项CPU检查通过；Windows本地两个HTTP回环检查受沙箱权限限制后在服务器通过。

## 证据

服务器`experiments/runs/benchmark-latest-c16-20261208/`包含SG/vLLM首轮、`raw-audit.json`、`upstream-versions.json`、`comparison-with-ember/`；异常复核位于`benchmark-latest-c16-20261208-sg-recheck/`。重点为各组`server.json`、`client/normalized.json`、`client/measure/profile_export_raw.jsonl`及`output-check.json`。本地完整小型证据包`experiments/results/latest-baselines-20261208/results.tar.gz`。

安装锁、wheel SHA256清单、完整依赖及安装日志保留在服务器`/data/nvme2/kanascale/Ember/maintenance/latest-baselines-20261208/`。复用reserve `r_1e040be9d20241aa93e7598c4a624bfc`（北京时间2026-12-08 18:00–19:00）；无新claim，全部任务进程已清理，scheduler复核GPU4–7为空，reserve保留。

边界：每组一波，仅SG因异常增加一次新进程复核；Ember使用上轮结果，并非三框架同一时段重测。短批次约2.3–2.6秒和16个TTFT样本不代表长期稳态/稳定尾分位数。各框架显存预算、默认策略和依赖不同，本次未采集实际峰值显存，不能作等资源容量或严格版本因果结论；SSE间隔不等于GPU kernel耗时。新版本初次请求准备需与已有缓存对照同时保留，未据此声称通用性能排名。
