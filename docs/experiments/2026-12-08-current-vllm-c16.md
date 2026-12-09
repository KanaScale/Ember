# 当前 Ember 与最新稳定版 vLLM 同机 C16 对照

2026-12-08：当前 Ember **932.231 token/s**，vLLM 0.35.0 **896.124 token/s**，Ember 高 **4.03%**；平均 TTFT 慢 **305.041ms**。请求完成时间 P99 和整个请求期的流式长间隔改善，稳定 decode 尾部接近。当前 C16 吞吐已超过本轮 vLLM，平均首 token 响应仍落后。

## 版本与配置

北京时间23:14核实 [GitHub正式发布](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)，23:17 runner再核实 [PyPI](https://pypi.org/project/vllm/)：最新稳定版均为0.35.0，已安装环境正是该版本，无需升级。原0.34环境保留。vLLM使用Torch2.14.0、FlashInfer0.7.6.post1、transformers5.22.2；Ember使用Torch2.14.1+cu130、FlashInfer0.7.4、transformers5.19.0。

假设：decode通信融合与空闲接纳合批后的吞吐收益，能在新一轮同机HTTP对照中保持。Qwen3-32B BF16、H20 GPU0–3/TP4，16条相同跨框架prompt，512输入/128输出，C16单波，greedy/ignore EOS。依次Ember、vLLM各一次新进程，无请求预热、无profile；Ready后由h20本机AIPerf0.14.0采集SSE与单调时钟。

Ember复用 `decode-reduce-norm-c16-20261208/archive` LOAD，启用decode通信融合、16请求合批、chunk128和4ms空闲接纳窗口；mixed预算0，统一mixed前向关闭。vLLM正常原生启动，max-model-len4096、max-num-seqs64、max-num-batched-tokens2048、gpu-memory-utilization0.4，未关闭其融合或自定义通信。请求吞吐不包含两者启动时间。

## 结果

| 指标 | Ember | vLLM 0.35.0 |
|---|---:|---:|
| 输出吞吐 token/s | 932.231 | 896.124 |
| 整波请求窗口 s | 2.196882 | 2.285398 |
| 平均 TTFT ms | 1059.848 | 754.807 |
| TTFT P99 ms | 1060.373 | 1130.933 |
| 请求完成时间 P99 ms | 2195.140 | 2284.949 |
| 内容间隔 P50 ms | 8.888 | 9.100 |
| 内容间隔 P99 / 最大 ms | 10.261 / 12.594 | 209.275 / 269.351 |
| 全部首token后内容间隔 P99 / 最大 ms | 9.929 / 11.536 | 9.841 / 10.456 |
| Ready / 请求峰值 / 结束后3秒 GiB每卡 | 17.744 / 18.371 / 18.371 | 39.031 / 39.197 / 39.197 |

吞吐统一按实际2048个输出token除以“首请求开始至最后SSE包到达”的服务器单调时钟窗口计算。AIPerf自带吞吐为930.570/894.902 token/s，其窗口不同，不能与上述usage口径交叉比较。

vLLM首token分散在109.249–1130.983ms，Ember集中在1059.229–1060.415ms。因此vLLM平均TTFT更好，Ember最后一批首token更早、整波结束也更早。Ember窗口实际等待0.092ms即凑齐16请求，随后127次decode均为batch16；不能把305ms平均TTFT差异解释为4ms窗口的直接等待成本。

原始流里两组每请求均有128个非空内容chunk。vLLM有25个超过50ms的间隔，全部在所有请求首token到齐之前结束；Ember没有。排除入场阶段后，稳定内容间隔P99约9.9ms，vLLM甚至略低，不能将209→10ms的全程P99改善解释为稳定decode kernel快了20倍。时间分布与入场阶段prefill/decode交错相符，精确GPU因果需另做执行轨迹，当前未加profile。

## 验证与证据

32条请求文本和重新分词token ID全部匹配参考，SSE结束标记、usage和请求数均通过；Ember四rank零capture。原始SSE独立重算、normalized重建和NVML采样重建一致，生产身份前后相同。本轮不修改生产代码。

执行目录为服务器 `/home/kanascale/Ember`，HEAD `a91a1bc`加累计dirty源码，115份Ember/benchmark Python源码本地与服务器一致。证据在 `experiments/runs/current-vllm-c16-20261208/`，含官方版本查询、源码manifest、两组原始流/命令/环境/输出校验/显存、`analysis.json`与清理记录；本地副本及运行、分析脚本在 `experiments/results/current-vllm-20261208/`。

有效GPU预约 `r_e932d2c1b45842b191d4f726b581bb60`覆盖本轮，任务进程已清理，无新claim，保留reserve。

边界：各一次C16短波次只能确认本轮趋势，不能外推持续流量、长输出或其他并发的通用领先；P99来自16条请求。HTTP内容间隔包含执行、回收、发布和客户端接收，不等于GPU kernel耗时；全部首token后的统计是较窄窗口。依赖环境和KV预留策略各沿用已验收配置，显存数字不是同容量极限对照。
