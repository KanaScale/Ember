# EP 不同并发三框架启动与吞吐（2026-12-12）

Qwen3-30B-A3B BF16，h20 H20 GPU0–3，TP1×EP4。Ember 使用当前完整累计优化与 `ep-vocab-shard-20261211/archive-vocab-shard-v2` SAVE 归档：完整 fused prefill、attention DP、设备 relay、精确路由、小行数专家、执行融合、输入打包、页表计划复用、词表分片、启动/H2D 流水和 5ms 接纳窗口均开启。SGLang 1.0.0、vLLM 0.35.0 使用独立安装和原生 EP 服务；版本均与本日官方稳定发布一致（[SGLang](https://github.com/sgl-project/sglang/releases/tag/v1.0.0)、[vLLM](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)）。

每个服务配置顺序启动一次，服务器本机 `perf_counter_ns` 测 Popen→health Ready；随后一次16-token预热，再依次提交 C1、C4、C16，各请求输出128 token。每档吞吐为全部输出 token 除以最早请求提交至最后请求完成的墙钟；C16 的16条提示带不同后缀。服务配置保持固定，C16 超过常驻上限时由框架自身排队。

| 服务配置 | 常驻请求上限 | Popen→Ready | C1 | C4 | C16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ember 完整累计 LOAD | 4 | 10.731 s | 181.352 | 648.046 | 676.323 |
| SGLang 原参数 | 4 | 228.994 s | 185.873 | 623.170 | 551.406 |
| vLLM 原参数 | 每DP副本4，合计约16 | 62.254 s | 167.512 | 533.047 | 1085.047 |
| SGLang 容量对照 | 16 | 229.602 s | 185.516 | 620.896 | 1873.875 |
| vLLM 容量对照 | 每DP副本1，合计约4 | 115.771 s | 168.483 | 506.624 | 508.222 |

吞吐单位均为输出 token/s。C1 SGLang略高于Ember；C4 Ember较同配置 SGLang 高4.0%，较原参数 vLLM 高21.6%。C16 的结论取决于常驻容量：四槽 Ember 为676.323，四槽 SGLang/vLLM 为551.406/508.222；SGLang放宽到16槽达到1873.875，原参数vLLM达到1085.047。本轮 Ember `--ep-attention-dp` 尚限定 `max_batch<=4`；随后已[扩展至十六常驻请求并重测](2026-12-12-ep-max-requests16.md)。两组容量对照在发现首轮配置差异后补测，未改模型或每请求输出长度。

五个有效服务均返回对应档次的128/512/2048个输出 token，源码和 Runtime 身份在每个实验内前后一致，服务器 HEAD 为 `b95805039828cc7091abbbb8705f81e63eac64b3`，原有 dirty 工作保留。Ember 四 rank LOAD 均零 capture；最新归档 `complete.json` SHA256 为 `0efc4bdac1826630fffcece5b7dedafea9d2812023599d4ee4f76cd86257b52e`。原始命令、环境、请求计时、输出、身份和清理记录在数据盘 `experiments/runs/ep-concurrency-three-way-20261212/` 与 `ep-concurrency-capacity-control-20261212/`；入口为 [三框架脚本](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_concurrency_three_way.py)和[容量对照](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_concurrency_capacity_control.py)。两次 GPU0–3 claim 均在作业完成后释放，本任务进程清空。

边界：每服务配置仅启动、测量一次；并发档位在同一进程内顺序运行，启动时间不是每档独立重启的均值。Ember LOAD 读取持久化归档，另两组正常加载权重；外部框架缓存与JIT已由先前实验预热。不同框架的文本输出和专家路由不保证相同，比较的是相同模型、输入、输出 token 数与请求范围下的服务吞吐。C16 容量对照改变了 SGLang/vLLM 的常驻上限，不能将其增幅归因于单步 kernel；vLLM 每DP副本的上限与 Ember/SGLang 全服务上限口径不同。
