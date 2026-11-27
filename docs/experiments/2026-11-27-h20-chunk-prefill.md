# 分块 prefill 的首轮 GPU 验证（2026-11-27）

在 h20 的 GPU 6 上，以 `codex/chunk-prefill` 分支提交 `26003cf`、Qwen3-1.7B BF16 和 FlashInfer 运行 `batch_suite --boundary --prefill-chunk-size 16`。配置为 KV block size 16、max context 64、32 个 KV blocks。测试包含跨 KV 页的长 prompt、三个相同长请求，以及长短混合请求。

[原始摘要](../../experiments/results/h20-2026-11-27-chunk-prefill-boundary-16/summary.json)的 `all_passed=true`：Hugging Face 两组参考、eager、原生 CUDA Graph、Foundry SAVE 和独立进程 LOAD 六个阶段均成功。四种 Ember 路径的输出 token 与参考一致；每种路径都执行了 17 个 chunk prefill step，结束后 31 个可用 KV blocks 全部归还。原生 Graph、SAVE 和 LOAD 都使用了 decode Graph replay，LOAD 的 replay bucket 计数为 batch 1: 8 次、batch 2: 2 次、bucket 4: 1 次。测试前，服务器同一代码快照的 20 个 CPU 单元测试也全部通过。

首轮 batch 测试验证了正确性和跨进程恢复。GPU claim `c_f96f29cd04c44f7095dca90a4a569687` 于北京时间 16:29 领取，16:35 释放。日志保存在[结果目录](../../experiments/results/h20-2026-11-27-chunk-prefill-boundary-16/)。

## LOAD→HTTP 并发与初步性能

随后用同一 archive，在新进程 LOAD 后启动 HTTP 服务，并发发送四个 51-token 长 prompt、每个生成 4 token。[HTTP 原始结果](../../experiments/results/h20-2026-11-27-chunk-prefill-boundary-16/http-chunk-16/http_batch.json)的 `passed=true`：四路输出均与 Hugging Face 参考一致，实际发生了 batch 2/3 调度及 bucket 4 Graph replay，`chunk_prefill_steps` 增加 16 次。服务已自动关闭。

同卡继续运行一次 `profile_suite --workload long --tokens 8 --prefill-chunk-size 16`。四种模式在 warmup 和 measured 组均得到相同输出，[原始摘要](../../experiments/results/h20-2026-11-27-chunk-prefill-profile-long/summary.json)的 `all_passed=true`。每组为四个并发长 prompt，以下是 measured 组均值：

| 模式 | TTFT | TPOT | 输出速率 | Engine 构造 |
| --- | ---: | ---: | ---: | ---: |
| eager | 304.5 ms | 25.1 ms | 62.8 token/s | 2.81 s |
| 原生 Graph | 358.5 ms | 12.4 ms | 70.3 token/s | 3.15 s |
| Foundry SAVE | 301.0 ms | 11.1 ms | 82.5 token/s | 11.64 s |
| Foundry LOAD | 310.3 ms | 13.8 ms | 75.8 token/s | 3.46 s |

同负载此前的[整段 prefill 单次测量](2026-11-27-h20-full-prefill.md)为 TTFT 44–46 ms、输出速率 161–282 token/s；本次 chunk 路径明显较慢，值得优先定位。目前 chunk 使用 PyTorch attention，每个请求重复执行多个 forward；这只是不同时间的单次探索数据，不能据此确定性能差异的全部原因或做稳态结论。LOAD 阶段的 kernel binary 导入为 1.21 s，Graph build 为 0.13 s；这些是分段墙钟时间，不能直接相加为完整启动耗时。

HTTP 与 profile 使用 GPU claim `c_4c32b4b2ed5b4148a17e28e8288b5a3f`，北京时间 16:46 领取、16:49 释放。下一步是同卡重复配对测量、记录长短混合请求的等待时间，再决定是否优先接入 FlashInfer prefill 或调整调度。

## 长短混合请求

`mixed_prefill_profile.py` 以长 prompt 在前、短 prompt 在后同时提交，两者均生成 8 token。每个进程先执行一组预热，再测一组；使用 FlashInfer decode，对比整段 prefill 和 16-token chunk prefill。[预热后的原始结果](../../experiments/results/h20-2026-11-27-mixed-prefill/)均通过参考 token 检查，且结束后 KV blocks 全部释放。

| 路径 | 长请求 TTFT | 短请求 TTFT | 短请求完成时间 | 同轮 chunk + decode |
| --- | ---: | ---: | ---: | ---: |
| 整段 prefill | 21.8 ms | 44.1 ms | 198.6 ms | 0 |
| 16-token chunk | 136.2 ms | 35.5 ms | 229.7 ms | 3 |

chunk 路径确实让短请求在长请求仍在 prefill 时继续 decode；本次短请求首 token 较早，但完整响应较慢。长请求的 TTFT 也显著增加。这里每条路径只有一个预热后的测量组，不能据此确定稳定的公平性收益。尚需在同卡多次交错运行、改变请求到达顺序与 chunk size，并同时观察 TTFT 分布和整体吞吐。

首次无预热的[原始结果](../../experiments/results/h20-2026-11-27-mixed-prefill/)也保留，但包含首次执行开销，不用于上表比较。混合实验的 GPU claims `c_64b40bc1415e45e29d17a0c4351772a3` 与 `c_29510df3906d4b82b57dd8bbe45d4470` 均已于北京时间 16:57 前释放。

### 交替顺序的重复测量

为检查上述单次差异，随后在同一张 GPU 6 上运行三组独立进程配对实验，每个进程先预热，再测同一长短混合请求；执行顺序依次为 full→chunk、chunk→full、full→chunk。[16-token 原始摘要](../../experiments/results/h20-2026-11-27-mixed-prefill-paired3/summary.json)的六次运行全部通过。

| 路径 | 长请求 TTFT 中位数 | 短请求 TTFT 中位数 | 短请求完成时间中位数 |
| --- | ---: | ---: | ---: |
| 整段 prefill | 18.5 ms | 36.6 ms | 169.0 ms |
| 16-token chunk | 143.6 ms | 37.9 ms | 240.7 ms |

三组配对差值（chunk 减整段）中，短请求 TTFT 分别增加 1.4、0.3、6.8 ms，完整响应增加 71.7、66.3、102.9 ms；长请求 TTFT 增加 125.0、117.6、145.8 ms。因而前一组单次实验中短请求 TTFT 降低 8.6 ms 的现象没有在此重复。chunk 与 decode 交错执行的次数在每次 chunk 测量中仍为 3，但当前 16-token 策略在这个同时到达的负载下没有显示延迟收益。GPU claim `c_163da0f572bb430daaae9c804e5b1322` 于北京时间 17:00 领取、17:04 释放。

再用相同方法测 8-token chunk，[原始摘要](../../experiments/results/h20-2026-11-27-mixed-prefill-paired3-chunk8/summary.json)的六次运行同样全部通过。短请求 TTFT 的三组配对差值为 −0.3、−1.6、−0.7 ms，但完整响应分别增加 122.7、116.1、124.0 ms；长请求 TTFT 分别增加 231.7、230.4、232.3 ms。每次测量都有 6 个同轮 chunk + decode 步骤。GPU claim `c_0ec3898d92ea44dd9033edd7c7de2cff` 于北京时间 17:05 领取、17:07 释放。

这两个 chunk size 都实现了执行交错，但在当前同时到达、一个 51-token 长请求加一个短请求的负载下，完整响应和长请求 TTFT 的代价明显高于短请求首 token 的收益。现有 chunk 计算使用多次 PyTorch SDPA forward；下一步应先定位每个 chunk 的计算与调度开销，并测试短请求在长 prefill 已开始后到达的场景，再决定是否接入 FlashInfer prefill。不能把当前交错能力直接解释为公平性或吞吐提升。
