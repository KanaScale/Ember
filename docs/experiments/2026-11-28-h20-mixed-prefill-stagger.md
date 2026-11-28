# 错峰到达的长短混合请求（2026-11-28）

在 h20 GPU 6 上，以 `codex/chunk-prefill` 的 `c5e52c6`、Qwen3-1.7B BF16、FlashInfer decode 运行 `mixed_prefill_suite --pairs 3 --prefill-chunk-size 16 --stagger-ms 10`。每个独立进程先预热一组长短请求，再测长请求先提交、短请求约 10 ms 后提交的一组；六次运行依次按 full→chunk、chunk→full、full→chunk 配对。每路生成 8 token，长 prompt 为 51 token，KV block size 16、max context 64、32 个 KV blocks。

[原始摘要](../../experiments/results/h20-2026-11-28-mixed-prefill-stagger10/summary.json)与同目录的逐轮 stdout/stderr 已保存。`all_passed=true`，六次输出均通过参考 token 与 KV 释放检查；三个 chunk 测量均有 3 次 chunk/decode 同轮交错。实际提交间隔：full 为 10.49–10.54 ms，chunk 为 10.90–10.94 ms。

| 路径 | 长请求 TTFT 中位数 | 短请求 TTFT 中位数 | 短请求完成时间中位数 |
| --- | ---: | ---: | ---: |
| 整段 prefill | 17.8 ms | 24.9 ms | 150.8 ms |
| 16-token chunk | 135.3 ms | 25.2 ms | 217.3 ms |

三组配对差值（chunk 减整段）：长请求 TTFT 增加 117.5、116.5、117.6 ms；短请求 TTFT 分别变化 +0.2、−0.7、+0.6 ms；短请求完成时间增加 66.5、61.7、68.0 ms。10 ms 错峰没有让当前 chunk 路径得到稳定的短请求首 token 收益，却继续付出明显的长请求和完整响应成本。与[同时到达的结果](2026-11-27-h20-chunk-prefill.md#交替顺序的重复测量)相比，两组各自的绝对延迟包含不同到达时序，不应直接作为策略差值；判断依据是本组内的交替配对。

本次使用即时 claim `c_7f3a74159287411a9450789ebd2180d9`，GPU 6，2026-11-28 10:37:58–10:39:29 北京时间，实验结束后已释放。下一步对预热后的 full/chunk forward 与 decode 做同步分段计时，定位多次 PyTorch forward 的成本。该诊断会改变端到端延迟，只能用于阶段归因；若主要成本来自 chunk attention，可优先评估成熟的 paged prefill 算子。
