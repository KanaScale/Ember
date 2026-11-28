# 长短混合请求的同步分段计时（2026-11-28）

在[10 ms 错峰配对实验](2026-11-28-h20-mixed-prefill-stagger.md)显示当前 chunk 策略没有稳定延迟收益后，继续在 h20 GPU 6、Qwen3-1.7B BF16 和 FlashInfer decode 上各运行一次 full 与 16-token chunk 的诊断。基础代码为 `c5e52c6`，实验入口增加 `--sync-profile`：预热完成后，分别在 `model.prefill`、`model.prefill_chunk` 和 `graphs.execute` 调用前后执行 `torch.cuda.synchronize()`，记录墙钟时间和 token 数。[full 原始数据](../../experiments/results/h20-2026-11-28-mixed-prefill-sync/full.json)与 [chunk 原始数据](../../experiments/results/h20-2026-11-28-mixed-prefill-sync/chunk.json)均通过输出及 KV 回收检查。

| 测量组 | prefill 调用 | prefill 同步墙钟总和 | decode 调用 | decode 同步墙钟总和 |
| --- | ---: | ---: | ---: | ---: |
| 整段 prefill | 2 次（51、5 token） | 42.0 ms | 7 次（batch 2） | 149.8 ms |
| 16-token chunk | 5 次（长请求 4、短请求 1） | 96.4 ms | 10 次（batch 1/2） | 180.7 ms |

长请求单独看，整段 51-token prefill 为 19.7 ms；chunk 分成 16+16+16+3 token 四次调用，依次为 17.5、20.4、20.7、20.7 ms，合计 79.2 ms。chunk 路径还在长请求 prefill 期间执行了 3 次单请求 decode。这个调用次数和耗时足以解释为什么当前交错并未形成明显的短请求收益，支持优先减少独立模型 forward 次数，而非继续缩小 chunk。

这些数据**只用于阶段定位**：每次调用前后同步 GPU 会改变调度节奏和端到端延迟；计时包含 Python 发射与 GPU 完成时间，也没有拆出 attention 的 KV gather、mask、SDPA。只有一组诊断，不能把 79.2−19.7 ms 全部归因于某个算子。下一步针对成熟 paged prefill / 混合 prefill-decode 路径做接口验证，同时保留当前 PyTorch 路径作为正确性参照。

即时 claim `c_6e4b61c1b0db485cbc4d41c5f4278c58` 在 GPU 6 上使用时间为 2026-11-28 10:42:55–10:43:34 北京时间，运行结束后已释放。
