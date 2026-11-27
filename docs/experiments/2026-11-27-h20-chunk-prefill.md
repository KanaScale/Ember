# 分块 prefill 的首轮 GPU 验证（2026-11-27）

在 h20 的 GPU 6 上，以 `codex/chunk-prefill` 分支提交 `26003cf`、Qwen3-1.7B BF16 和 FlashInfer 运行 `batch_suite --boundary --prefill-chunk-size 16`。配置为 KV block size 16、max context 64、32 个 KV blocks。测试包含跨 KV 页的长 prompt、三个相同长请求，以及长短混合请求。

[原始摘要](../../experiments/results/h20-2026-11-27-chunk-prefill-boundary-16/summary.json)的 `all_passed=true`：Hugging Face 两组参考、eager、原生 CUDA Graph、Foundry SAVE 和独立进程 LOAD 六个阶段均成功。四种 Ember 路径的输出 token 与参考一致；每种路径都执行了 17 个 chunk prefill step，结束后 31 个可用 KV blocks 全部归还。原生 Graph、SAVE 和 LOAD 都使用了 decode Graph replay，LOAD 的 replay bucket 计数为 batch 1: 8 次、batch 2: 2 次、bucket 4: 1 次。测试前，服务器同一代码快照的 20 个 CPU 单元测试也全部通过。

本次只验证了 batch 路径的正确性和跨进程恢复；尚未验证 HTTP 并发、prefill 与 decode 的公平性，也没有进行可比较的性能测量。GPU claim `c_f96f29cd04c44f7095dca90a4a569687` 于北京时间 16:29 领取，16:35 释放。日志保存在[结果目录](../../experiments/results/h20-2026-11-27-chunk-prefill-boundary-16/)。
