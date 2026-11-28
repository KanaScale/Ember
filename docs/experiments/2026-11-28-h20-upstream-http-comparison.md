# 上游服务统一 HTTP 边界初查（2026-11-28）

为消除先前 vLLM 进程内流式计时与 SGLang HTTP 计时的边界差异，扩展 [`sglang_http_stream_profile.mjs`](../../experiments/sglang_http_stream_profile.mjs)，用同一个本机 Node 客户端通过 SSH 本机端口转发读取两者的 SSE 流。vLLM 0.33.0 使用 `/v1/completions` 与 `return_token_ids=true`，SGLang 0.5.23 使用 `/generate`；两者均记录客户端发起请求至每个 SSE token 到达的时间。vLLM 的流式 `token_ids` 是增量数组，SGLang 的 `output_ids` 是累计数组。vLLM 字段依据[固定版本的官方协议说明](https://docs.vllm.ai/en/v0.33.0/serving/online_serving/openai_compatible_server/)和服务器安装包源码核对。

两服务分别在 h20 GPU 6 独占运行，使用同一 Qwen3-1.7B BF16 快照、51-token 长 prompt、5-token 短 prompt、10 ms 客户端错峰、每请求 8 个贪心 token。客户端每次先热身一组，再测三组，并校验长、短请求的完整输出 token IDs。vLLM 配置 `max_model_len=64`、`max_num_seqs=4`、`max_num_batched_tokens=64`、`gpu_memory_utilization=0.15`、eager、禁用 prefix cache；SGLang 配置 `context_length=64`、`max_running_requests=4`、`chunked_prefill_size=64`、`mem_fraction_static=0.15`、FlashInfer、禁用 radix cache 与 CUDA Graph。框架的调度、KV 配额与服务实现仍不同，因此统一客户端边界只解决一种测量口径差异。

服务顺序为 vLLM A → SGLang B → vLLM C。SGLang B 在同一进程内连续运行两组，每组三轮。每次切换前停止前一服务、确认 GPU 6 无进程；所有服务结束后释放 claim。各行是三轮中位数，完整逐请求时间与服务日志见结果目录。

| 服务与顺序 | 实际错峰 | 长 TTFT | 短 TTFT | 长完成 | 短完成 | 原始结果 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| vLLM A | 10.02 ms | 72.28 ms | 86.05 ms | 144.60 ms | 155.88 ms | [摘要与日志](../../experiments/results/h20-2026-11-28-vllm-upstream033-http-stagger10-3runs/summary.json) |
| SGLang B，首组三轮 | 10.03 ms | 94.76 ms | 85.04 ms | 164.89 ms | 162.29 ms | [摘要与日志](../../experiments/results/h20-2026-11-28-sglang-upstream0523-http-alternating-stagger10-3runs/summary.json) |
| SGLang B，同进程再三轮 | 10.03 ms | 93.46 ms | 83.74 ms | 163.69 ms | 160.56 ms | [摘要](../../experiments/results/h20-2026-11-28-sglang-upstream0523-http-alternating-stagger10-repeat3runs/summary.json) |
| vLLM C | 10.02 ms | 68.98 ms | 84.02 ms | 148.58 ms | 138.71 ms | [摘要与日志](../../experiments/results/h20-2026-11-28-vllm-upstream033-http-alternating-stagger10-repeat3runs/summary.json) |

所有 12 组测量均通过完整 8-token 校验。SGLang B 的长请求 TTFT 为 93–95 ms，而此前[同配置但另一次启动](2026-11-28-h20-sglang-baseline.md)的三轮中位数为 60.60 ms。该差异远大于本轮服务内重复的波动；当前没有足够的 GPU 时钟、系统负载和服务器内部阶段计时证据解释原因。不能据此宣称某框架稳定更快，或将差异归因于具体算子。vLLM A 与 C 的短请求完成时间也相差约 17 ms，表明调度形态和运行顺序仍需检查。

这是 **vLLM→SGLang→vLLM 的部分交替**，尚未完成对称的多轮服务配对，也没有 Ember 的同边界 HTTP 数据。后续应记录 GPU 时钟和其他进程、服务内部排队/执行时间，固定服务预热条件，再完成交替配对；Ember 需加同一客户端接口后才能进入服务级排名。SGLang 原生日志出现短请求 prefill 时长请求仍在运行，但这一配置关闭混合 chunk，不可用来判断混合 forward 次数。

本轮使用 GPU 6 claim `c_8424792cf1354b25b2a2128221eace59`（北京时间 18:21:36–18:27:29），服务停止并确认设备无进程后已释放。服务器仅监听 h20 本机回环地址，客户端经 SSH 转发访问。
