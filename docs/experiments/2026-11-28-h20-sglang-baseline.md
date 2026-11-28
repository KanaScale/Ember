# SGLang 0.5.23 流式基线与混合 chunk 检查（2026-11-28）

在 h20 GPU 6 上建立独立 Python 3.12 环境 `/home/kanascale/ember-baselines/envs/sglang-upstream-0.5.23`，按 [SGLang 官方安装说明](https://github.com/sgl-project/sglang/blob/main/docs/docs/get-started/install.mdx)安装固定的 SGLang 0.5.23 与 PyTorch 2.14.1+cu130。`sglang.__file__` 位于该环境的 `site-packages`，未使用 Foundry fork。模型仍为 Qwen3-1.7B BF16 快照 `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`。

服务只监听 h20 的 `127.0.0.1:31883`，通过 SSH 本机端口转发由仓库的 [`sglang_http_stream_profile.mjs`](../../experiments/sglang_http_stream_profile.mjs)调用 SGLang 原生 `/generate` SSE 接口。客户端先热身一组，然后运行三组 10 ms 错峰的长、短 prompt；每请求 8 个贪心 token，完整序列均与已有 vLLM 基线一致。服务设置 `context_length=64`、`max_running_requests=4`、`mem_fraction_static=0.15`、禁用 radix cache 与 CUDA Graph，使用 FlashInfer attention。这样可检查 SGLang 的原生调度路径，但 HTTP/SSH 客户端计时与前述 vLLM 进程内计时边界不同，不能直接排名。

首次客户端使用 Windows 普通定时器，实际错峰为 16–21 ms；[原始记录](../../experiments/results/h20-2026-11-28-sglang-upstream0523-stagger10-3runs/summary.json)仅作计时器诊断。改用高精度事件循环计时后，四种配置的实际错峰中位数均为 10.02–10.03 ms。以下数值是三轮客户端中位数，每个结果目录均保存逐请求 token IDs 和完整 SSE 到达计时。

| chunked prefill 上限 | 混合开关 | 长请求 TTFT | 短请求 TTFT | 短请求完成时间 | 原始结果 |
| ---: | --- | ---: | ---: | ---: | --- |
| 64 | 关闭 | 60.60 ms | 65.12 ms | 150.19 ms | [摘要](../../experiments/results/h20-2026-11-28-sglang-upstream0523-stagger10-precise-3runs/summary.json) |
| 64 | 开启 | 65.21 ms | 69.87 ms | 154.51 ms | [摘要](../../experiments/results/h20-2026-11-28-sglang-upstream0523-mixed-chunk-stagger10-3runs/summary.json) |
| 16 | 关闭 | 124.80 ms | 114.02 ms | 200.66 ms | [摘要与服务日志](../../experiments/results/h20-2026-11-28-sglang-chunk16-baseline-stagger10-3runs/summary.json) |
| 16 | 开启 | 124.37 ms | 114.30 ms | 199.15 ms | [摘要与服务日志](../../experiments/results/h20-2026-11-28-sglang-chunk16-mixed-stagger10-3runs/summary.json) |

在 64-token 上限下，长 prompt 可一次 prefill，打开混合开关没有稳定收益，三轮延迟均高约 4–6 ms。在 16-token 上限下，服务日志显示 51-token 长 prompt 确实分段执行，两侧中位数基本相同，但个别轮次有数十毫秒波动。日志与[调度器实现](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/scheduler.py)确认 `enable_mixed_chunk` 配置已传入、代码会在存在运行中的 decode batch 时尝试合并；当前日志没有逐步输出合并行数，因此不能断言本组每一步都走了混合 forward。两侧按配置顺序运行，尚未做交替的独立服务配对；这组实验足以说明单纯启用开关没有显著消除 chunk16 的延迟成本，不能证明该机制对其他到达模式无效。下一节进一步构造 prefill/decode 重叠的到达模式；混合 batch 的直接计数仍待补齐。

## 定向重叠负载

为让短请求在长请求 decode 期间到达，另测了目标错峰 180 ms 与 140 ms；客户端实际错峰三轮分别都稳定在目标值的 0.04 ms 内，完整 token 序列均一致。180 ms 时，长请求约 196 ms 完成，短请求抵达服务器已接近长请求结束；两侧服务日志各只有一次 prefill 时仍有运行中请求，[非混合](../../experiments/results/h20-2026-11-28-sglang-chunk16-baseline-stagger180-3runs/summary.json)和[混合](../../experiments/results/h20-2026-11-28-sglang-chunk16-mixed-stagger180-3runs/summary.json)的短请求完成时间中位数为 138.31 与 139.99 ms，触发样本不足以作性能判断。

140 ms 时，两个服务日志都在热身和三轮测量各记录到一次“prefill 时有 1 个运行中请求”，共四次；这一到达模式稳定形成了 prefill/decode 重叠的前提。原始[非混合结果与日志](../../experiments/results/h20-2026-11-28-sglang-chunk16-baseline-stagger140-3runs/summary.json)、[混合结果与日志](../../experiments/results/h20-2026-11-28-sglang-chunk16-mixed-stagger140-3runs/summary.json)显示：

| 140 ms 错峰、chunk16 | 长请求 TTFT | 长请求完成 | 短请求 TTFT | 短请求完成 |
| --- | ---: | ---: | ---: | ---: |
| 混合关闭，三轮中位数 | 116.85 ms | 228.22 ms | 60.29 ms | 142.48 ms |
| 混合开启，三轮中位数 | 115.71 ms | 215.74 ms | 75.81 ms | 155.28 ms |

混合开启后，长请求完成约快 12.5 ms，短请求完成约慢 12.8 ms；这一组更像延迟在两个请求之间重新分配。已检查的 SGLang 0.5.23 调度器在 `enable_mixed_chunk` 为真、运行中的 batch 非空且满足形状/内存条件时调用 `mix_with_running`。服务日志只记录 prefill 前后请求计数，不记录实际调用次数，因此上述结果仍不等同于对每个混合 forward 的直接计数；结论限于这三轮、这一负载。若要将机制作为 Ember 设计依据，下一步需给 SGLang 对照增加不改变调度的混合调用计数，并进行交替服务顺序的重复测量。

本轮五个 GPU 6 claim 均在服务与子进程退出后释放：首次定时器诊断 `c_f553c62151ad476e9b61b5e73093a5d7`（北京时间 17:43:16–17:47:25）、64-token 精确错峰 `c_278e9a55e104402f9ae84fcf3ae5f0d8`（17:48:59–17:50:45）、64-token 混合 `c_ed92943fc1ff45cc9de85e35b35d4cd7`（17:51:59–17:53:54）、16-token 对照 `c_de620a1decfb4e59b8fed44c0eeb1d25`（17:55:02–17:57:13）、16-token 混合 `c_4830be7957494b47b6b57d3e2046821f`（17:57:47–17:59:18）。

180 ms 两侧共用并已释放 claim `c_77bdad174858488bab50ed5d1e6d94a8`（GPU 6，北京时间 18:03:52–18:07:05）；140 ms 两侧共用并已释放 claim `c_4e9d79b50ff449fbbd8a28a71813726c`（18:08:55–18:11:50）。
