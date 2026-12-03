# SGLang 跨启动计时边界与 GPU 时钟检查（2026-11-28）

[统一 HTTP 边界初查](history.md#2026-11-28-h20-upstream-http-comparison)发现 SGLang 一次启动的长请求客户端 TTFT 中位数约 94 ms，而更早一次同配置启动约 61 ms。为区分客户端到达时间与服务器内部执行，在同一台 h20 的 GPU 6 上用 SGLang 0.5.23、Qwen3-1.7B BF16、`chunked_prefill_size=64`、FlashInfer、禁用 CUDA Graph/radix cache 的原配置重启两次；两次均由本机 Node 客户端通过 SSH 本机端口转发发送 10 ms 错峰的长短请求。每次先热身一组，然后运行 30 组，每请求 8 个贪心 token，完整输出均通过校验。

客户端新增读取 SGLang 最终 SSE 事件的 `meta_info.e2e_latency`；该字段由 SGLang 服务生成，与客户端从发起请求到流结束的计时边界不同。第一进程 A 在同一服务中连续测了两批 30 组，第一批尚未记录服务器字段；第二进程 B 测一批。表中是每批 30 组中位数，单位 ms。

| 启动与批次 | 实际错峰 | 长客户端 TTFT | 长客户端完成 | 长服务 e2e | 短客户端 TTFT | 短客户端完成 | 短服务 e2e | 原始数据 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A 第 1 批 | 10.006 | 89.11 | 170.42 | — | 79.26 | 161.19 | — | [摘要与 GPU 采样](../../experiments/results/h20-2026-11-28-sglang-clock-a-stagger10-30runs/summary.json) |
| A 第 2 批 | 10.006 | 90.19 | 176.03 | 131.23 | 80.50 | 169.29 | 122.66 | [摘要与服务日志](../../experiments/results/h20-2026-11-28-sglang-clock-a-server-timing-stagger10-30runs/summary.json) |
| B 第 1 批 | 10.006 | 85.76 | 165.34 | 131.89 | 76.04 | 167.89 | 122.22 | [摘要、服务日志与 GPU 采样](../../experiments/results/h20-2026-11-28-sglang-clock-b-server-timing-stagger10-30runs/summary.json) |

A 第 2 批到 B 第 1 批，长请求的服务 e2e 中位数只变约 0.65 ms，但客户端 TTFT 减少约 4.4 ms，客户端完成时间减少约 10.7 ms。逐请求的“客户端完成减服务 e2e”中位数，长请求从 41.49 变为 33.13 ms，短请求为 45.26 与 45.96 ms。该差值包含请求发起、HTTP/SSH 传输、服务器序列化和不同计时起止点，不能直接称为网络延迟。这次重启没有复现先前约 61 ms 的长 TTFT，因此尚未找到当时差异的来源。

服务 A 第 1 批和服务 B 的请求期间，各以 `nvidia-smi` 每约 200 ms 采样 30 秒；两份 [A GPU CSV](../../experiments/results/h20-2026-11-28-sglang-clock-a-stagger10-30runs/gpu.csv)、[B GPU CSV](../../experiments/results/h20-2026-11-28-sglang-clock-b-server-timing-stagger10-30runs/gpu.csv) 均有 150 条，SM 时钟始终 1980 MHz，温度 34–35°C，采样利用率 0–17%。这只能排除本次两个采样窗口内明显的 SM 时钟变化；更早那次 61 ms 测量没有同类采样。`nvidia-smi` 的利用率采样周期和短请求执行时间接近，不宜当作逐请求的 GPU 使用率。

本轮说明同一客户端外部计时仍可能显著偏离服务器内部耗时，后续框架对照需要同时记录两者。SGLang 本配置没有在默认 SSE 元数据中提供服务器侧 TTFT，故首 token 的内部差异仍待更细的服务指标或跟踪。没有足够证据对 vLLM、SGLang 或 Ember 的稳态响应速度排名。

本轮 GPU 6 claim `c_791a8e25292345818ebf98ef190bfd2d`（北京时间 19:06:27–19:13:07）在两次服务和采样进程退出后释放。
