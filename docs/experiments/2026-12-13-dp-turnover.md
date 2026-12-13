# DP4 复用 TP 的分块回收与 Tensor Core decode

**H20、Qwen3-32B、DP4×TP1、C16 长输入，推荐紧凑配置。** Ember LOAD 稳态 518.2 → 589.8 token/s（+13.8%），平均首 token 时间 4.36 → 2.39 秒（−45.1%）。与[历史 SGLang 1.0.0](2026-12-12-ep-dp-steady-three.md) 的 587.7 持平，比 vLLM 0.35.0 的 542.8 高 8.7%。整批合并优先吞吐，达到 595.4 token/s。

| 配置 | 稳态 token/s | 整批 token/s | 平均 TTFT 秒 | 平均 TPOT ms | LOAD Ready 秒 | 请求峰值 MiB/卡 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原 128 分块 | 518.2 | 520.3 | 4.356 | 26.31 | 10.436 | 68959.69 |
| 8192 容量，8192 预算 | **595.4** | 594.0 | 3.859 | 23.14 | 10.333 | 73559.69 |
| 8192 容量，2052 预算 | 589.5 | 587.0 | 2.404 | 24.82 | 10.536 | 73075.69 |
| **2052 容量，2052 预算** | **589.8** | 588.8 | **2.393** | 24.80 | 10.536 | 69811.69 |
| 历史 SGLang | 587.7 | 585.4 | 2.531 | 24.78 | — | — |
| 历史 vLLM | 542.8 | 409.3 | 4.157 | 25.48 | — | — |

## 原因与改动

1. 四副本历史 prefill 工作量相差不足 0.2%，路由已均衡。原路径虽开合批和混合前向，固定 KV 池却未启用按需回收。原组复测每卡执行 181–197 批。沿用 [TP 的 pack](2026-12-12-tp-turnover.md) 和 [EP 的长分块策略](2026-12-13-ep-production.md)，把每步预算设为一条 2048 token 提示加 4 个 decode 行。紧凑组每卡仅 12 批，含 10 次混合前向，5 次回收扩展。
2. DP 的单卡副本原用 SIMT decode。为[受限签名](../../ember/resources/workspace_plan.py)启用已有 FA2 Tensor Core decode、动态 split-KV 与 QKV 准备融合。四卡的 batch 4 图均从 1548 个节点降到 1036 个，64 层都切到 Tensor Core 内核。旧分块签名保持原路径。
3. 同一大归档下只降预算，平均 TTFT 少 1.45 秒。再把 [SAVE 规划容量](../../ember/distributed/config.py)降到一块加 decode 行，少建 6 个 prefill 图，每卡请求峰值再降 3264 MiB。紧凑组比原组多 852 MiB/卡，比吞吐优先组少 3748 MiB/卡。

稳态按累计输出 8192→12288→20480→24576 分段。原配置 6.717 / 18.212 / 6.686 秒，紧凑配置 5.960 / 15.882 / 5.938 秒。两侧无完成请求，中段完成 16 条。紧凑配置总计节省 3.835 秒，其中 2.330 秒在更替段。

## 复现

沿用[已验收 DP4 参数](2026-12-10-native-dp-startup.md)，保留 InitPlan、权重流水、提前初始化、精确 CuTe norm、operator resources、worker 准备与执行重叠、prefill 图和尾图、QKV 融合、KV 裁剪、合批、首 token relay、混合前向。权重打包保持关闭。独立 TP1 副本无需跨卡专家通信。

| 目标 | SAVE 和 LOAD 参数增量 | h20 归档，位于 `experiments/runs/dp-turnover-20261213/` |
| --- | --- | --- |
| 紧凑 | `--prefill-chunk-size 2048 --coalesce-requests 1 --batch-token-budget 2052 --admission-window-ms 5` | `archive-compact` |
| 吞吐优先 | `--prefill-chunk-size 2048 --coalesce-requests 4 --batch-token-budget 8192 --admission-window-ms 5` | `archive-tc` |

两组均保留 `--coalesce-prefill --prefill-token-relay --mixed-forward`。更换容量需新 SAVE，同一容量可在 LOAD 下调预算。紧凑与大归档离线 SAVE 含一次 16 token 请求及退出分别为 20.84 和 38.66 秒。原组复用 `runtime-native-dp4-gpu0-20261210-accepted/dp4_archive`。

h20 GPU 4–7，CPU 90–179，同卡顺序执行。BF16、greedy、忽略 EOS，context 4096，每卡 batch 4、1025 KV 块、页长 16。同机 16 条 2048 入 64 出预热，32 条 2048 入 1024 出正式请求，取中间 16384 个输出。四组有效并发 16，零抢占、零 LOAD 捕获，各 48 条与原基线逐 token 一致，32 条正式输出文本与历史两框架逐条一致。91 项 CPU 测试通过。4 个 claim 均已释放。

HEAD `d30644f`，原组和两个大容量组 tracked diff `bd6a6b14c77f`，紧凑组 `02c871d66fe7`。每组前后源码、Runtime 和归档哈希一致。[启动参数、源码与租约 ID 和 UTC 时间](../../experiments/results/dp-turnover-20261213/analysis.json) · [复算脚本和逐 token 证据](../../experiments/results/dp-turnover-20261213/evidence.zip)。

**范围。** 每组一次，外部框架使用同卡同负载历史数据，小幅差距不能证明稳定领先。各组固定 KV 预算，图与工作空间显存不同。分段结果反映累计优化，不单独估算每个内核的贡献。尚未验证异长输入与其他并发。
