# Ember 流式 HTTP 服务 GPU 验收（2026-11-28）

Ember 新增 `/generate_stream` SSE 接口：GPU worker 每采样一个 token，就发送一次累计 `output_ids`，请求结束发送 `[DONE]`。原有 `/generate` JSON 接口保留。为与上游服务使用同一个外部计时边界，本轮通过 SSH 本机端口转发，由仓库的 [`sglang_http_stream_profile.mjs`](../../experiments/sglang_http_stream_profile.mjs) 以 `--api ember` 测量 HTTP SSE 事件到达时间。h20 服务只监听 `127.0.0.1:31885`。

服务器源码为 `b9c7c81`，模型为 Qwen3-1.7B BF16 快照 `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`。环境使用 PyTorch 2.11.0+cu130、FlashInfer 0.6.13 与原有 Foundry 依赖。统一设置 `max_context=64`、`max_batch=4`、KV block size 16、32 blocks、FlashInfer decode；长 prompt 51 token、短 prompt 5 token，目标错峰 10 ms、每请求贪心生成 8 token。每次服务先热身一组，再测三组；完整的长短输出 token 序列均与既有参考一致。服务器本机运行 5 项 HTTP 测试，其中 4 项通过、Node 联调项因未安装 Node 而跳过；本地 Node/Python 联调及 CPU 测试也通过。

| Ember 服务模式 | 实际错峰 | 长 TTFT | 短 TTFT | 长完成 | 短完成 | 执行计数 | 原始结果 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| eager，整段 prefill | 10.03 ms | 214.43 ms | 204.70 ms | 370.18 ms | 360.36 ms | 8 次 full prefill；decode batch 2 共 28 步 | [SSE 与 stats](../../experiments/results/h20-2026-11-28-ember-eager-full-http-stagger10-3runs/summary.json) |
| eager，FlashInfer paged chunk16 | 10.03 ms | 297.28 ms | 209.52 ms | 482.34 ms | 364.32 ms | 20 次 chunk、20 次 plan、14 次 chunk 后接 decode | [SSE 与 stats](../../experiments/results/h20-2026-11-28-ember-eager-flashinfer-chunk16-http-stagger10-3runs/summary.json) |
| 原生 CUDA Graph，paged chunk16 | 10.02 ms | 269.37 ms | 181.65 ms | 293.98 ms | 259.79 ms | 20 次 chunk；Graph replay batch 1: 32、batch 2: 12 | [SSE 与 stats](../../experiments/results/h20-2026-11-28-ember-native-flashinfer-chunk16-http-stagger10-3runs/summary.json) |
| Foundry LOAD，paged chunk16 | 10.03 ms | 292.68 ms | 205.22 ms | 321.16 ms | 283.08 ms | 20 次 chunk；Graph replay batch 1: 24、batch 2: 16 | [SSE 与 stats](../../experiments/results/h20-2026-11-28-ember-load-flashinfer-chunk16-http-stagger10-3runs/summary.json) |

表中均为三轮客户端中位数。每个结果目录还保存 `/stats` 的 `stats.json` 和服务日志 `server.log`。`mixed_chunk_decode_steps` 的含义是 **一个 chunk forward 后另做一次 decode forward**，不是同一次 forward 混合 prefill/decode。原生与 LOAD 的 `graph_replay_buckets` 均非零，证明两条 Graph 路径不只是返回了正确 token，还执行了 replay。LOAD 复用此前[分页 prefill 验收](2026-11-28-h20-paged-prefill.md)产生的 archive，包含相同的模型、KV 几何、attention backend 与容量配置；新进程恢复日志显示 3 个 Graph 构建完成，没有重新 capture。

服务按 eager full → eager chunk → LOAD chunk → native chunk 的顺序运行，各模式只单独测三轮，未按交替顺序配对。数据首先证明 SSE 功能及 Graph/LOAD 可用；不能把表中的数十毫秒差异直接归因于 Graph 或 Foundry，也不能与上游 vLLM/SGLang 的其他时段结果做严格排名。客户端时间包含本机 Node、SSH 转发及 HTTP 序列化开销；[SGLang 服务器侧计时实验](2026-11-28-h20-sglang-clock-and-server-timing.md)已经显示这个外部边界会波动。后续应做同卡交替服务顺序、记录服务内部阶段与 GPU 状态，再决定优化路径。

本轮 GPU 6 claim `c_6857b78c103e42dd9f61a088b009e3be`（北京时间 19:28:55–19:38:02）在所有服务和端口转发关闭、设备监测为空后释放。

## native 与 LOAD 跨服务配对复测

随后保持相同模型、archive、容量、chunk/attention、客户端和 10 ms 目标错峰，另外独立启动两次 native 与两次 LOAD，形成三组服务配对：前两组 LOAD→native，第三组 native→LOAD。每次服务仍先热身一组、测三组，所有完整 8-token 输出一致；六个服务的 `/stats` 均有 batch 1/2 Graph replay。以下为每组的客户端三轮中位数之差，**LOAD 减 native**；原始结果及服务日志保存在各目录。

| 配对与顺序 | 长 TTFT 差 | 短 TTFT 差 | 长完成差 | 短完成差 | LOAD / native 原始数据 |
| --- | ---: | ---: | ---: | ---: | --- |
| 1：LOAD→native | +23.31 ms | +23.57 ms | +27.18 ms | +23.29 ms | [LOAD](../../experiments/results/h20-2026-11-28-ember-load-flashinfer-chunk16-http-stagger10-3runs/summary.json) / [native](../../experiments/results/h20-2026-11-28-ember-native-flashinfer-chunk16-http-stagger10-3runs/summary.json) |
| 2：LOAD→native | -24.62 ms | -25.20 ms | +1.20 ms | -9.39 ms | [LOAD](../../experiments/results/h20-2026-11-28-ember-load-flashinfer-chunk16-http-stagger10-repeat1-3runs/summary.json) / [native](../../experiments/results/h20-2026-11-28-ember-native-flashinfer-chunk16-http-stagger10-repeat1-3runs/summary.json) |
| 3：native→LOAD | -4.34 ms | -8.14 ms | +22.13 ms | -4.35 ms | [LOAD](../../experiments/results/h20-2026-11-28-ember-load-flashinfer-chunk16-http-stagger10-repeat2-3runs/summary.json) / [native](../../experiments/results/h20-2026-11-28-ember-native-flashinfer-chunk16-http-stagger10-repeat2-3runs/summary.json) |

第一组 LOAD 与 native 的 batch 计数不同；第二组两侧均为 replay batch 1: 26、batch 2: 15，第三组两侧均为 batch 1: 30、batch 2: 13。即使调度计数相同，客户端的 TTFT 与完成差也没有固定方向。三组中 LOAD 的长请求完成时间高出 1–27 ms，但短请求差值改变符号；不能从这组样本把差值归因于 Foundry 恢复。需要进一步记录每请求服务器内部入队、首次采样和完成时间，区分调度形态与外部传输。

第二组使用 claim `c_28ea20f24be74c5aa95503222c204513`（北京时间 19:42:40–19:46:56），第三组使用 claim `c_017634ff35244ca286d2efc756a69bc4`（19:47:55–19:52:05）；两次均在服务退出且 GPU 6 无进程后释放。

## 服务内部计时与 SSE 传输定位

服务器同步到 `8ec0553` 后，以 `--profile` 重跑一组 native→LOAD，保持相同模型、chunk16、FlashInfer、Graph 容量、10 ms 目标错峰与 Node 客户端。每个服务先热身一组，再测三组。所有完整 8-token 输出通过，native 的 Graph replay bucket 1/2 分别为 32/12 次，LOAD 为 30/13 次。`/profile` 的请求顺序由完成时间决定，下面按 prompt token 数匹配长短请求；表中各值为三轮中位数，单位 ms。

| 模式 | 长请求内部 TTFT / 完成 | 短请求内部 TTFT / 完成 | 长请求客户端 TTFT / 完成 | 短请求客户端 TTFT / 完成 | 原始结果 |
| --- | ---: | ---: | ---: | ---: | --- |
| native | 107.32 / 152.35 | 19.01 / 130.18 | 273.26 / 280.33 | 192.64 / 263.60 | [summary](../../experiments/results/h20-2026-11-28-ember-native-flashinfer-chunk16-http-profile-stagger10-3runs/summary.json) · [profile](../../experiments/results/h20-2026-11-28-ember-native-flashinfer-chunk16-http-profile-stagger10-3runs/profile.json) |
| LOAD | 114.03 / 172.33 | 20.34 / 145.49 | 284.33 / 314.06 | 196.59 / 276.00 | [summary](../../experiments/results/h20-2026-11-28-ember-load-flashinfer-chunk16-http-profile-stagger10-3runs/summary.json) · [profile](../../experiments/results/h20-2026-11-28-ember-load-flashinfer-chunk16-http-profile-stagger10-3runs/profile.json) |

这组内部计时显示 LOAD 的请求完成时间比 native 长约 15–20 ms，但两种模式的实际 batch 形态不同，而且只有一次服务配对，不能归因为 Foundry 恢复。更明确的问题在外部计时：native 长请求首 token 的客户端时间比内部时间晚约 166 ms；其七个后续 token 间隔在客户端全部小于 1 ms，尽管 worker 内部逐 token 生成。短请求也有六个间隔小于 1 ms。这说明通过 SSH 端口转发到 Windows 的 SSE 事件明显聚集，客户端 TTFT/TPOT 不能直接代表 worker 时间。

为检验服务器端 Nagle 合包假设，在 `e6cd509` 的 SSE 连接上设置 `TCP_NODELAY` 后，以相同负载复测 native。[复测 summary](../../experiments/results/h20-2026-11-28-ember-native-flashinfer-chunk16-nodelay-profile-stagger10-3runs/summary.json)与[profile](../../experiments/results/h20-2026-11-28-ember-native-flashinfer-chunk16-nodelay-profile-stagger10-3runs/profile.json)仍显示长请求客户端 TTFT 中位数 292.40 ms、内部 110.99 ms；客户端七个 token 间隔中有六到七个小于 1 ms。h20 本机直接用 `curl --no-buffer --trace-time` 请求同一服务的短 prompt 时，八个 SSE data 分别到达，连续时间戳相距约 5.4–5.6 ms；Windows 上的 `curl` 经同一个 SSH 转发却一次收到包含八个 token 的 403-byte 数据块。设置 `TCP_NODELAY` 没有解决这条转发链路的事件聚集。下一轮性能比较应把计时客户端放在 h20 本机，同时继续保存 `/profile`，并控制服务顺序和 batch 形态。

两次 claim 分别为 `c_672209bcc49d4b67820154f04d2c193d`（北京时间 20:04:20–20:07:33）和 `c_2e39b55f2c1145f3aa081d8745d3a636`（20:12:19–20:15:12），均在服务停止、GPU 监测为空后释放。21:00 起 GPU 6 已有其他人的预约。

## h20 同机客户端配对

新增 [`ember_local_http_profile.py`](../../experiments/ember_local_http_profile.py)，使用 Python 标准库直接请求 h20 的 `127.0.0.1:31885`，保持相同的长短 prompt、10 ms 错峰、热身一组、三组测量和完整 token 校验。第一组按 native→LOAD 启动，第二组反转为 LOAD→native。每个服务均启用 `--profile`，客户端和内部计时分别保存；所有请求输出一致。表中各列是三轮中位数，单位 ms。

| 配对 | 模式 | 长 TTFT / 完成（同机客户端） | 短 TTFT / 完成（同机客户端） | Graph replay bucket 1/2 | 原始数据 |
| --- | --- | ---: | ---: | ---: | --- |
| 1：native→LOAD | native | 113.78 / 158.92 | 33.51 / 132.00 | 26 / 15 | [summary](../../experiments/results/h20-2026-11-28-native-samehost-profile3/summary.json) · [profile](../../experiments/results/h20-2026-11-28-native-samehost-profile3/profile.json) |
| 1：native→LOAD | LOAD | 105.26 / 163.08 | 28.14 / 130.95 | 24 / 16 | [summary](../../experiments/results/h20-2026-11-28-load-samehost-profile3/summary.json) · [profile](../../experiments/results/h20-2026-11-28-load-samehost-profile3/profile.json) |
| 2：LOAD→native | LOAD | 105.55 / 163.91 | 28.36 / 132.07 | 24 / 16 | [summary](../../experiments/results/h20-2026-11-28-load-samehost-profile3-repeat2/summary.json) · [profile](../../experiments/results/h20-2026-11-28-load-samehost-profile3-repeat2/profile.json) |
| 2：LOAD→native | native | 104.86 / 149.79 | 28.71 / 123.01 | 26 / 15 | [summary](../../experiments/results/h20-2026-11-28-native-samehost-profile3-repeat2/summary.json) · [profile](../../experiments/results/h20-2026-11-28-native-samehost-profile3-repeat2/profile.json) |

同机客户端的 TTFT 与内部入队至首次采样通常相差约 0.8–1.3 ms，完成时间也通常相差约 1–2 ms。原生 Graph 的长请求后续 token 间隔依次约 11、6、6、6、6、6、6 ms；没有转发测量中大量近零间隔的现象。它验证 `/profile` 可用于后续性能定位，并证明此前 Windows 客户端链路的聚集不能作为 Ember 的 token 生成节奏。

这两组中 LOAD 的长请求完成时间分别比 native 高约 4.16 和 14.13 ms，但首 token 差值改变方向。两种模式的 Graph replay 批次计数始终不同（LOAD 24/16，native 26/15），因此还不能将完成时间差单独归因为 Foundry 的 Graph 恢复或切换成本。下一步应在相同 batch 转换序列下记录每次 decode forward 与 Graph 切换耗时，再做性能归因。

同机实验的 claim `c_b8505f1737954c2c93213ac5b20f4509`（北京时间 20:22:59–20:25:15）与 `c_42d62d1ce8ea459c90cc2ab37b872b06`（20:26:19–20:28:43）均已在设备空闲后释放。

## 相同 batch 序列下的 Graph 切换成本

在 `d689f45` 的可选 `/profile.graph_steps` 中，逐次记录 request ID、batch size、bucket、输入填充、FlashInfer plan、Graph replay 调用、采样同步及完整 execute 墙钟时间。`launch_seconds` 在 `replay()` 返回时截点；CUDA 异步执行可能在后续 `sample_sync_seconds` 才完成。新代码在 h20 上按 native→LOAD、LOAD→native 各运行一次服务配对，每次仍先热身一组，再测三组。四个服务均通过完整输出校验。分析时用 `/profile.requests` 排除每个服务最初两条热身请求，只保留后六个 request ID 对应的 Graph 步骤。两组配对中的测量段**均为同一条 30 步 bucket 序列**，每组含 6 次 1↔2 切换，因此可直接比较调用成本。

| 配对与模式 | 长 TTFT / 完成 | 短 TTFT / 完成 | 30 步 replay 调用总计 | 其中 6 次切换调用总计 | 30 步采样同步总计 | 原始数据 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 native | 106.12 / 150.70 ms | 29.44 / 124.04 ms | 0.80 ms | 0.18 ms | 157.03 ms | [summary](../../experiments/results/h20-2026-11-28-native-samehost-graphsteps3/summary.json) · [profile](../../experiments/results/h20-2026-11-28-native-samehost-graphsteps3/profile.json) |
| 1 LOAD | 107.55 / 165.03 ms | 29.34 / 133.21 ms | 24.39 ms | 23.65 ms | 175.90 ms | [summary](../../experiments/results/h20-2026-11-28-load-samehost-graphsteps3/summary.json) · [profile](../../experiments/results/h20-2026-11-28-load-samehost-graphsteps3/profile.json) |
| 2 LOAD | 107.42 / 164.66 ms | 29.21 / 132.95 ms | 23.39 ms | 22.69 ms | 175.88 ms | [summary](../../experiments/results/h20-2026-11-28-load-samehost-graphsteps3-repeat2/summary.json) · [profile](../../experiments/results/h20-2026-11-28-load-samehost-graphsteps3-repeat2/profile.json) |
| 2 native | 104.89 / 149.58 ms | 28.46 / 122.94 ms | 0.83 ms | 0.19 ms | 157.01 ms | [summary](../../experiments/results/h20-2026-11-28-native-samehost-graphsteps3-repeat2/summary.json) · [profile](../../experiments/results/h20-2026-11-28-native-samehost-graphsteps3-repeat2/profile.json) |

两次配对中 LOAD 的 6 个切换步各花 3.38–4.15 ms，native 约 0.02–0.04 ms；非切换步的 replay 调用总计均不到 0.8 ms。因此可以将约 **22.5–23.5 ms / 三组配对** 的 CPU 调用时间差定位到 Foundry LOAD 的 bucket 切换。Foundry 日志同时报告切换时的 on-demand graph update 约 2–3 ms/次，与应用层记录的方向一致，但边界不同，数值不应直接相减。

LOAD 的 30 步采样同步总计还高约 18.9 ms。该字段包含排队的 CUDA 执行、argmax 和设备到 CPU 的同步，无法仅凭这组墙钟数据判断是恢复后的 Graph 执行本身、GPU 状态还是其他因素；不能将全部响应时间差都归因于 graph update。第二次配对两个服务的整体 replay bucket 计数同为 1:26、2:15；第一次热身段计数不同，但测量段序列一致。下一步可围绕 Foundry 的 bucket 切换策略和同步段加更细的 CUDA event/clock 对照，再决定是否优化 LOAD 路径。

claim `c_22fa5d7130ae4549bcfc7dd57fbb06fa`（北京时间 20:33:32–20:35:53）与 `c_9c2f1b544a9b425fb77dc12c661e7f94`（20:37:13–20:39:30）均在服务结束、GPU 监测为空后释放。
