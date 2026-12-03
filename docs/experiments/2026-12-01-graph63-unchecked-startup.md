# Graph 63 跳过重复全图检查的启动对照

日期：2026-12-01。状态：h20 GPU 4–7 已实测，固定配置输出与请求检查通过。

## 结果

仅开启 `--skip-section-live-checks`，固定配置启动至 `/health` ready 从 **132.061 s 降到 53.029 s**，减少 **79.032 s（59.8%）**。四 rank 并行 probe 墙钟从 99.580 s 降到 20.339 s；启动前共同阶段为 29.937 s，probe 后到 ready 为 2.752 s。此前完整 capture SAVE 启动为 36.023 s，因此当前实验快路径仍比该不同覆盖配置的基线慢约 17.006 s。

| 每 rank 阶段 | 上次全量检查 | 本次跳过检查 |
| --- | ---: | ---: |
| section 生产 | 15.455–16.107 s | 7.669–7.755 s |
| 显式 section 序列化 | 7.807–8.116 s | <0.001 s |
| `build_current_v2_graph()` 整体调用 | 46.930–47.575 s | 0.009 s |
| 哨兵 replay 与同步 | 7.839–9.020 s | 0.038–0.124 s |
| bridge 发布 | 7.829–7.889 s | 0.001 s |

因此前次 47 s 的“native build”**基本不是 CUDA 图本身构建**；它主要来自该入口反复触发的 Python 全图 `require_live()`。当前图的实际 native 构建连同剩余解析在这次主机计时下约 9 ms。section 生产剩余约 7.7 s，以及 operator/norm/attention 注册等约 11 s，仍是下一批启动成本。GPU 异步执行可能影响相邻区间，但这次标记没有增减同步点。

四 rank 都设置了 `section_live_checks_skipped=True`，各自生成 1,095 节点、1,094 kernel；完整 decode capture 次数均为 0，输出哨兵 NaN→finite，与各自 eager logits 最大绝对误差 0。四 rank 都执行真实请求 replay，三次 32-token 请求与旧基线 token ID 一致。同机固定负载中位吞吐从上次 **116.681** 到本次 **116.617 token/s**，约持平。这证明本次跳检实验的固定模型输出未坏；不证明在资源换代、并发 mutation 或长生命周期 worker 中安全。

原始 本次汇总（本地材料，未纳入 Git：`experiments/results/h20-2026-12-01-graph63-unchecked-startup/run/summary.json`）、对照（本地材料，未纳入 Git：`experiments/results/h20-2026-12-01-graph63-unchecked-startup/comparison.json`）、四 rank 与服务器日志（本地材料，未纳入 Git：`experiments/results/h20-2026-12-01-graph63-unchecked-startup/run`）及claim 释放回执（本地材料，未纳入 Git：`experiments/results/h20-2026-12-01-graph63-unchecked-startup/claim-release.json`）已保存。本次 probe、runner、窗口脚本 SHA256 分别为 `19f368c8f3a0ab8fc4d643190436ea81b103e81fdf836ca3274454e73151edab`、`0b2431534e4f1dfc4e47b3bf907e934d4c97a62125becc2e70c2fcc853e17811`、`81e50fae10994879b50c4be6fcd6bcc7e3394fa6fe8616129c8bea34694a88b8`，本地与服务器核对一致；Foundry `ops.so` 与上次同为 `ad71dcf0815436e4ea2181135b1f1c3939173eb50b77f4770095eecf8d368148`。claim `c_2d5ddfc8d1ff4690a00b82ec631917b4` 已释放；17:22 北京时间调度器显示 GPU 4–7 无进程，用户预约 `r_c4a1e3e6337945ebb07037e638a1f699` 仍有效至 19:00。

**复评：**这一轮明确证实重复全图检查是启动主要缺口；继续对 native 建图做盲目优化没有依据。当前开关只用于隔离 disposable worker。若下一步追求可用的 co-design 方案，应把启动阶段的结构检查压缩为一次，配合 Framework 资源写入门禁；再对相同模型复测启动、请求和资源换代。保留约 17 s 的启动差额与稳态固定负载收益，不能将本次结果宣布为净启动收益。

假设：在固定 graph 63 的 disposable worker 中，启动和一次诊断 replay 重复执行的 `ValidatedCurrentV2Sections.require_live()` 全图扫描占据前次 99.58 秒 probe 的大部分；跳过这些扫描可显著缩短启动，而 native 图和模型输出仍正确。唯一主要变量是 `--skip-section-live-checks`，它只让该 Python 方法在隔离 worker 中成为空操作；11-section 格式解析、当前函数解析、CUDA 构建、输出哨兵、eager logits 比较及真实请求输出检查继续运行。旧运行结果为 [同配置计时](2026-12-01-graph63-startup-breakdown.md)，旧 probe/runner 和本次 SHA 在运行前后分别记录。

固定 Qwen3-32B BF16 TP4、SGLang `b8eab207d843333be3a5a6739678dd59fe47e89a`、Foundry `ops.so` `ad71dcf0815436e4ea2181135b1f1c3939173eb50b77f4770095eecf8d368148`、graph 63 batch 1、同机三次 32-token 请求。服务器用 `time.monotonic_ns()` 记录四 rank 阶段和进程启动到 `/health` ready，不把 rank 时间相加。先要求四 rank 哨兵 NaN→finite、eager logits 最大绝对误差 0、完整 capture 0、真实 replay 和 token ID 与基线相同，才比较启动与稳态。

若正确性失败则停止性能结论并保留原始日志；若启动未明显缩短，则根据新阶段计时定位剩余成本，不继续无依据地删检查。该开关只用于无结构性 mutation 的隔离实验，不能推出通用 Runtime 可安全跳过 owner 门禁。实验前必须核 GPU 调度并 claim；结束释放本次 claim，保留用户自己的预约。
