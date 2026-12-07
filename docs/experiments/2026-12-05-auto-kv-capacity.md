# schema 预算转 KV 容量

## 选择与验收计划

- 选择：自动把 workspace 共槽节省的预算转为 KV，而非直接扩大持久 KV 与短期 scratch 的存储重叠。后者与图长期持有地址、KV 跨迭代存活冲突；前者已有压力重算收益证据。
- 机制：从同一 schema 分别编译独占/共享计划，计算真实槽位差额；用 KV storage 声明计算每页字节数。扩容上限是预算可容纳页数与 `1 + max_batch × ceil(max_context/page_size)` 的较小值，保留用户指定的最低 blocks。所有分配在 capture 前完成。
- 假设：Qwen3-32B TP4 非 fused FlashInfer、batch/context64、page16、chunk128、基础40 blocks，共享节省896 MiB/rank，自动投入217 MiB，扩至257 blocks；同一 C16/32输出负载重算减少，完成时间下降，设备占用低于独占40 blocks。
- 唯一主要变量：资源预算策略（冻结旧版的独占40 blocks → 新 schema 共槽并自动扩容）。Runtime v4、模型、kernel、请求与计时边界固定。CPU 语义先验；两组各新 SAVE/LOAD 一次，先校验全部 bucket、固定 teacher logits、scratch 污染及同配置 SAVE/LOAD 结果，再记录一次 C16 冷请求性能。
- 版本：本地基线 `c3b2d94` 上一轮冻结 `execution-resources-20261205/source`；候选另建快照，不覆盖服务器主工作区。h20 `perf_counter` 测 API 启动及 C16 请求完成，记录重算与显存。任一正确性失败先停止，异常才重测。

## 结果

**自动扩至257 blocks，C16 重算21→0，单次 LOAD 吞吐679.79→1131.12 token/s（+66.39%），每 rank allocated 净减少679 MiB。**

| Qwen3-32B TP4 / 25输入→32输出 / C16 | 独占 workspace、固定40 blocks | 共槽、自动 KV |
| --- | ---: | ---: |
| KV blocks（含padding页） | 40 | 257 |
| float workspace / MiB·rank⁻¹ | 1024 | 128 |
| KV / MiB·rank⁻¹ | 40 | 257 |
| 重算次数 | 21 | 0 |
| 完成时间 / s | 0.75317 | 0.45265 |
| 输出吞吐 / token·s⁻¹ | 679.79 | 1131.12 |
| allocated / byte·rank⁻¹ | 17766480384 | 17054497280 |
| device used / byte·rank⁻¹ | 18743164928 | 18034327552 |
| API启动 / s | 18.6792 | 18.7625 |

实际 allocated 差额精确符合 `896 − 217 = 679 MiB`；device used/reserved 均减少676 MiB。运行时没有调整张量地址或重新 capture。KV 在初始化时一次分配；coordinator 核对各 rank 容量计划，再以实际 blocks 初始化 scheduler。完整预算、最终 KV geometry 和 workspace digest 写入归档兼容信息。

启用：TP API `TPConfig(..., num_blocks=40, auto_kv_capacity=True)`，CLI 对应 `--num-blocks 40 --auto-kv-capacity`。`num_blocks` 是最低容量；最终容量可从 `engine.num_blocks` 或 `rank_startup[*].kv_capacity` 查看。预算只来自同一 schema 的槽位差额，不依赖启动时剩余显存探测。

## 验证与证据

- CPU相关测试65项通过；预算上限、部分尾页、无节省时保持容量、rank一致性、归档身份和恢复时序均覆盖。
- 两组各一次新 SAVE/LOAD 全部通过：七 bucket 图/eager logits 精确一致；污染 scratch 后结果不变；固定 teacher/chunk logits 跨容量精确一致；各组 SAVE/LOAD 的生成 token、重算计数相同，LOAD 四 rank 均零 capture。
- 跨容量16条自由生成中3条在第26个 token 首次分叉。保留完整32-token时序的定点审计重现全部原始 argmax：分叉位置基线 top-2 同为25.875，新容量为26.0/25.875；完整 logits 最大误差0.25、NRMSE≤0.013715，保持原门槛≤1.0/≤0.02。首轮短诊断提前结束请求改变批形状，结果保留；仅纠正诊断后复核，没有重复性能测量。
- h20 根目录：`/home/kanascale/Ember/experiments/runs/auto-kv-20261205/`；`source/`、`archive-baseline/`、`archive-candidate/`、`validation/`、`branch-full-audit/`。本地同名证据在 `experiments/results/auto-kv-20261205/`，含 CPU 日志、源码/Runtime SHA、四组结果、分叉审计及 scheduler 记录。
- 候选 tar SHA256：`4b060615dd7b663984b13c583b3e6f88e0ab9d993e43799971262ae350f532c0`；所有交付 `ember/` 文件与被测冻结版本逐文件一致。后续只修正诊断工具，使其读取真实 KV geometry 并支持单步记录；生产代码未改变。合格 Runtime v4 沿用，完整 SHA 见 `validation/identity.json`。
- GPU0–3 使用已有预约 `r_64343a3484e44eb8b56c53d5553b8405`（北京时间15:00–18:00）；作业清理后无残留进程，预约保留，未新建 claim。

限制：这是单模型、固定配置、单次吞吐结果；基线人为配置40 blocks，并非 H20 整卡显存耗尽。跨容量改变调度，BF16近分数会出现生成分叉，不能声称逐 token 等价或通用66%提速。此次资格是非 fused FlashInfer decode；fused decode 仅有一个 prefill workspace，不产生这项可回收预算。该功能在启动时按预算定容，不是运行中物理 KV 扩容或通用显存利用率自动调优；新预算合同要求新 SAVE，图恢复加速研究继续暂停。
