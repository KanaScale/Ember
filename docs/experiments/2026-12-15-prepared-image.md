# P3.1–P3.2 · 直接预恢复执行镜像与按需映射工作区

**Qwen3-32B TP2 的首次激活可以跳过一次完整 LOAD。** 预恢复时 17 个权重分片均未打开，每卡恢复 32 张图，新增显存峰值 1295 MiB，等待激活时新增 1257 MiB。上线后首条 32 token 用时从 2.496 秒降到 2.121 秒，提前 374 ms（15.0%）。

## 最终版 LOAD 对照

两组共用同一份 SAVE，均已预热通用 Worker。h20 单调钟从读取本次 LOAD 配置前算起，包含 tokenizer、全部权重传输和真实请求。两组都使用可回收工作区，变量是激活前是否执行 `prepare_image`。

| 路径 | Ready s | 首 token s | 32 token 完成 s | 首次 H2D s | 权重到齐 s | 稳态 token/s | 请求峰值 MiB/卡 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 通用 Worker 首次 LOAD | 2.008 | 2.074 | 2.496 | 0.421 | 1.940 | 867.35 | 48679.69 |
| 预恢复后首次激活 | 1.630 | 1.699 | 2.121 | 0.173 | 1.597 | 871.63 | 48677.69 |

- **何时值得预恢复。** 候选组通用预热 2.683 秒，镜像准备另用 1.376 秒。能在部署前完成时，首次权重传输提前 248 ms，最慢 rank 传输用时从 1.524 降到 1.428 秒。若从通用预热开始一直等到首条，扣除实验采样等待，两组分别为 5.198 / 6.181 秒。按需启动且无法预测模型时宜直接 LOAD。
- **显存。** NVML 每卡空载 514.81 MiB，通用预热后 841.69 MiB，预恢复峰值 1809.69 MiB，预恢复完成 1771.69 MiB，服务后卸载 1775.69 MiB。相对通用预热，保留执行镜像多占 930 MiB。激活时两卡各读入 32,762,800,128 字节，489 次 H2D。卸载约 85 ms，权重、KV 和可回收工作区均为 0 字节。
- **稳态。** 最终版 138 条请求的 token ID 和文本全部匹配。两组均为 430 组 KV，有效并发 32，零抢占，70 个混合批次、1461 行混合 decode 和各桶回放次数一致。稳态差异 +0.49%。
- **首版与修正。** 首版从 2.717 降至 2.034 秒，吞吐低 0.66%。准备阶段曾映射完整 1840 MiB 工作区，峰值 3615.69 MiB。首次请求才分配的 32 MiB 私有 cuBLAS 工作区使再次激活的 KV 预算从 431 降至 430 组。修正后只映射预热需要的 2 MiB，并在核算预算前建立独立流的 cuBLAS 工作区。复测顺序为预恢复组、通用组。

## 服务接入

沿用[常驻 Runtime](2026-12-15-resident-runtime.md)的权重打包、索引直传、弹性 KV 和图归档，SAVE 显式启用 `EMBER_EXECUTION_IMAGE=1`、`EMBER_RESIDENT_WEIGHTS=1`、`EMBER_RESIDENT_SCRATCH=1`。LOAD 按归档中的工作区合同绑定。TP2 使用 `EMBER_IMAGE_STARTUP=operators`，通信仍按独立缓冲区建立。打包通信布局可继续使用 `full`。

```python
from ember.distributed.resident import ResidentRuntime

with ResidentRuntime() as runtime:
    # 提前知道目标模型时执行，config 为 LOAD 的 ParallelConfig。
    receipt = runtime.prepare_image(config)
    # 收到部署请求后激活，复用同一组 Worker 和图。
    engine = runtime.load(config)
    replies = engine.generate_many(prompts, 32)
    runtime.unload()
```

1. [控制端](../../ember/distributed/resident.py)匹配模型、并行配置和归档计划。预恢复复用 LRU 和空闲预算，完成后没有调度器，未对外发布 Ready。
2. [Worker](../../ember/distributed/worker.py)只为权重预留固定地址，按 SAVE 布局创建视图。[图恢复](../../ember/graphs/graph_manager.py)重放初始化计划并恢复 decode 和 prefill 的图对象，跳过分片读取与权重流水线。释放临时物理映射后等待激活。
3. [工作区](../../ember/resources/resident_scratch.py)按 Schema 的物理槽打包两套激活区、注意力工作区和私有 prefill 工作区。保留整数页表、计划、通信与图对象。预热窗口按槽偏移和设备映射粒度确定。激活时与权重传输重叠恢复工作区，按合同清零，经同步和全组确认后服务。

## 证据与复算

- H20 2–3，CPU 0–89，Qwen3-32B BF16，TP2 热页缓存，LOAD 每卡预算参数 48128 MiB。沿用 TP2 的 dedicated-tc、图外 AOT、独立通信缓冲区、双流、混合前向和动态 KV。该配置关闭共享 BLAS 与 ReduceNorm。首条和 4 条预热各 32 token，C32 跑 64 条各 1024 token，取中间 32768 个输出 token。
- 单独的正确性探针用 inotify 监测分片打开。预恢复为零，两次激活各观察到 17 个不同分片。两代 PID、图对象及权重和工作区地址一致，每次核对 20 个 SAVE decode 输出摘要、44 个 prefill KV 结果和 5 条外部参考回复。无在线捕获或纯 decode 回退。263 项 CPU 测试及 55 个子测试通过。
- [实验驱动](../../experiments/prepared_image.py) · [复算脚本](../../experiments/prepared_image_report.py) · [摘要](../../experiments/results/prepared-image-20261215/analysis.json) · [测试](../../tests/test_resident_runtime.py)。在 h20 主工作区执行 `python3 -B -m experiments.prepared_image_report`。证据位于 `experiments/runs/prepared-image-20261215/tp2-operators/`，最终版为 probe2、image2、warm2。首个尝试使用不匹配的打包通信计划，在 SAVE 拒绝，保留在同级 tp2 目录。
- 基于 `a316e897` 加未提交源码，最终版 diff 摘要 `e63b03c26151`，归档摘要 `65ae8504d46a`。SAVE 单列 21.745 秒和 229,222,569 字节。每组前后验证工作区、库、归档和进程清理，临时 claim 已释放。

**边界。** 本轮可用卡组为 TP2。旧版 TP4 的 1.41–1.45 秒是同镜像重载，不能与本轮首次激活直接比较。只验证上述单模型、热缓存、直接引擎配置。无权重视图使用当前 PyTorch 的内部存储接口。TP4 共享 BLAS、跨模型共驻与切换有待 GPU 验证。首版与最终版各做一次完整对照，版本不同，稳态差异不足以确定持续增益或无回退。
