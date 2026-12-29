# TP2 权重加载的写合并与独立提交

**保留两个可独立开启的选项，默认均关闭。** Qwen3-32B BF16 TP2 完整 LOAD 中，独立提交两次让 Ready 提前 20.4 和 67.0 ms。单开写合并、两项同开分别晚 148.1 和 52.2 ms。反序后独立提交的稳态吞吐变化从 −0.97% 变为 +0.41%。

## 完整 LOAD

h20 GPU 2–3，CPU 0–89，每卡 8 个读取线程，两个 64 MiB 锁页槽。沿用 [TP2 专用通信缓冲区配置](2026-12-15-prepared-image.md)和 `prepared-image-20261215/tp2-operators/archive`。保留 Native LOAD、执行镜像、根存储直传、传输计划、双 InitPlan、AOT、独立双流和弹性 KV。TP2 按归档选择 `operators`，使用独立通信缓冲区，关闭共享 BLAS 和 ReduceNorm。每卡 515 个视图，489 次 H2D，零在线捕获、零模型预热前向。

每组先完整加载并校验 5 条短请求，退出后用热页缓存新进程计时。复用 12 月 24 日的字节码目录。表中时间为 ms，搬运取最慢 rank 从开始填槽到本流排空的耗时。权重到齐、Ready、首 token 和首条完成均从进程创建前起算，权重到齐取两卡最后一次 DMA 完成时刻。

| 顺序 | 方案 | 搬运 | 权重到齐 | Ready | 首 token | 首条 32 token | 稳态 token/s |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 基线 | 1427.3 | 4245.9 | 4327.6 | 4392.3 | 4813.4 | 868.2 |
| 2 | 写合并 | 1440.0 | 4377.4 | 4475.7 | 4540.3 | 4960.7 | 863.2 |
| 3 | 独立提交 | 1384.8 | 4224.5 | 4307.3 | 4371.5 | 4792.7 | 859.7 |
| 4 | 两项同开 | 1417.2 | 4261.6 | 4379.8 | 4444.1 | 4864.9 | 859.4 |
| 5 | 反序 · 独立提交 | 1407.5 | 4190.3 | 4271.6 | 4335.4 | 4756.6 | 864.7 |
| 6 | 反序 · 基线 | 1436.2 | 4257.2 | 4338.6 | 4402.6 | 4824.9 | 861.2 |

独立提交两次缩短最慢 rank 搬运 42.5 和 28.7 ms。反序组最晚开始填槽也提前了 36.4 ms。写合并组最晚开始填槽推迟 118.8 ms，最慢 rank 搬运只增加 12.6 ms。两组的 Ready 变化都含有读取开始时间的差异。

每卡 LOAD 预算 48,128 MiB，430 组 KV。每组首条及 4 条短请求后，C32 运行 64 条 2048→1024 请求，中段 32,768 个输出 token 计时。六组 414 条请求的 token ID 和文本全部匹配，有效并发均为 32，零抢占，请求峰值均为 48,681.69 MiB/卡。

## 为什么单测权重的结果不同

沿用[独立权重实验](2026-12-26-weight-only.md)的模型路径，关闭 Native LOAD 和执行镜像，保留传输计划。每个 rank 固定 8 个不同物理核，每卡 32,762,800,128 字节。四组完整显存权重 SHA-256 逐卡一致。时间为两卡最早进入传输库至最晚返回的窗口，单位 ms。

| 实验 | 基线 | 写合并 | 独立提交 | 两项同开 |
|---|---:|---:|---:|---:|
| 独立新进程，正序 | 1265.2 | 1649.2 | 1619.0 | 1664.5 |
| 同进程按相反顺序调用传输库，逐字节复核 | 1271.3 | 1260.9 | 1602.0 | 1640.8 |

独立实验的基线每卡提交只花约 3 ms，完整 LOAD 中为 174–177 ms。前者可隐藏的提交开销很小。反序时独立提交最慢卡填槽 1599.0 ms，占搬运窗口的 99.8%。把每个 rank 可用物理核扩到 9 个、读取线程仍为 8 个时，独立提交两卡填槽分别为 1152.4 和 1594.7 ms，双卡窗口 1597.9 ms，基线 1250.6 ms。放宽绑核范围仍有单卡长尾。

## 实现和复算

- `EMBER_WEIGHT_WC=1` 让[原生入口](../../runtime/weight_transfer/bootstrap.inc#L101)和 [WeightPipeline](../../ember/weights/native_weights.py#L31) 使用写合并锁页内存。CPU 只写入，GPU 从中读取。
- `EMBER_WEIGHT_ASYNC_SUBMIT=1` 将[传输计划](../../runtime/weight_transfer/transfer.cpp#L258)的文件读取交给独立线程，原线程提交 H2D 并记录分层就绪事件。两个槽交替使用，CUDA Event 确认 DMA 完成后才允许覆盖。此时提交线程的等待时间与 CPU 填槽重叠，两项不能相加。
- h20 工作区 `0d2268b5a0ff`，Foundry v4，Torch 2.14.1+cu130，归档 `4605b5703ccb`。首轮 diff / 库为 `9d7501419555` / `6400886a9c77`。修正补零记录错误轮换主机槽的问题后，反序完整 LOAD 和 9 核诊断使用 `40eefbd57d53` / `bd8e4206c98a`。这份 Qwen3 计划没有补零记录。CPU 43 项和 4 个子测试通过。[选项与槽复用测试](../../tests/test_weight_transfer_modes.py) 6 项通过，含 4 种 GPU 组合的延迟 DMA、补零、跨步及读取失败退出。
- [逐卡数据、配置与哈希](../../experiments/results/weight-overlap-20261226/summary.json) · [独立传输](../../experiments/results/weight-overlap-20261226/measure.py) · [反序诊断](../../experiments/results/weight-overlap-20261226/reverse.py) · [完整 LOAD](../../experiments/results/weight-overlap-20261226/service.py) · [汇总](../../experiments/results/weight-overlap-20261226/report.py)。h20 原始记录在 `experiments/runs/weight-overlap-20261226/`，库为 `libember_transfer-final.so`。预约 `r_eabb645c9a6e4be5813d61068fd7da46`，北京时间 12:00–14:00，实验结束时两卡进程为空。

在仓库根目录构建新库可用下列命令，输出路径与已验收的库分开。

```bash
export EMBER_WEIGHT_TRANSFER_LIBRARY="$PWD/experiments/runs/libember_transfer-wc-async.so"
g++ -std=c++17 -shared -fPIC -O3 -fopenmp -pthread -Wall -Wextra \
  -DEMBER_DP_GATHER -DEMBER_NATIVE_LOAD -I/usr/local/cuda/include \
  runtime/weight_transfer/transfer.cpp -L/usr/local/cuda/lib64 \
  -Wl,-rpath,/usr/local/cuda/lib64 -lcudart -lcuda -o "$EMBER_WEIGHT_TRANSFER_LIBRARY"
```

每组一次，针对长尾和吞吐变化补测反序。纯传输与完整 LOAD 的 CPU 约束、并行工作和计时范围不同。长尾成因未确定，现有数据不足以确认稳定的端到端收益或吞吐无回退。尚未验证这两项变更在 TP4、其他模型和冷页缓存下的性能。
