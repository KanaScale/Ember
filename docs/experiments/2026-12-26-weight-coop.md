# TP 多 rank 协同读取权重

**TP2 上协同读取没有稳定加速，默认关闭。** 固定同一对进程后，双卡搬运从 1,256 增至 1,336 ms。完整 LOAD 首轮 Ready 晚 142 ms，反序早 253 ms。反序中协同组在读取开始前就已领先 257 ms。

## 协同读取如何工作

以输出投影权重的一行为例。文件中前 8 KiB 属于 rank 0，后 8 KiB 属于 rank 1。原来两个 rank 逐行读取各自的一半。协同读取按行分工，rank 0 负责一段行，rank 1 负责另一段。每个读取者用一次 `preadv` 最多读取 128 行，把每行的两半直接写进两个 rank 的锁页缓冲区，无需中间拷贝。两卡随后分别从自己的缓冲区提交 H2D。

- [SAVE 规划](../../ember/weights/tp_read.py)从已有传输计划生成 2,627 字节的附加文件。每卡 1,195 个读取片段中，293 个跨步片段可协同，覆盖 11,072,962,560 字节。其余 902 个连续片段保持独立读取。
- [LOAD](../../ember/distributed/worker_group.py) 为本组进程创建共享内存，每卡只注册自己的两个 64 MiB 槽。[原生读取](../../runtime/weight_transfer/tp_read.inc)在复用槽前等对端结束旧 DMA，在提交前等整块写完。每卡 489 次 H2D 中有 230 块参与协同，每块同步两次。
- 按计划计算，跨步读取从每卡 655,360 次 `pread` 降为实测 2,709 / 2,710 次 `preadv`。连续部分仍需每卡 331,374 次 `pread`，512 KiB 组减至 41,802 次。总传输字节数、每卡 515 个权重视图和 H2D 次数不变。

## 完整 LOAD

Qwen3-32B BF16 TP2，h20 GPU 2–3，CPU 0–89，每卡 8 个读取线程。复用 `prepared-image-20261215/tp2-operators/archive`、12 月 24 日字节码目录和已预热的依赖及编译缓存。保留 Native LOAD、执行镜像、根存储直传、权重传输计划、双 InitPlan、AOT、独立双流和弹性 KV。TP2 沿用 `operators` 和独立通信缓冲区，关闭共享 BLAS、ReduceNorm、写合并和独立提交。每组先校验 5 条短请求，退出后热页缓存新进程计时，17 个权重文件全部驻留。所有组的在线捕获和模型预热前向均为零。

时间均为 ms。填槽含跨 rank 等待，取较慢 rank。双卡搬运从首个 rank 开始读取到最后一张卡 DMA 完成。开始读取取首个 rank。开始读取、权重到齐、Ready 和首 token 从进程创建前起算。

| 顺序 | 填槽 | 开始读取 | 双卡搬运 | 权重到齐 | Ready | 首 token | 稳态 token/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 基线 | 1262.7 | 2789.6 | 1485.1 | 4274.7 | 4359.9 | 4424.3 | 868.3 |
| 协同 | 1443.5 | 2777.1 | 1617.9 | 4395.1 | 4502.3 | 4566.6 | 862.1 |
| 协同 + 512 KiB | 1429.8 | 2776.7 | 1605.3 | 4382.0 | 4492.0 | 4557.4 | 859.9 |
| 反序 · 协同 | 1405.1 | 2789.4 | 1594.0 | 4383.4 | 4487.0 | 4551.7 | 862.6 |
| 反序 · 基线 | 1391.8 | 3046.4 | 1598.7 | 4645.1 | 4739.9 | 4808.0 | 861.3 |

首轮协同组提前 12.5 ms 开始读取，双卡搬运多用 132.9 ms，两卡等待对方分别为 71.1 和 133.5 ms。反序组提前 257.0 ms 开始读取，搬运仅缩短 4.7 ms。两轮稳态吞吐分别变化 −0.71% 和 +0.15%。在协同基础上将连续读取放大到 512 KiB，首轮 Ready 仍比基线晚 132 ms。

每卡 LOAD 预算 48,128 MiB，430 组 KV。每组 5 条短请求后跑 64 条 2048→1024 请求，取中段 32,768 个输出 token 计时。5 组共 345 条计时请求的 token ID 和文本全部匹配。有效并发均为 32，零抢占，请求峰值均为 48,681.69 MiB/卡。

## 单测为何看起来更快

单测关闭 Native LOAD 和执行镜像，保留传输计划。每卡固定 8 个物理核，计时只包含读取、提交和本流排空。首次使用独立新进程，基线两个 rank 填槽分别用时 1,186 / 1,914 ms，双卡墙钟为 1,926 ms。协同读取为 1,567 ms，协同加 512 KiB 为 1,707 ms。三组完整 GPU 权重 SHA-256 逐卡一致。

复用同一对进程并反序执行，协同加 512 KiB、协同、基线分别为 1,333 / 1,336 / 1,256 ms，逐字节比较一致。协同组两个 rank 分别等待对方 21 / 25 ms，扣除等待后填槽仍比基线多约 54–58 ms。首轮约 360 ms 的表观加速受基线单卡长尾影响，反序未复现。

## 使用与证据

在 h20 仓库根目录指定本次编译的传输库。可在 SAVE 前设置 `EMBER_TP_READ_PLAN` 指向新文件，或对已有归档离线生成一次，LOAD 时使用相同路径。取消该变量即可回到独立读取。连续读取默认 64 KiB，`EMBER_WEIGHT_READ_512K=1` 单独改为 512 KiB。

```bash
export EMBER_WEIGHT_TRANSFER_LIBRARY="$PWD/experiments/runs/weight-coop-20261226/libember_transfer.so"
export EMBER_WEIGHT_TRANSFER_PLAN=1 EMBER_WEIGHT_WC=0 EMBER_WEIGHT_ASYNC_SUBMIT=0
export EMBER_TP_READ_PLAN="$PWD/experiments/runs/qwen3-tp2-read.plan"
python -B -m ember.weights.tp_read "$PWD/experiments/runs/prepared-image-20261215/tp2-operators/archive" "$EMBER_TP_READ_PLAN"
```

- [逐卡数据与版本](../../experiments/results/weight-coop-20261226/summary.json) · [权重单测](../../experiments/results/weight-coop-20261226/measure.py) · [同进程反序](../../experiments/results/weight-coop-20261226/check.py) · [完整 LOAD](../../experiments/results/weight-coop-20261226/service.py) · [复核脚本](../../experiments/results/weight-coop-20261226/report.py) · [计划测试](../../tests/test_tp_read.py)。
- h20 原始记录在 `experiments/runs/weight-coop-20261226/`。工作区 `0d2268b5a0ff` 加未提交改动，diff `6911ae40c2ec`，库 `eb46fdcf1ba3`，归档 `4605b5703ccb`，协同计划 `1edc7913bd47`。各组前后版本与归档一致。CPU 57 项及 2 个子测试通过。传输模式测试 6 项通过，含 CPU 环境跳过的 4 个 GPU 用例。

使用既有预约 `r_eabb645c9a6e4be5813d61068fd7da46`（北京时间 12:00–14:00）。结束后调度器与 `nvidia-smi` 均确认两卡无计算进程，保留预约。

每组一次，针对单卡长尾和稳态变化做反序复核。热缓存下减少系统调用没有减少搬运字节数，等待以外的额外开销尚未单独定位。启动和吞吐差异均随顺序变化，尚不能确认稳定加速或稳态无回退。仅验证同机 TP2，TP4 仅验证离线计划生成。未测冷缓存、其他模型和 DP 组合。协同槽与写合并互斥。
