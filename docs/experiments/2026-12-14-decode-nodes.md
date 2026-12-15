# Decode 跳变的算子归因

**B40→41、B48→49 的增量有 95–98% 来自 MLP 两次投影和 QKV 投影。B39→40 同时影响 KV 分段与 RMSNorm，收益方向取决于实际请求。** 建议 SAVE 从归档内核变化筛选 B40、B48，再按实际页表预测分段，按负载决定是否另存 B39。

## 固定请求换图

表中为后一张图比前一张图多用的 GPU 毫秒数。有效行和 KV 前缀固定，正数表示更慢。

| 有效行 | 图桶 | 128 token | 4096 token | 4096 时每条有效请求的 KV 段数 |
| ---: | --- | ---: | ---: | --- |
| 36 | 39→40 | −0.117 | −0.093 | 2→2 |
| 39 | 39→40 | −0.104 | **+1.471** | 2→1 |
| 40 | 40→41 | +0.972 | +1.001 | 1→1 |
| 48 | 48→49 | +0.882 | +0.868 | 1→1 |

### B39→40 的两种相反效应

本机 FlashInfer FA2 的 Tensor Core Decode 使用 `attention/scheduler.cuh` 的 `PrefillBinarySearchKVChunkSize`。78 SM、每 SM 预算 2 个线程块、每 rank 2 个 KV 头，分段预算为 2 × 78 / 2 = 78。当前每行一个 query tile，按共同段长切分，最小段长 8 页。[填充行](../../ember/execution/execution_plan.py)各占一页和一个分段名额。以等长 4096 token 为例：

- 39 行用 B39，39 × 2 = 78，段长 2048。换 B40 需要 79 个名额，计划改为每条一段 4096。Attention 主核增加 1.723 ms，合并少 0.129 ms。
- 36 行用 B40，36 × 2 + 4 = 76，仍可分两段。Attention 加合并仅增加 0.025 ms。

两种负载下，[归一化](../../ember/distributed/reduce_norm.py)均省约 0.133 ms。FlashInfer MNNVL 的 `adjustGridConfig` 在 40 × 2 超过 78 时缩小 cluster，`rmsNormLamport` 从每行两个 320 线程块改为一个 640 线程块。128 token 已达最小分段长度，B39 和 B40 均为单段，归一化收益占主导。

### B41 和 B49 的矩阵乘法

满桶单步增量，单位 ms。MLP 为 gate/up 与 down 投影之和，分 K 归约计入对应投影。

| 长度 | 满桶 | MLP | QKV | Attention 含合并 | 整步跟踪 | [无跟踪](2026-12-14-decode-context.md) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 128 | 40→41 | +0.839 | +0.128 | −0.009 | +0.982 | +0.985 |
| 4096 | 40→41 | +0.842 | +0.126 | +0.012 | +1.000 | +0.950 |
| 128 | 48→49 | +0.713 | +0.140 | +0.006 | +0.894 | +0.899 |
| 4096 | 48→49 | +0.708 | +0.139 | +0.008 | +0.873 | +0.925 |

按[每层执行顺序](../../ember/models/tp_fastpath.py)核对[四个投影](../../ember/models/dense_tp.py)。将 nvjet 内核按 B40、B41 与 B48、B49 分成三组，gate/up 依次为 192×40、192×48、168×64，down 为 256×40、256×48、144×64，QKV 为 128×40、128×48、112×64。输出投影均为 72×64。最大单项来自 gate/up，每步增加约 0.52–0.54 ms。

## 复核

假设长上下文跳变来自分段，固定跳变来自 GEMM。H20 4–7、CPU 90–179，Qwen3-32B BF16 TP4，36 GiB/卡，513 组 KV。沿用上轮完整配置、输入、Runtime v4 和归档 `decode-curve-20261213/archive-all`（`2d252211b233`）。HEAD `a316e89` 加增量，tracked diff `7845366ead22`。两档各 10 个测点，所有计划与分段预算预测一致，逐图校验、有效行输出与短请求通过，LOAD 零捕获。前后身份一致，2026-12-14 北京时间 00:20:49–00:21:37，claim `c_42e40741cea14fca8187f6e35374bdc5` 已释放。

Nsight Systems 2025.3.2，每点预热 2 步，单窗口 8 步。CUDA event 只包围重放，每步取四 rank 最大值，再取中位数。对居中两步的四卡算子时间取平均，按 NVTX、进程和启动关联号核对 640 次单卡重放，每次 909 个内核，交叠与剩余时间单列。六个满桶差值与无跟踪测量的最大偏差约 0.052 ms。

[驱动](../../experiments/decode_curve.py) · [复算](../../experiments/decode_nodes_report.py) · [计划、内核名、耗时和身份哈希](../../experiments/results/decode-nodes-20261214/analysis.json)。h20 原始跟踪位于 `experiments/runs/decode-nodes-20261214/trace/nodes.nsys-rep`，已导出同名 SQLite，运行 `python -m experiments.decode_nodes_report` 复算。

**范围。** 仅诊断本配置的图重放。分段公式适用于这里的同长单 query tile 输入，混长需按每行实际页数求和。归因反映跟踪窗口中的时间差，未强制替换内核或验证库内部选型原因。未修改生产路径，未测服务吞吐。
