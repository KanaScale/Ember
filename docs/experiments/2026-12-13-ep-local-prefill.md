# EP4 按请求分片 prefill 与单次归约

**Qwen3-30B-A3B、EP4 + attention DP4、C16 长输入，Ember LOAD 达到 2335.1 token/s，与[历史 SGLang 1.0.0](2026-12-12-ep-dp-steady-three.md) 的 2333.8 持平。** 相同 decode 图只切换请求分片，稳态提升 7.93%，平均首 token 等待减少 47%，每卡请求峰值减少 592 MiB。

| 路径 | 稳态 token/s | 整批 token/s | TTFT 均值秒 | TPOT 均值 ms | Ready 秒 | 峰值 MiB/卡 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原归档、复制 prefill（改动前对照） | 2121.9 | 2121.5 | 1.173 | 6.40 | 10.231 | 26723.69 |
| 原归档、分片 prefill | 2286.1 | 2286.2 | 0.623 | 6.40 | 10.329 | 26131.69 |
| 单次归约、复制 prefill | 2163.5 | 2163.8 | 1.173 | 6.25 | 10.227 | 26723.69 |
| **单次归约、分片 prefill** | **2335.1** | **2334.8** | **0.622** | **6.25** | **10.427** | **26131.69** |
| 历史 SGLang | 2333.8 | 2332.2 | 0.603 | 6.28 | — | — |

## 重复计算在哪里

复核 h20 上轮 SGLang 安装和日志。TP4、attention DP4、EP4、MoE DP1，`moe_a2a_backend=none`。日志有 48 条单请求 2048 token 的 prefill 记录，分布在四个 DP rank。实际安装的 `sglang/srt/models/qwen3_moe.py` 按 attention TP 切头，在第 922–941 行依次调用 attention 与 FFN 边界。结合 `layers/layer_boundary/prepare.py`、`exit.py` 和 `layers/dp_attention.py`，各 rank 先做本地注意力，在 FFN 入口汇集 token 行，出口再取本地行。多 rank extend 通常走 SUM_LEN，具体通信取决于布局和后端。源码路径、哈希、日志摘录收录在实验依据中。

Ember 的[原实现](2026-12-13-ep-production.md)已切分专家权重，prefill 却把相同请求发往所有 rank。以一波 16 条 2048 token 为例，单 rank 原来执行约 32768 行注意力，现在只需 8192 行。预热和正式阶段合计，各 rank 实测从 98042 降到 24576 行。每 rank 仍处理全局路由和本地专家。

- [协调器](../../ember/distributed/engine.py)在空闲槽位上按轮转一次分配请求和后续 decode 槽，按相同顺序切分 chunk 和页表。worker 在本卡完成嵌入、注意力、残差及 KV 写入。局部 KV 不发布为共享前缀。
- [MoE](../../ember/models/expert_parallel.py)在专家计算前用 [multimem AllGather](../../ember/distributed/collective.py) 汇集隐藏行，复用预留的归约缓冲。专家输出按原 multimem AllReduce 求和，只复制本卡行。采样复用 decode 的分片词表投影，各 rank 按请求 ID 回传结果。
- 小批量专家前向复用归约缓冲作为 gather 目的地，64 KiB 以内使用单次 multimem 归约。四个 rank 的本地 batch 4 图均由 921 节点降到 825 个，Memcpy 从 146 降到 50，48 层都使用了新归约。分片 prefill 不变时，这组 decode 改动额外提升 2.15%。

## 更替段归因

按累计输出 token 数切分。两侧均无完成请求，中间段完成 16 条。

| 组 | 8192→12288 秒 | 12288→20480 秒 | 20480→24576 秒 |
| --- | ---: | ---: | ---: |
| 单次归约、复制 prefill | 1.618 | 4.389 | 1.566 |
| 单次归约、分片 prefill | 1.618 | 3.833 | 1.565 |
| 历史 SGLang | 1.567 | 3.889 | 1.564 |

单次归约的同归档对照中，分片节省的 0.556 秒几乎全部在更替段。与 SGLang 相比，前段慢约 51 ms，中段快约 56 ms。

## 使用和验收

沿用[整波合批](2026-12-13-ep-production.md)的 `--coalesce-prefill --coalesce-requests 16 --batch-token-budget 32768`、5 ms 入队窗口、4097 逻辑 KV 块、FlashInfer、InitPlan、权重与恢复重叠、EP fused MoE、attention DP、decode relay、小专家、执行融合、输入 staging、计划复用和词表切分。混合前向保持关闭。两项增量均显式启用。

- `--ep-prefill-dp` 是运行开关，可直接 LOAD `experiments/runs/ep-production-20261213/archive-full`。
- `--ep-one-shot` 进入归档身份，SAVE、LOAD 都要指定。两项同时开启使用 h20 的 `experiments/runs/ep-local-prefill-20261213/archive-shot`。SAVE 含 16 token 请求和退出共 13.73 秒。

h20 GPU 0–3、CPU 0–89，BF16、greedy、忽略 EOS、context 4096。16 条 2048 入 64 出预热，32 条 2048 入 1024 出正式请求，同机单调时钟计算中间 16384 个输出。每组有效并发约 16，四个 rank 零 LOAD 捕获，零抢占。48 条逐 token 匹配 Ember 基线，32 条正式输出文本匹配历史 SGLang。CPU 98 项通过，4 项跳过。7 次 claim 含一次失败和一次数值探针，全部释放。

首个 ReduceScatter 试验因算子要求一维输入在预热失败。展平后达到 2287.8 token/s，输出一致，但四卡随机 BF16 探针表明 32768×2048 归约中约 33% 的元素与原实现不同，最大差 0.0625，已撤回。multimem 单次归约 out 变体在 4、8、16、32768 行探针中逐元素一致。

h20 目录 `experiments/runs/ep-local-prefill-20261213`，HEAD `d30644f`，改动前对照 tracked diff `fb4ba17ee96c`，最终三组 `11bd14db4225`。各组前后源码、Runtime 和归档一致。[测量、命令、源码哈希、租约 ID 与 UTC 区间](../../experiments/results/ep-local-prefill-20261213/analysis.json) · [逐 token 证据、图统计复算脚本和探针](../../experiments/results/ep-local-prefill-20261213/evidence.zip)。

**范围。** 每组一次，历史 SGLang 与本轮相差 0.06%，不能据此判定领先。只验证了该 H20 配置与固定输入。分片要求完整等长、无已有前缀、请求数能均分、无既有 owner 或待回收 decode。其余批次沿用原路径。局部前缀不能跨请求共享，高前缀复用或异长流量的收益未知。输出一致不代表所有中间张量逐位一致。
