# EP attention DP 与图内贪心输出（2026-12-11）

Qwen3-30B-A3B BF16，h20 H20 GPU4–7，TP1×EP4、四并发、短提示各输出128 token。基线为完整累计启动优化、`--ep-fused-moe`、`EMBER_EP_EAGER_PREFILL=1` 的现有纯 EP4 LOAD；候选额外开启 `--ep-attention-dp`，使用新 SAVE 归档。两组在同一服务器工作区顺序运行，每组一次；计时由服务器本机 `perf_counter_ns` 完成，吞吐为512 token 除以四请求首发至末次完成的墙钟。

候选让每个请求稳定归属一个 rank，decode 仅在所属 rank 维护 attention/KV/词表输出。每个专家层先 AllGather 四个本地 token 行，再用原 fused 本地专家及 AllReduce 求完整 MoE 结果，各 rank 只取自己的行。空闲 rank 执行固定形状哑行以维持图和通信顺序；每 rank 仅保留 batch1 decode 图。prefill 仍沿用现有复制执行。图内贪心输出进一步让模型图直接返回 token ID，沿用同一 SAVE/LOAD 生命周期。

| 配置 | Popen→Ready | 首次16 token | 四请求吞吐 | Ready MiB/卡 | 请求峰值 MiB/卡 | 输出 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 原 EP4 基线 | 8.420 s | 0.336 s | 261.792 token/s | 19,819 | 20,335 | 通过 |
| attention DP + 图内贪心 | 8.622 s | 0.353 s | 273.726 token/s | 19,533 | 20,049 | 与基线逐 token 一致 |

吞吐提升4.56%，Ready 与请求期显存每卡均少286 MiB。此前同配置、未接入图内贪心输出的独立对照为263.759→276.320 token/s（+4.76%），首次及四请求 token 也全部一致；图内贪心未显示可分辨的额外吞吐收益。候选 LOAD 四 rank 均零 capture；CPU 28 项、13 subtest 通过。

Nsight Systems 对候选一次独立请求采集 CUDA Graph 节点时间线；四 GPU 汇总的 kernel 时间中，`indexSelectSmallIndex` 21.3%、BF16 copy 13.8%、multimem AllReduce 13.4%、fused MoE 两个主 GEMM 19.4%、multimem AllGather 2.4%。profile 开销使该次吞吐降至242.031 token/s，不作为性能对照。时间线说明下一个大项应先检查 eager prefill 中的专家权重索引/拷贝，再评估专家 kernel 与归约，而非只改小尺寸 AllGather。

直接改用 BF16 `reduce_scatter_out` 的诊断组吞吐264.004→277.262 token/s，但首次请求及四请求 token 出现分叉。四卡独立通信探针发现 ReduceScatter 相对原 AllReduce 最大绝对差0.00390625、每 rank 的2048元素中约648–680个舍入不同；该路径已从生产代码撤回。

原始结果与身份：数据盘 `experiments/runs/ep-attention-dp-20261211-final/`（无图内贪心）、`ep-attention-dp-20261211-greedy/`（最终候选）、`ep-attention-dp-20261211-profile/`（时间线）。各对照含 SAVE/LOAD 日志、`comparison.json`、`identity.json`、NVML样本与源码/Runtime/归档哈希；基于服务器 commit `b95805039828cc7091abbbb8705f81e63eac64b3` 的未提交增量。GPU4–7 已无本任务进程，14:00–17:00 北京时间 reserve `r_697bf31f9c644058a7b7947c531306c4` 保留。

适用范围：当前只验收 Qwen3-30B-A3B BF16/EP4/最多四并发；prefill 仍复制，TP 专用 `decode_fastpath` 的词表分片、设备 token relay 与资源布局尚未迁入。一次 CUDA 时间线混合了 prefill/decode，kernel 类别占比不能直接当作逐层 decode 耗时；两次独立对照的 4.56%/4.76% 差异不构成稳定性统计。现有 Ember 对独立 HF 的严格逐 token 等价仍以此前数值验收结论为准。
