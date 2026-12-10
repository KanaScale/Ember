# C16 平均 TTFT：集中推进 prefill 小组

2026-12-08：保留通信融合和4ms接纳窗口，尝试先完成最早4条请求的prefill，再推进后续请求。平均TTFT **1068.370→740.212ms（−30.72%）**，但吞吐 **923.095→881.414 token/s（−4.52%）**，全程内容间隔P99 **10.783→78.826ms**。未达到同时保住吞吐和尾延迟的目标，已撤回本次增量，保留此前优化和实验记录。

## 定位与假设

单独诊断LOAD以CUDA events记录prefill区间，关闭时统一读取。每rank四批2048×16 prefill分别约256/257/257/264ms；最后采样批主机提交约19–20ms，前三批图重放主机约0.7–2.8ms。最后采样批没有出现足以解释约305ms平均TTFT差距的额外提交停顿，故没有重新实现此前失败的采样prefill图。

另外单独用Nsight采集首批非采样prefill，rank0图内704个kernel：GEMM合计233.835ms，multimem通信11.969ms，残差norm2.622ms，attention2.392ms，QKV准备2.243ms。图kernel跨度255.877ms，GEMM约91.4%。已有整图重放下，继续减少主机提交或单独通信不能解释全部差距。

假设：平均TTFT主要受到“16条请求同时完成prefill”的推进顺序影响。候选保留16请求接纳、chunk128和decode优先，限制prefill工作集为最早4个未完成请求；组内继续原轮转，完成后自然推进后续请求。结合已有独立mixed预算512，入场前后每批最多4×128行。动态前缀、页保护、EOS、设备token relay和完成围栏复用原路径；不改GPU模型或图，复用原归档，不做新SAVE。

## 正式对照

Qwen3-32B BF16，H20 GPU0–3/TP4，16条prompt、512输入/128输出、C16单波、greedy/ignore EOS。保留 `decode-reduce-norm-c16-20261208/archive`、4ms接纳窗口、统一mixed前向关闭。基线为原策略/mixed预算0；候选为4请求prefill工作集/mixed预算512。按基线、候选顺序各一次新进程LOAD，不开profile，不做请求预热；AIPerf0.14.0、raw SSE和NVML均在h20采集。

| 指标 | 基线 | 候选 |
|---|---:|---:|
| 输出吞吐 token/s | 923.095 | 881.414 |
| 整波请求窗口 s | 2.218624 | 2.323540 |
| 平均 TTFT ms | 1068.370 | 740.212 |
| TTFT P99 ms | 1068.868 | 1192.873 |
| 请求完成时间 P99 ms | 2216.597 | 2322.987 |
| 内容间隔 P50 ms | 8.905 | 8.870 |
| 内容间隔 P99 / 最大 ms | 10.783 / 18.010 | 78.826 / 79.547 |
| 全部首token后间隔 P99 / 最大 ms | 10.264 / 17.025 | 10.382 / 11.328 |
| prefill批次 / token | 4 / 8192 | 16 / 8102 |
| 持久化图重放 / 覆盖token | 3 / 6144 | 12 / 6144 |
| prefill/decode重叠迭代 | 0 | 12 |
| Ready / 请求峰值 / 结束后3秒 GiB每卡 | 17.744 / 18.371 / 18.371 | 17.744 / 18.371 / 18.371 |

基线127次decode均为batch16；候选batch4/8/12各8次，batch16为115次。候选多复用90个前缀token，实际prefill工作量更少，却仍使整波请求窗口增加104.916ms。已有prefill图覆盖token数未减少，但大批2048×16变为小批512×4，批次数增多，混合期间增加小批decode工作。

候选96个超过50ms的内容间隔全部发生在所有请求取得首token之前。稳定阶段P99基本持平，回退集中在prefill/decode混合阶段。平均TTFT下降与TTFT P99上升同时出现，说明先服务部分请求的代价由较晚请求和已开始输出的请求承担。

上轮同机vLLM0.35.0为896.124 token/s、平均TTFT754.807ms、请求完成P99 2284.949ms：候选平均TTFT达到相近水平，但吞吐低1.64%、请求完成P99慢38.038ms，不能宣称全面追平。全程流式间隔P99仍低于该轮vLLM的209.275ms，但已丢失原Ember约10ms的优势幅度。

## 验证与处置

81项服务器CPU检查通过，覆盖分页压力、重算/COW、工作集推进、device future、原接纳窗口及HTTP流协议。正式32条输出文本与重新分词token ID全部匹配参考，SSE/usage通过，四rank LOAD零capture；原始流/normalized/NVML独立重算一致，测量期间生产身份不变。

本次生产增量仅调度、配置、CLI/benchmark连接及相关CPU测试。候选源码和patch冻结后，逐文件校验并恢复到本轮开始的内容，保留已有dirty成果。后续应优先定位小批prefill的GEMM效率和混合执行的GPU资源争用；现有“两个stream并发”并不保证足够细粒度的decode推进，不能仅靠调整公平性和预算同时得到全部收益。

服务器证据：`experiments/runs/ttft-c16-20261208/`，含 `diagnostic/`、四rank事件记录、`profile/trace.nsys-rep`及SQLite/分类、`baseline/`、`candidate/`、`analysis.json`、`cpu-tests.log`、冻结候选。运行、分析、备份及恢复脚本和轻量证据副本在 `experiments/results/ttft-c16-20261208/`。Nsight诊断输出通过，关闭时记录TP group shutdown异常；其清理记录确认无残留GPU进程，不作为正式性能结果。正式两组均完成正常输出和清理。

GPU使用有效预约 `r_e932d2c1b45842b191d4f726b581bb60`，无新claim，进程清理、reserve保留。

边界：每组一次短波次，外部框架数字来自紧邻上轮而非本轮重测；同时调整工作集与已有mixed预算，不能分别分摊贡献。CUDA event区间包含排队或主机供给间隙，kernel分类只分析首批prefill；HTTP内容间隔不是纯GPU耗时。更少前缀计算和不同批次形状均已记录；未外推持续到达、公平性或其他并发。
