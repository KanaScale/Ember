# Decode GPU、主机与 HTTP 时间线

后续[SG同口径算子对照](2026-12-08-sglang-decode-comparison.md)已完成：两边GEMM基本相同，当前优先级改为Tensor Core decode attention、Q/K与KV准备融合，再精简主机元数据。下文保留前轮Ember单边定位证据；“图内空隙”包含未计入kernel的memcpy，新报告已补齐。

2026-12-08：沿用三组对照的短单请求与热前缀C16，完成独立基线/诊断LOAD及图内kernel采集。结论：**稳定decode周期约96%在GPU图内，优先定位小M GEMM和长上下文decode attention；C16另有约4.8ms结果发布延迟，与主机调度占用Python线程执行时间相吻合。** 没有修改生产实现或新增优化开关。

## 配置和测量

Qwen3-32B BF16、H20 GPU4–7、TP4，原累计优化全部开启、物理KV240组、24576MiB预算，复用`three-way-metrics-20261208e/results/ember-archive`。短请求128→128、C1；热前缀为16条2048→64，先完整重复一波，再测原fixture。每个场景各一次未插桩LOAD、一次时间线LOAD；均逐token对照原实验输出。服务器同机`perf_counter`记录主机/RPC/HTTP，CUDA event记录执行stream四个边界，已有完成围栏排空后统一读取，无新增逐步同步。

采样数据只写入内存，波次结束后落盘。稳定区间选择相同batch、输入位置`prompt_length+8`至`prompt_length+output_length−10`，短请求111个decode步，C16为45个满batch步。CUDA event覆盖输入准备、图replay和结果复制；GPU图间空隙用相邻事件差计算。

| 基线检查 | 短单请求 | 热前缀C16 |
|---|---:|---:|
| 未插桩吞吐 token/s | 106.728 | 1171.131 |
| 插桩吞吐 token/s | 106.770 | 1109.475 |
| 整批吞吐差异 | +0.04% | −5.26% |
| 未插桩稳定token间隔 ms | 9.244 | 12.530 |
| 插桩稳定token间隔 ms | 9.227 | 12.486 |
| 未插桩/插桩平均TTFT ms | 26.157 / 24.773 | 70.291 / 106.402 |

C16整批差异主要出现在首token及入场阶段，实际批形状也略不同；稳定区间间隔相近。本次只用稳定段定位瓶颈，不将两组整批差异记为优化收益或纯插桩成本。

## 执行关键路径

下表为rank0稳定区间均值；其他rank图时间分别为短请求8.89–8.90ms、C16 12.09–12.10ms。四rank并行，不累加。

| 执行stream时间 ms/步 | 短单请求 | 热前缀C16 |
|---|---:|---:|
| 输入准备至图开始 | 0.254 | 0.262 |
| GPU图replay | 8.859 | 12.067 |
| 输出relay/D2H提交完成段 | 0.013 | 0.012 |
| 上一步结束至下一步开始的空隙 | 0.100 | 0.145 |
| 连续decode周期 | **9.226** | **12.486** |

GPU图占周期约96.0%/96.6%。图外输入段及步间空隙合计约0.35/0.41ms；即使全部消除，也不足以解释或补齐此前相对SG的约1–2ms连续出词差距。

## 主机、回收与发布

这些是调用墙钟或结果可见延迟，与上表有重叠，不能加到GPU周期上。

| 主机阶段 ms/步或token | 短单请求 | 热前缀C16 |
|---|---:|---:|
| coordinator `plan_iteration` | 0.033 | 3.980 |
| 向四rank发送命令 | 0.058 | 1.683 |
| 等待四rank回复 | 9.105 | 6.466 |
| worker准备下一批host包（rank0） | 0.135 | 0.358 |
| worker已有GPU完成围栏等待（rank0） | 8.621 | 6.758 |
| worker收集设备token到Python结果（rank0） | 0.013 | 0.015 |
| coordinator解析完成结果 | 0.002 | 0.015 |
| coordinator发布本批结果 | 0.006 | 0.129 |
| 单token发布→HTTP线程取出 | 0.128 | 4.772 |
| HTTP线程取出→同机客户端可见 | 0.043 | 0.055 |
| 单token发布→同机客户端可见 | **0.171** | **4.827** |

短请求RPC等待接近整个周期，是在等GPU，并非9ms通信成本。C16调度与发送合计约5.66ms，大部分被前一步GPU覆盖，流上的空隙仍仅0.145ms。

`Scheduler._task`每步将完整上下文展开为`context_slots`，C16稳定段每批约3.3万个Python整数，再经四次Pipe发送。FlashInfer消费时却只取每页首slot重建页表。此处是主机成本的明确候选。752个稳态发布样本中，97.9%的HTTP取出发生在下一次`plan_iteration`结束之后，平均晚0.474ms；与GIL竞争解释一致。HTTP写出返回的墙钟可能晚于客户端已收到字节，故不用“write返回→客户端”差值估算网络耗时。

## 图内热点

另对两个配置各采一段16步稳定decode的Nsight node轨迹。按kernel的graph-launch correlation聚合，各卡舍弃采集起点前两次和终点最后一次，分析12–13次内部replay。下表为代表rank0每图kernel累计时间；只用于热点定位。

| kernel类别 | 短单请求 ms（kernel时间占比） | 热前缀C16 ms（kernel时间占比） |
|---|---:|---:|
| GEMM及split-K归并 | 5.533（64.6%） | 5.923（51.1%） |
| decode attention及merge | 0.872（10.2%） | 3.104（26.8%） |
| TP collective | 1.199（14.0%） | 1.133（9.8%） |
| norm | 0.506（5.9%） | 0.563（4.9%） |
| RoPE与其他 | 0.458（5.3%） | 0.869（7.5%） |

kernel累计时间允许少量重叠，百分比的分母按各类别累计和计算，见原始JSON。优化优先级：先做小M GEMM的针对性诊断/实现对照；长上下文C16再看decode attention与merge计划。主机侧优先减少完整slot列表构建和传输，目标先放在HTTP可见延迟与调度余量；暂不扩大流水深度，不优先优化已经很小的D2H和JSON/socket路径。

## 验证和证据

- 四次主要LOAD、两次有效Nsight LOAD的完整输出均与原fixture一致，LOAD零capture；所有测量均在h20采集。首次诊断因实验脚本局部`os`导入作用域错误在Ready前退出，修正后跳过已完成基线继续；首次NVTX范围触发未生成报告，改用CUDA profiler API后成功。失败记录保留，不计入性能对照。
- 生产源码保持`7d187b7`，94份生产文件与原三组实验快照一致。原模型/SG/Foundry/Ember Runtime身份在本轮结束后复核一致。诊断仅改隔离副本的3份生产文件及服务入口；没有重做SAVE。
- [时间线插桩](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/decode_timeline.py)、[冻结副本生成](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/prepare_decode_timeline.py)、[实验驱动](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_decode_timeline.py)、[阶段分析](../../experiments/analyze_decode_timeline.py)、[kernel分析](../../experiments/analyze_decode_kernels.py)。本地[阶段数据](../../experiments/results/decode-timeline-20261208/analysis.json)、[kernel数据](../../experiments/results/decode-timeline-20261208/kernel-analysis.json)、[清理](../../experiments/results/decode-timeline-20261208/cleanup.json)。
- 服务器根目录`/home/kanascale/Ember/experiments/runs/decode-timeline-20261208`沿原符号链接落data盘，保留原始nsys/sqlite、逐rank时间线、命令与输出；原dirty checkout未修改。时间线快照`source-v3.tar.gz` SHA256 `b8e95f6969bac16d040328f4b8648f79b99b703a7e9d2543f2a6ba2b013b9688`；后续Nsight采集模块另存hash于`final-identity.json`。轻量证据包SHA256 `b93fe51c7a2747e390895f66e37d7bb12656c2f2c0b7a86d7467d22b9d5a9e7c`。
- 使用GPU4–7已有预约`r_80faa11f55724f128fbf32aa0126ee02`，北京时间2026-12-08 10:00–12:00；本任务GPU进程已清空、无新claim、reserve保留。

适用说明：固定配置单次时间线，CPU调用均为墙钟而非线程CPU时间；CUDA event的图外段也包含等待主机提交的stream空隙。Nsight启停造成秒级扰动，其吞吐不作性能数据，内部kernel时间只用于排序，TP时间可包含rank等待。C16整批插桩对照不完全等价于稳态段，未单独因果验证GIL或slot列表成本；本次没有同深度拆解SG，不能把全部图内差额归给某一个算子。收益仍须由后续实现的正常LOAD对照验证。
