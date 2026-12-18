# EP 稳定 decode 迟到定位（2026-12-11）

后续GPU对照已完成，见[同输入专家结果](2026-12-11-ep-same-input-moe.md)：64行CuTe tactic局部耗时减少42.16%，生产接入与整模型验收待进行。以下保留首次trace定位与当时分配状态。

结论：当前 trace 中 AllReduce 的主要等待源是前面的本地专家 GEMM 耗时不均；下一项优先比较小 token 数的专家计算，而不是直接更换通信协议。GPU4–7 当前被其他用户预约并占用，同输入 GPU 对照尚未运行。

## 已有 trace 拆分

使用 `ep-attention-dp-fused-profile-20261211/trace2.sqlite`，Qwen3-30B-A3B BF16、H20 EP4、完整 fused prefill + attention DP，未启用后续设备 relay。以 graphNodeId/correlationId 分组，四 rank 各96个完整1348-kernel重放，剔除末尾不完整图；最后一次 eager 专家 kernel 结束于 trace 2.941658s。选择其后重放、各去掉首尾两步，最终76步（ordinal18–93）、3648个对齐的层。每步校验四 rank 时间窗重叠、节点顺序相同、各48次 AllReduce。

| 稳定段指标 | 均值 | P95 |
| --- | ---: | ---: |
| 两个专家 GEMM 开始的 rank 间时间差 | 0.871 μs | 1.556 μs |
| 两个专家 GEMM 累计耗时的 rank 间差 | 41.007 μs | 79.872 μs |
| AllReduce 开始的 rank 间时间差 | 41.568 μs | 81.014 μs |
| 最后 rank 到达至全部归约结束 | 5.811 μs | 6.238 μs |
| 各 rank AllReduce kernel 持续时间 | 27.057 μs | 66.400 μs |

专家耗时差与归约到达差 Pearson 相关系数0.99936。87.72%的层中，专家累计耗时最大的 rank 最后进入归约；迟到 rank 并不固定，rank0–3分别912/889/736/1111次。输入已几乎同步到达专家 GEMM，差异主要在专家计算内部形成，而非逐层 CPU 提交。

最明显例子为重放59、层23：四 rank 专家 GEMM 为155.648/67.616/34.304/87.200 μs，相应 AllReduce 为5.696/92.640/129.184/72.864 μs。算得最快的 rank 在归约中等得最长。此处不能把129 μs当作该 rank 的纯通信开销。

稳定段四 GPU kernel 累计时间中，两个专家 GEMM 合计40.75%、AllReduce13.69%、确定性unpermute5.43%、AllGather4.34%。旧混合统计的AllReduce29.3%含prefill/初始化等图外阶段；最长152.6ms归约早于首次图重放，不属于稳定decode。专家两GEMM每层跨rank平均80.56μs，最慢rank平均101.85μs；关键路径需要看最慢rank，不能只看四卡平均。图重放跨卡包络平均10.119ms，重放间GPU空隙平均1.999ms；这份trace属于未启用relay且有profiling开销的旧配置。

## 同输入对照准备

新脚本 `experiments/runtime_ep_same_input_moe.py` 已准备CPU fixture：保存的真实Ember首层24-token输入最后四行，形状4×2048；固定CPU FP32 gate生成top8与归一化分数，共享官方BF16专家权重。四个专家分区分别接收10/10/8/4条路由，命中7/7/7/4个专家。输入、路由、分数、来源及模型manifest均记录SHA256。

计划顺序使用原Ember环境FlashInfer0.7.4、vLLM环境FlashInfer0.7.6.post1及SGLang环境Triton本地专家接口。四个专家分区在同一张获分配GPU上顺序计时；每组一次CUDA-event图重放计时，100次replay仅用于摊薄计时分辨率。对照固定x/top-k/分数/权重，使用FP32局部专家参考核对数值，分别保存输出。该入口隔离本地专家计算；vLLM实际autotune缓存配置还需在执行时核对，不能把默认CuTe调用直接称为完整vLLM路径。

CPU fixture准备及两脚本AST检查通过，GPU接口/正确性/计时均待验。2026-12-11北京时间17:12查询GPU4–7均不可用且被其他用户进程占用，未申请或持有claim，未运行GPU作业。已有本用户reserve `r_4b1928cd531944619aa1a0c6b557e51b` 为12月12日10:00–13:00，保持不变；没有安排自动作业。

## 证据与复现

- 分析入口：[runtime_ep_trace_stragglers.py](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_trace_stragglers.py)。服务器执行：`python3 experiments/runtime_ep_trace_stragglers.py experiments/runs/ep-attention-dp-fused-profile-20261211/trace2.sqlite experiments/runs/ep-stable-decode-diagnosis-20261211/trace-analysis.json`。
- 固定输入入口：[runtime_ep_same_input_moe.py](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_same_input_moe.py)，`--prepare`为纯CPU路径；GPU模式要求`--backend cute|triton --label NAME --gpu 4 --allocation VALID_ID`，启动前校验有效分配和GPU占用。
- 数据盘 `experiments/runs/ep-stable-decode-diagnosis-20261211/`：`trace-analysis.json`含逐层/逐步数据，`fixture.pt/json`、`allocation-status.json`、`identity.json`。trace SHA256 `9ec2455bf5d4c53507e8add7f2bcf3db3c7faef384aa8bdadb0d80e41f580f66`。
- 当前服务器HEAD `b95805039828cc7091abbbb8705f81e63eac64b3`，既有dirty保留；本轮只新增诊断脚本/结果/文档，无生产变更。

边界：旧trace无token路由张量，已定位耗时不均产生于专家GEMM，但尚不能区分活跃专家数量、专家tile分配、kernel占用率或其他设备因素；固定fixture来自prefill真实张量，并非稳定decode当时的路由。profiling数值不替代无插桩端到端性能，kernel累计占比与最后到达后的尾部也不是可直接获得的加速上限。当前优先级是定位结论，尚无新优化收益或三后端同输入GPU结果。
