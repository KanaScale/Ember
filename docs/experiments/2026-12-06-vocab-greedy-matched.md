# Greedy 前后统一口径 LOAD：单轮吞吐低 3.92%

统一预热和诊断顺序后，greedy版输出吞吐65.680→63.107 token/s，实际显存少98 MiB/卡。整批多1.271s，其中82.1%的新增时间出现在不执行词表投影的prefill调用中。生产实现保持原样，本轮完成两组各一次LOAD及分段定位。

后续已完成[局部开销定位与融合修复](2026-12-06-greedy-fused.md)：B1原候选路径确实更慢，融合后模型单轮吞吐恢复并保留100 MiB/卡实际显存收益；本页保留修复前的原始结果。

## 配置与计时

假设：此前吞吐差异可能来自预热或诊断顺序；本轮固定这些条件，比较接入greedy前后的完整LOAD版本。Qwen3-32B BF16、TP4、GPU4–7、C64、context4096、chunk128、64×2048输入→32输出；物理KV统一240组/7680 MiB/卡，其余累计优化相同。

两组依次执行：LOAD至Ready → 同一条2048→32请求预热 → 清空全部前缀并回收KV至padding组 → 一次C64冷批 → 显存采样 → 28图正确性诊断。直接使用各自合格SAVE产物；运行顺序为优化前、greedy，无新增SAVE或性能重测。

计时均使用h20服务器`time.monotonic`。总耗时从`generate_many`调用至返回，包含tokenization、调度和结果处理；prefill/decode分别累计`prefill_batch`/`execute`同步RPC的墙钟时间，包含IPC、输入准备、附带KV映射、GPU执行和采样。worker原路径在返回前同步stream或完成D2H，计时未添加额外GPU同步。其余耗时为总耗时减两类RPC累计时间。

## 核心数据

| 指标 | greedy前 | greedy后 | 变化 |
| --- | ---: | ---: | ---: |
| 输出吞吐 | 65.680 token/s | 63.107 token/s | −3.92% |
| 整批耗时 | 31.181s | 32.453s | +1.271s / +4.08% |
| Prefill RPC累计 | 26.473s | 27.546s | +1.073s / +4.05% |
| Decode RPC累计 | 1.894s | 1.956s | +0.062s / +3.28% |
| 其余耗时 | 2.815s | 2.951s | +0.136s |
| 请求后NVML | 24451 MiB/卡 | 24353 MiB/卡 | −98 MiB/卡 |
| 进程启动至Ready | 21.202s | 18.958s | −2.243s |
| 引擎构造至Ready | 21.145s | 18.900s | −2.245s |

两组实际prefill均131072 token/765次RPC，decode均1984 token/125次RPC；64个首token由prefill产生。逐调用类型、token数、采样数、decode batch序列完全相同；前缀命中0、抢占0、接纳等待626，KV驻留与峰值均7680 MiB/卡。64×32输出逐位一致并匹配既有正确性样本；两组各28图诊断通过，四rank LOAD capture均0。

## 差异定位

| 调用类别 | 次数/组 | greedy前 | greedy后 | 增量 |
| --- | ---: | ---: | ---: | ---: |
| 不执行词表投影的prefill | 715 | 24.629s | 25.673s | +1.044s |
| 执行词表投影的prefill | 50 | 1.844s | 1.873s | +0.029s |
| Decode | 125 | 1.894s | 1.956s | +0.062s |

`DenseForCausalLM.prefill_batch`在没有采样行时直接返回主干结果后的`None`，跳过词表投影及greedy候选计算。新增整批耗时的82.1%落在这715次调用中；带投影prefill与decode合计增量0.091s。旧预热/诊断口径差异消除后仍观察到吞吐下降，下一步定位应覆盖模型主干执行环境与分配布局，并单独测量候选路径成本。

## 证据

- 优化前：`graph-memory-20261206/source-v1.tar.gz`，SHA256 `f58e683a8ced1475dd6cddf7bb743e74ea5d1158d9ff1d651ec259c2bce25896`；归档为同目录`candidate/candidate/ember-archive`。
- Greedy：`vocab-greedy-20261206/source-v1.tar.gz`，SHA256 `b2fa331f7c20bfa76aeae0b07e7f5fc85be4a23fa3665a8d2b972b30858b843a`；归档为同目录`model/archive`。本地83份生产源码与该冻结包逐字节一致。
- 两组生产差异仅greedy接入的9个文件；Runtime保持v4，ops SHA256 `61afdcf610d3ef3d44835b78c794736e8e58d5e372977f02918010a5be9a72e2`，hook SHA256 `e011175215eac81c15029dd6a6d4dbc8b613887adb2263494931b0784ee16adc`。完整源码、归档元数据和计时脚本哈希见`identity.json`。
- 入口：[共同计时脚本](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/compare_vocab_greedy_load.py)、[两组运行器](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_vocab_greedy_load_comparison.py)。原始证据：`experiments/results/vocab-greedy-matched-20261206/evidence/`下的`comparison.json`、`phase-analysis.json`、两组`summary.json`、worker日志和调度记录；服务器同名`experiments/runs/`目录。
- 使用GPU4–7北京时间20:00–22:00预约`r_bd417c97e04d493f94ccb03a94f3e938`；作业已清理，GPU无遗留进程，无新增claim，预约保留。

适用说明：每组一次，阶段数据是含CPU/IPC的同步RPC墙钟，不能等同纯GPU kernel耗时；本轮确认统一口径下仍有下降样本，尚不能判定稳定回退或排除运行波动、布局等间接影响，尤其不能把3.92%全部归因于greedy新增算子。两组启动为顺序运行，文件/模块缓存未隔离，启动差异不作加速结论。显存为请求后NVML采样；GPU资格及数据限本配置，当前greedy尚未达到“吞吐无回退”的验收结论。
