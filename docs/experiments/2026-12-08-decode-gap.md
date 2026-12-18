# Decode 页表调度与共同停顿定位

2026-12-08：**保留此前准备融合/紧凑上传，在其上增加页表形式的decode调度元数据。** 短请求吞吐116.722→116.623 token/s（−0.08%，持平），热前缀C16 1451.619→1469.801（+1.25%）；显存不变。C16调度和发布等待明显减少。额外尝试的FA2规划绑定无整批收益，已撤回，冻结源码/验证/实验保留。

## 定位与实现

沿用Qwen3-32B BF16/H20 GPU4–7/TP4、短单请求128→128、热前缀C16/2048→64，其他累计开关、原fixture、物理KV预算保持。正式基线和每个候选各一次LOAD；诊断另外各一次LOAD，h20同机单调时钟、CUDA events和host记录，不把插桩吞吐当正式结果。基线来自 `decode-prepare-20261208/source-v2.tar.gz`，全部复用该轮 `results/ember-archive`，本轮无需新SAVE。

**短请求：** 基线诊断最大rank图内均值8.245ms，与此前SG约8.251ms接近；rank0输入填充阶段约0.193ms，attention规划host约0.124ms，流间隙约0.071ms。主要剩余方向是图外提交和元数据传输，而非GEMM或继续修改attention kernel。

**C16共同停顿：** 最终候选诊断在序号35、输入位置约2080–2081（约第32个输出token）复现。四rank的 `KVVirtualMemory.update` 为10.504/10.444/8.559/10.007ms；对应GPU流间隙10.636/10.689/8.659/10.114ms。协调端等待19.490ms；附近调度仅0.093–0.097ms、发布约0.052ms，无重叠GC。证据将该次停顿定位到前一图完成之后、下一图提交之前的**物理KV映射更新边界**。

保留的实现只改三份生产文件：`scheduler.py` 给TokenTask增加可选 `context_blocks`；TP引擎在FlashInfer paged路径选择紧凑表示，调度器直接从已分配的request.blocks构造页表和write_slot；`execution_plan.py`直接消费页号。dense/native路径保持原context_slots，逻辑页申请、COW、chunk切分、资源地址、设备包和图合同保持。C16/位置2080的CPU样本，context元素33296→2096，序列化StepPlan 100576→6952 B。

| 稳定段诊断指标 | 短请求 基线→页表版 | C16 基线→页表版 |
|---|---:|---:|
| 调度plan_iteration均值 ms | 0.034→0.013 | **3.944→0.082** |
| 四rank发送均值 ms | 0.063→0.051 | **1.631→0.722** |
| 发布到同机HTTP客户端均值 ms | 0.185→0.142 | **4.868→0.487** |
| 发布到客户端P95 ms | 0.212→0.172 | **5.558→0.789** |

原调度的大部分已被GPU执行覆盖，因此主机时间显著减少只转化为小幅吞吐收益；它同时降低了发布等待。最终候选诊断抓到的KV更新停顿仍存在，不能宣称该优化消除了共同停顿。

## 正式LOAD与尾延迟

| 指标 | 短请求 基线→页表版 | 热前缀C16 基线→页表版 |
|---|---:|---:|
| 吞吐 token/s | 116.722→116.623 | 1451.619→1469.801 |
| 稳定间隔均值 ms | 8.439→8.449 | 10.061→9.878 |
| 稳定间隔P95 ms | 8.495→8.513 | 10.737→10.086 |
| 稳定间隔P99 ms | 8.692→8.722 | 19.596→14.337 |
| 全段间隔P95 ms | 8.495→8.548 | 10.706→10.190 |
| 全段间隔P99 ms | 8.692→8.722 | 19.928→21.471 |
| 全段最大间隔 ms | 8.732→8.772 | 25.994→22.126 |
| TTFT均值 ms | 24.870→24.515 | 64.457→59.641 |
| 启动至Ready s | 19.440→19.743 | 19.441→19.246 |
| 请求期峰值显存 MiB/卡 | 16901→16901 | 17573→17573 |

C16稳定间隔均值下降1.82%，稳定P99下降5.259ms；全段P99增加1.543ms，最大间隔下降3.868ms，尾延迟并非全面改善。短请求P99增加0.030ms，吞吐保持原水平。

随后单独试验在初始化后绑定合格FA2的固定planner参数，保留每步动态split及同步metadata复制。8项局部跨长度GPU检查、完整输出和零LOAD capture通过，但短请求116.623→116.687（+0.06%）、C16 1469.801→1432.158（−2.56%）；C16最大间隔22.126→35.630ms。虽然稳定均值略降，整批吞吐无收益，**已撤回新增planner，保留页表调度**。该失败说明仅减少通用Python规划检查不足以解决复制同步和VMM停顿。

## 验证与证据

- 最终57项相关CPU检查通过：调度、prefix、页表/dense元数据一致、padding、pickle、worker准备、token relay和资源合同。正式六次LOAD及前后四次诊断LOAD全部输出与原fixture一致、四rank零capture，沿用原25图/rank。未新增SAVE、未改Foundry Runtime。
- 最终94份生产Python源码与本地逐字节一致，相对上轮只改 `execution_plan.py`、`scheduler.py`、`tp_engine.py`；服务器dirty checkout未覆盖。原SG/Runtime/模型config与index身份、stock校验通过。
- [正式实验驱动](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_decode_gap.py)、[指标分析](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/analyze_decode_gap.py)、[撤回planner的局部验证脚本](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/validate_decode_planner.py)；局部验证须使用冻结 `candidate-planner`，当前主线已无该类。
- 本地[LOAD指标](../../experiments/results/decode-gap-20261208/load-analysis.json)、[基线诊断](../../experiments/results/decode-gap-20261208/analysis.json)、[最终诊断](../../experiments/results/decode-gap-20261208/final-diagnostic-analysis.json)、[停顿证据](../../experiments/results/decode-gap-20261208/stall-evidence.json)、[源码身份](../../experiments/results/decode-gap-20261208/final-identity.json)、[CPU日志](../../experiments/results/decode-gap-20261208/cpu-final.log)、[清理](../../experiments/results/decode-gap-20261208/scheduler-after.json)。
- 服务器根目录 `/home/kanascale/Ember/experiments/runs/decode-gap-20261208` 落data盘。最终源码 `candidate-source.tar.gz` / `candidate`，SHA256 `f725fa6bd208184fad9ae2e76ab91b60a457562d9c9421f34e287cb17b5d58ea`；撤回版本 `planner-source.tar.gz` / `candidate-planner`。诊断副本及driver在各自归档中冻结。轻量证据包SHA256 `8dd092fe6643a2f7ea7c7553f2e0e259ce0be9c33c1eefce01ee654bf461855f`。
- 使用GPU4–7已有预约 `r_6eb18b28a0c64993b1ad97491bdff718`，北京时间12:00–13:00。作业已清空、无新claim、reserve保留。

下一步优先对VMM更新拆分cuMemCreate/cuMemMap/cuMemSetAccess/释放，并在当前物理预算及回收协议内尝试提前准备有限物理backing；不得提前分配逻辑页而改变prefill形状。短请求其次检查三次同步metadata复制与图提交间隙；本轮不保留无收益的固定planner。

适用说明：各组一次LOAD，诊断有插桩扰动；原历史停顿没有阶段记录，本轮捕获的是相同位置附近的同类停顿，不能逐事件追溯等同。当前归因到KV更新方法，尚未分离具体driver子调用；共同停顿尚未消除。稳定段和全段尾延迟如表，不能宣称全部改善；未复测SG或完整七场景矩阵，不更新跨框架排名。页表元数据要求协调端与worker同版运行，但不改变持久化图身份，复用了既有归档。
