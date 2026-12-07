# 跨资源通信与归一化融合：停止推进

结论：尝试融合每个模型 step 中128处行投影归约、输出复制、残差相加与RMSNorm，正确性通过，模型吞吐下降6.36%。后续两种并行方式仍慢于原路径，已撤出生产代码；全部原型、失败日志与冻结源码保留。

配置：Qwen3-32B BF16 TP4，batch/context64、page16、chunk128、KV257页，C16、25输入/32输出，GPU4–7。原workspace共享、自动KV、整数工作区定容、fastpath全部保留；仅切换融合。每组一次SAVE/LOAD；计时均在h20采集。

| LOAD指标 | 原路径 | 融合v2 |
| --- | ---: | ---: |
| 吞吐 token/s | 1099.804 | 1029.813 |
| 请求完成 s | 0.465538 | 0.497178 |
| API启动 s | 19.033084 | 21.608755 |
| 进程→Ready s | 19.090440 | 21.666141 |
| NVML MiB/卡 | 17179 | 17177 |

v2四rank七bucket、teacher/chunk logits、跨组完整16×32 token与SAVE/LOAD逐位一致，LOAD零capture。融合信号/table进入ExecutionResources与图租约；allocated实际增加1536 B/卡。v2使用Torch扩展加载链；v3改为轻量缓存loader后继续只做局部检查。

后续CUDA event单次测量8组通信+norm：v3并行读取为0.137–0.153 ms，原路径0.098–0.114 ms；v4按rank分工再广播为0.155–0.204 ms，原路径0.097–0.121 ms。两者均逐位通过但更慢。现有后端one-shot归约替换也通过，四rank时间变化有正有负，没有明确收益，未接入主线。

证据：h20 `experiments/runs/reduce-norm-20261206/` 保存v1–v4源码、内核结果、实际CuTe PTX与one-shot检查；`reduce-norm-model-20261206/` 保存模型两组SAVE/LOAD、身份、计时及清理状态。本地同名results目录保存源码与证据包。首版v1按旧CUDA norm顺序实现，出现2个BF16元素不一致；改为已安装CuTe实际归约顺序后通过。one-shot第一次检查因漏预热norm而capture失败，补预热后通过，旧日志保留。

适用说明：只有v2完成全模型SAVE/LOAD；v3/v4仅具局部GPU资格。NVML少2 MiB没有对应allocated收益，不计作优化；单次局部计时不能外推模型性能；启动回退未做独立消融归因。PTX语义参考[NVIDIA规范](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html)，未放宽原精度门槛；此路径已停止，生产路径保留本轮前的通信实现。
