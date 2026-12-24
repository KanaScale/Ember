# Ember 启动时间与主机缓存

**权重全部驻留内存，仍不足以保证两次启动条件相同。** 同机新进程 LOAD 从 9.897 秒降至 4.642 秒。5.255 秒差距中，4.085 秒发生在开始读权重之前，1.206 秒发生在读取和传输期间，最后一次传输完成至就绪反而少用 0.036 秒。

## 两组独立对照

Qwen3-32B BF16，H20 × 4，TP4，Ember `0d2268b`，Foundry v4，`archive-p17a`。从创建进程前计时至引擎就绪，离线 SAVE 和文件预读单独计时。

| 控制变量 | 第一种状态 | 第二种状态 | 主要观察 |
|---|---|---|---|
| 依赖文件页缓存，权重保持驻留 | 依赖冷，8.051 s | 依赖热，4.709 s | Worker 导入 PyTorch 从 4.395 s 缩至 1.275 s，四进程合计读盘从 741.2 MiB 降至 0。 |
| 权重访问历史，依赖保持热态 | 刚预读，5.669 s | 再次 LOAD，4.636 s | 两组权重均全部驻留。读取与传输从 2.465 s 缩至 1.281 s，读取期间转入活跃列表的文件页从约 1,422 万降至 133 万。 |

1. **依赖导入会推迟权重读取。** 原首轮到 3.121 秒已完成权重地址映射，但 [Worker](../../ember/distributed/worker_runtime.py#L212) 导入 PyTorch 和后端依赖后，在 7.189 秒才放行[读取线程](../../runtime/weight_transfer/bootstrap.inc#L94)。复测在 2.990 秒就已放行，早于地址映射完成。
2. **首次访问的额外耗时集中在主机。** 刚预读时，每卡[并行读取并填充锁页缓冲区](../../runtime/weight_transfer/transfer.cpp#L210)用时 2.268–2.334 秒，再次 LOAD 用时 1.141–1.165 秒。两组在设备绑定至资源恢复期间均未观测到 Worker 读盘。

## 后续比较口径

分开记录首次启动、仅预读权重、同机新进程重启。比较重启时，各框架先按相同配置完整启动一次，退出后再新建进程计时。记录依赖读盘量、权重预读方式和访问历史，并分别保留地址映射、读取放行、开始读取与传输完成时刻。

## 反序复测时间线

按 SGLang → vLLM → Ember 的顺序在同一组卡上运行。[同轴对比](https://github.com/KanaScale/Ember/blob/65a2a83bfe0f69c7f2dc49b7490adc067dab0729/figures/timeline/comparison.png) · [Ember](https://github.com/KanaScale/Ember/blob/65a2a83bfe0f69c7f2dc49b7490adc067dab0729/figures/timeline/ember-startup.png) · [vLLM](https://github.com/KanaScale/Ember/blob/65a2a83bfe0f69c7f2dc49b7490adc067dab0729/figures/timeline/vllm-startup.png) · [SGLang](https://github.com/KanaScale/Ember/blob/65a2a83bfe0f69c7f2dc49b7490adc067dab0729/figures/timeline/sglang-startup.png)

每组一次，四次诊断各校验 5 条请求，token ID 和文本均与参考一致。原始两轮缺少同期读盘量和内核页状态记录。补测支持上述解释，但无法单独量化页激活开销。两项对照会改变阶段重叠，不能直接相加或将 4.642 秒视作完全冷启动的稳定值。
