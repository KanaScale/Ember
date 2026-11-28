# h20：SGLang TP2 Custom AllReduce 原生开关筛选

> 2026-11-28，北京时间 23:00–23:41。目标是先检查一个被 Foundry 集成关闭的原生优化在当前负载中是否有收益，再决定是否值得做 Foundry SAVE/LOAD 对照。本文只报告原生 SGLang 实验。

## 假设与边界

[Foundry 的 SGLang pin](../research/Foundry_框架兼容性损失与Ember机会_证据梳理.md#43-通信优化禁用理由明确性能代价仍需实验)要求关闭 Custom AllReduce，原因涉及 CUDA IPC 注册与 Graph 恢复的时序。先在**不加载 Foundry**的 SGLang 0.5.23 中，固定 Qwen3-32B BF16、TP2 和请求负载，仅切换 `--disable-custom-all-reduce`，检查原生 Custom 路径相对 NCCL 回退路径是否有可重复收益。即使有收益，也不能把原生 Custom→NCCL 的差额直接称为 Foundry 损失：Foundry 可启用 torch symmetric memory 等替代路径，本轮没有测它们。

## 环境与方法

- h20 的物理 GPU 6、7，NVIDIA H20，TP=2；模型 `/home/kanascale/models/Qwen3-32B`，BF16。`config.json` SHA-256 为 `97e295b63283935788fac5e4f8860862a56d4089538cafc93f0431f2ebe483bb`，权重索引 SHA-256 为 `bed42c6c55274bc08a1f616bceb3bcb84b3f02cb6584c573bd18c6519291ecd0`；这两个指纹不等于逐片权重校验。
- SGLang 0.5.23；计时脚本在 Ember `937d6fb`，派发 profiler 在 `4db57e0`。原始服务命令和环境在[四臂摘要](../../experiments/results/h20-2026-11-28-sglang-tp2-custom-ar/screen-summary.json)。两种配置除了 `--disable-custom-all-reduce` 完全相同，均关闭 FlashInfer AllReduce Fusion 与 PCIe IPC AR；decode 使用 full CUDA Graph、bucket 1/8/32，prefill Graph disabled；`max_running_requests=32`、context 256、关闭 radix cache。
- 每个服务独立启动，顺序为 **Custom→NCCL→NCCL→Custom**。各服务 ready 后预热一次，随后分别以并发 1/8/32 发送同一提示词，每请求贪心生成固定 64 token、`ignore_eos=true`，各并发重复三轮。每轮原始 token、同机 SSE 逐 token 到达、TTFT、完整请求时间、服务端 e2e 和批次吞吐保存在 h20 `/home/kanascale/Ember/experiments/runs/tp2-custom-ar-2026-11-28d/`；本机也下载至被 Git 忽略的 `experiments/runs/tp2-custom-ar-2026-11-28d/`。**客户端和服务均在 h20，连接 `127.0.0.1`；SSH 文件传输发生在实验之后。**
- `output_tokens_per_second` 为同轮完成的输出 token 总数除以最早请求开始至最后请求结束的墙钟时间；表中每臂取三轮中位数。`ttft_seconds` 和 `server_e2e_seconds` 是对应臂中所有请求的中位数。没有打开 profiler 的数据才用于本表。

## 结果

| 并发 | Custom ① tok/s | NCCL ① tok/s | NCCL ② tok/s | Custom ② tok/s | 相邻配对 Custom 增幅 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 78.745 | 72.491 | 72.477 | 78.964 | +8.63% / +8.95% |
| 8 | 554.884 | 518.834 | 520.430 | 555.868 | +6.95% / +6.81% |
| 32 | 1778.423 | 1688.376 | 1688.464 | 1779.408 | +5.33% / +5.39% |

两次 Custom 和两次 NCCL 的顺序反转后，三种并发的差异均同向；同模式的两次重启差异远小于相邻配对差异。服务端 e2e 中位数也同向：并发 1 为 Custom 约 0.809–0.811 s、NCCL 约 0.881–0.882 s；并发 8 为 0.912–0.914 s 对 0.977–0.979 s；并发 32 为 1.131–1.132 s 对 1.193–1.194 s。[完整摘要](../../experiments/results/h20-2026-11-28-sglang-tp2-custom-ar/screen-summary.json)保留每臂 TTFT 与命令。本轮是单次时段、一个模型和一个短上下文负载上的**原生筛选阳性**，尚不是跨机器、跨日期的稳定百分比，更不是 Foundry LOAD 收益。

### 输出与数值一致性

四臂每个 SSE 请求都完整返回 64 个 token，`all_passed=true`；但 `all_outputs_match_reference=false`。并发 1 的所有轮次输出相同。并发 8 每臂的 24 个请求里，Custom 出现三种序列，计数为 14/6/4；两次 NCCL 各出现其中两种，计数为 21/3。两次 Custom 的分布彼此相同，两次 NCCL 也相同；分歧最早从第 26 个输出 token 开始。并发 32 的每臂 96 个请求里，两种路径均出现相同的两种序列，计数都是 93/3，最早分歧在第 50 个 token。完整 token ID 保留在上述原始结果中。

因此不能声称当前配置有逐请求严格 token 等价；并发 8 的额外 Custom 序列需要进一步检查。温度 0 不保证不同并行路径的浮点归约与近似平局始终产生同一 argmax；目前还没有记录分歧位置的 logits，不能据此断定是模型数值容差内的分歧还是实现错误。性能筛选保留完整固定长度请求，但正确性问题单独标记，不把 `all_passed` 当成精确输出验收。

### 实际派发核验

四臂服务日志中，两次 Custom 均有 `All Reduce config` 初始化记录，两次 NCCL 没有。随后独立领取 GPU 6、7 的短时 claim，沿用原四臂的两种服务命令，在服务 ready 后用 SGLang `/start_profile`、`/stop_profile` 捕获单个 16-token 请求；两种模式该请求的 token 完全相同。两张 TP rank 的 GPU trace 给出：

| 模式 | 实际 GPU kernel | TP0 次数 | TP1 次数 |
| --- | --- | ---: | ---: |
| Custom | `sglang::all_reduce_1shot_push_kernel<__nv_bfloat16, 2u, true>` | 3096 | 3096 |
| NCCL | `ncclDevKernel_AllReduce_Sum_bf16_RING_LL` | 2322 | 2322 |

[Profiler 摘要](../../experiments/results/h20-2026-11-28-sglang-tp2-custom-ar/dispatch-summary.json)和[内核计数](../../experiments/results/h20-2026-11-28-sglang-tp2-custom-ar/kernel-counts.json)记录来源。原始压缩 trace 保留在 h20 `/home/kanascale/Ember/experiments/runs/tp2-custom-ar-dispatch-2026-11-28/`，本机 `experiments/runs/tp2-custom-ar-dispatch-2026-11-28/`。**Profiler 内的内核次数只证明实际派发，不拿其耗时或次数比较性能。**

## 预检修正与资源清理

首轮预检的 240 秒服务 ready 超时在 32B 权重还未加载完时触发，脚本已调整为最多 900 秒且受预约剩余时间约束。下一轮客户端错误地让不同并发级别共用一个 token 参考，已改为分级别记录；随后发现同一级别内确有输出分歧，已将完整请求与精确输出一致性分开报告。失败尝试均在计时完成前中止，未混入上表；其服务进程经调度器监测确认已退出。

正式四臂实验使用预约 `r_b89b30afd7a747d1936abe212938ef9f`，原计划北京时间 23:00–00:00；完成且 GPU 监测清空后于 23:26:31 取消剩余时段。派发核验使用即时 claim `c_be9dc476bfbe4a4799d37925b0b4e0df`，北京时间 23:36:26–23:41:21；服务退出且 GPU 监测清空后已释放。两次都使用物理 GPU 6、7，没有把 Windows→SSH 转发的 SSE 到达时间用于性能结论。

## 下一步决策

1. **先测真实 Foundry 兼容替代路径。** 在相同原生 SGLang 负载中比较 Custom 与 `--disable-custom-all-reduce --enable-torch-symm-mem`，用短 trace 确认替代路径实际派发，并继续分开记录完整请求与严格 token 一致性。若 torch symmetric memory 追平或超过 Custom，就不能以本轮 Custom→NCCL 差额作为 Ember 可回收收益。
2. 若兼容替代路径确实稳定较慢，再在固定版本的 Foundry+SGLang SAVE/LOAD 下重做同口径对照，区分**关闭优化的兼容性代价**与**Graph Restore 本身的代价**；优先尝试在成熟框架或 Foundry 局部恢复 IPC/资源生命周期，而非先扩建 Ember。
3. 对并发 8 的第三种 Custom 输出，在分歧 token 附近检查 logits 和调度 batch 形状。只有确认数值边界与正确性要求后，才能给该通信候选下功能验收结论。
