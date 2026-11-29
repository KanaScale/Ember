# h20：Custom push 流式输出分歧诊断

承接 [Custom push 恢复原型](2026-11-29-h20-sglang-custom-push.md)。待解释的问题是并发 8、每请求 64 token 时出现多个贪心输出序列，且 LOAD 和原生 Custom 的序列计数不总相同。前一次非流式 API logprob 实验未复现原流式负载第 26 token 的分歧，不能据此判定原问题已解决。

## 方法与边界

固定原来的 prompt、`stream=true`、temperature=0、ignore_eos、同机回环客户端和完整 token 验收。客户端额外保存响应中的请求 ID，不请求 API logprobs。服务端在 `TpModelWorker.forward_batch_generation` 的模型 forward 之后、采样之前记录 rank 0 的 raw top-5 logits、argmax、请求 ID、序列长度、实际 batch 大小、行号以及 `can_run_cuda_graph`。只支持本轮固定提交的普通生成路径，张量行数和请求数不匹配时明确失败。

诊断在读取 logits 时同步 GPU，也会增加日志开销，因此会改变调度时序。这轮数据只用于分析输出分歧，**所有耗时均不能加入吞吐比较**。保留原流式请求有助于缩小与既有负载的差别，但不能声称观察完全无扰动。

`prepare_sglang_batch_diagnostic.py` 校验固定 worker 文件的 SHA256 后备份并插入钩子；只有 `EMBER_BATCH_DIAGNOSTIC=1` 时记录数据，实验结束恢复原文件。`analyze_sglang_batch_diagnostic.py` 按请求 ID 和输出位置连接客户端与服务端记录，要求每个实际输出 token 等于记录的 argmax；缺失、重复或错位记录均拒绝分析。比较不同输出序列的第一个分歧，并保留该位置 logits 与此前 batch 变化历史。

## 本轮安排

- 模型、环境、归档与上轮一致：Qwen3-32B BF16，SGLang `b8eab207d843333be3a5a6739678dd59fe47e89a`，Foundry `0.1.0rc5`，已保存的 push archive。
- 原生 Custom → 独立 LOAD → 原生 Symm → 原生 Custom，每臂并发 8、6 轮、每请求 64 token。
- GPU 4/5，预约 `r_6917f02da92b41c68c21cf2a6daa661e`，2026-11-29 16:00–17:00（北京时间）。完成后立即释放。
- 输出目录：h20 `/home/kanascale/Ember/experiments/runs/tp2-push-batch-diagnostic-2026-11-29a/`。

## 结果

四臂均完成，LOAD 确认 Foundry active 且没有原生回退。192 个测量请求的 **12,288 个 token 全部与对应请求/位置的服务端 argmax 一致**。临时 worker 补丁已经恢复为原始 SHA256；GPU 清空后，预约于北京时间 16:03:36 释放。

按完整 token 序列的 SHA256 前 12 位区分三种输出：A=`2faaeb7e4c99`，B=`1b95f8773a5e`，C=`0e97bbb214d0`。

| 实验臂 | A | B | C | prefill 分组与序列关系 |
| --- | ---: | ---: | ---: | --- |
| 原生 Custom ① | 9 | 4 | 35 | batch 1/3 → A，batch 4 → B，batch 7 → C |
| 独立 LOAD | 9 | 4 | 35 | batch 1/3 → A，batch 4 → B，batch 7 → C |
| 原生 Symm | 6 | 0 | 42 | batch 1 → A，batch 7 → C |
| 原生 Custom ② | 6 | 0 | 42 | batch 1 → A，batch 7 → C |

上表覆盖全部测量请求，不只是挑选的样例。每臂客户端并发都是 8，但实际 prefill 并不总是一个 batch 8：首个请求可能先以 batch 1 进入，其余请求以 batch 7 或 batch 3+4 进入。到首次分歧时，这些请求已经合入 batch 8 的 decode Graph。此前“并发 8”不足以代表相同的计算历史。

首次分歧的直接观测如下（token 位置从 1 开始）：

- **第 26 token，A/C 与 B：** A/C 选择 token 4977，样例中其 logit 为 26.0，token 374 为 25.875；B 的两个候选同为 25.875，argmax 选择较小 ID 374。原生 Custom ①与 LOAD 都记录到 B，且分歧处的候选 logits 和 batch 历史相同。
- **第 48 token，A 与 C：** A 的候选 4185/6770 同为 25.125，选择 4185；C 的 6770 为 25.125、4185 为 25.0，选择 6770。四臂都出现这两种情况。

该负载已复现此前未解释的第 26 token 分歧，并把输出逐 token 对齐到真实采样输入。现有结果支持“不同 prefill 分组伴随数值变化，候选并列/小间隔使贪心结果分叉”，**没有发现 LOAD 独有的新序列或采样错误**。但这是带同步观测的实验，尚未通过固定 prefill 分组的干预来单独证明因果关系，也不能推广为任意模型、输入和调度下严格一致。首轮两臂计数相同不是通用正确性证明；严格逐请求等价门槛仍保留。

本轮不追加相同颜色 prompt 的计数复测。下一步通过受控 prefill 分组与多 prompt 的配对验收检查恢复路径，把数值敏感样例与恢复错误分开；仍记录完整输出，不降低断言去掩盖差异。

## LOAD 前置检查

新增 `validate_rank_archive()`，在 LOAD 的 decode scope 进入后、任何恢复 Graph 的 replay 前，检查当前 rank 的归档 JSON：必须有实际 Graph 和 TP2 one-shot push 节点；已识别的其他 AllReduce kernel 被拒绝；每个 push 节点的 rank、peer slot、epoch 和 stride 必须匹配刚初始化的 workspace。进入 scope 前还要求 graph-input 表为空。

这是固定 SGLang/Foundry JSON 格式和 kernel 命名下的实验性拒绝机制，不是任意 CUDA Graph 的通信依赖分析器，也尚未补齐 SAVE 的所有配置准入条件。当前真实归档的两个 rank 各 32 个 Graph、4,128 个 push 节点通过 CPU 检查。CPU 负例覆盖 stale epoch、pull、错误 TP、空归档和无 push 节点；manifest 不被当作 Graph。

随后在无 logits 诊断补丁的环境中执行一次独立 LOAD 短验收：两个 rank 均在 replay 前通过上述 4,128 节点检查，Foundry active、无回退，完整 16-token 输出与此前原生 Custom 一致。原始记录在 h20 `experiments/runs/tp2-push-guard-smoke-2026-11-29a/`；短时分配 `c_20324613a99f449ba8518a6f39915fbe` 已在作业结束且 GPU 清空后释放。该检查只读取归档与既有地址，没有新建 GPU 张量或修改 Graph 参数。

## 可复核记录

- [四臂运行摘要](../../experiments/results/h20-2026-11-29-sglang-push-output/diagnostic-summary.json)：命令、环境、完成状态及 `timings_valid_for_performance=false`。
- [诊断分析](../../experiments/results/h20-2026-11-29-sglang-push-output/diagnostic-analysis.json)：完整三种 token 序列、计数、实际 batch 分布、分歧处 raw logits 和请求 ID。
- 完整 server/client 日志和逐请求时间序列保留于上述 h20 目录，本地副本位于 `experiments/runs/tp2-push-batch-diagnostic-2026-11-29a/`（忽略目录）。
- CPU 检查还覆盖请求 ID 保存、相同前缀分歧的 tie/shape 保留、重复记录拒绝和 argmax 对齐失败拒绝。
