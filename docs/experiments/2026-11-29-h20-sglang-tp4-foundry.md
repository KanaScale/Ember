# h20：TP4 真实 Foundry SAVE/LOAD 对照

## 结论

在[TP4 原生筛选](history.md#2026-11-29-h20-sglang-tp4-native)之后，同版本 Qwen3-32B BF16 完成原生 Custom → 原生 Symm → Foundry SAVE → 独立 LOAD → 原生 Custom 五臂对照。**LOAD 与原生 Symm 的吞吐差异在 0.31% 内；原生 Custom 相对真实 LOAD 的优势仍然存在。**四 rank 独立 trace 确认 LOAD 实际使用 PyTorch multimem AllReduce，而原生 Custom 包含输入指针表 two-shot pull。

这把候选从“原生开关有收益”推进到“真实持久化替代路径存在差额”。尚未恢复 TP4 Custom，不能宣称 Ember 已收回这些收益，也没有通过任意异步调度下严格输出等价。

## 方法

H20 GPU 4/5/6/7，单节点 TP4；SGLang fork `b8eab207d843333be3a5a6739678dd59fe47e89a`，Foundry `0.1.0rc5`。沿用同一模型、BF16、FlashInfer、context 256、max-running 64、完整 batch 1–64 decode Graph、禁用 padding/radix cache/AllReduce fusion、eager prefill。TP2 实验开关在本轮明确关闭，Foundry 保留原始通信 pin。

每臂预热后按并发 1/32/64、每请求 64 token、三轮取中位数；时间来自 h20 回环 SSE 客户端。SAVE 完全退出后启动 LOAD，均检查 Foundry active 且没有 fallback。性能服务没有形状/logits 诊断；另起原生 Custom 和 LOAD 服务，各进行一次并发 64、16-token 的 GPU profiler 采样。

## 同机结果

| 并发 | Custom 起始 tok/s | Symm | SAVE | LOAD | Custom 末尾 | 起始/末尾 Custom 相对 LOAD |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 125.437 | 111.190 | 111.201 | 110.855 | 125.024 | +13.154% / +12.781% |
| 32 | 2585.873 | 2436.754 | 2437.071 | 2437.636 | 2515.284 | +6.081% / +3.185% |
| 64 | 3710.421 | 3487.621 | 3487.934 | 3479.237 | 3741.697 | +6.645% / +7.544% |

LOAD/Symm 差异分别为 −0.301%、+0.036%、−0.240%。末尾 Custom 在并发 32 的波动较大，因此本轮只能报告上述范围，不能沿用原生筛选的单一比例。起始 Custom 与 LOAD 之间隔了两个实验臂，不能把它称为相邻配对；末尾 Custom 紧邻 LOAD。此前原生 Custom/Symm 四臂交替结果提供另一项方向相同的证据，不构成 TP4 恢复实验。

[运行摘要](../../experiments/results/h20-2026-11-29-sglang-tp4-foundry/screen-summary.json)、[吞吐与完整序列分布](../../experiments/results/h20-2026-11-29-sglang-tp4-foundry/screen-analysis.json)以及同目录五个 `arm*-requests.json` 保存参数、命令、原始输入输出和服务端 e2e。

## 四 rank 派发

每个原生 Custom rank 的短 trace 中有 129 个 one-shot push、1,935 个 `LoadStoreImpl<...,4,true>` two-shot pull，以及 258 个 multicast two-shot pull。每个 LOAD rank 只有 2,322 个 `multimem_all_reduce_kernel<BF16,16>` collective 节点。LOAD 的 profiler 服务也确认 Foundry active、无 fallback。

[派发摘要](../../experiments/results/h20-2026-11-29-sglang-tp4-foundry/dispatch-summary.json)和[完整符号、计数、trace SHA256](../../experiments/results/h20-2026-11-29-sglang-tp4-foundry/dispatch-analysis.json)。Profiler 时间不用于上表。

## 输出边界与下一步

全部测量请求完成 64 token。并发 1 的序列一致；并发 32 除末尾 Custom 为 92/4 外，其余四臂都是 93/3 两种序列。并发 64 有 2–4 种序列，各臂计数不同。仅凭这些计数不能归因于持久化，也不能报告严格等价；后续直接使用固定 prefill 的 batch 38/39/64 与 EOS 64→38 验收。

下一项只做隔离 **SAVE 注册观察**：记录原生注册前的 rank-local 输入/尺寸/表行顺序，检查实际归档的 pull 节点。现有 TP2 guard 保持不变，观察副本主动拒绝 LOAD。待 SAVE 和依赖核对通过才实现最小恢复，并优先复用原生 IPC/VMM 注册流程。

原始结果在 h20 `experiments/runs/tp4-foundry-screen-2026-11-29a` 与 `tp4-foundry-dispatch-2026-11-29a`。预约 `r_59ab3bdcce25407f8d21e4c67fcae3ff` 从北京时间 17:00 开始，17:06:41 在四卡进程清空后提前取消。
