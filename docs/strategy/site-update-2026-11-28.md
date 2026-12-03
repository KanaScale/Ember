# Ember Research Lab 内容快照（2026-11-28）

原站点公开页标注“更新于 2026 年 11 月 27 日”，实验记录为 4 条。以下文字以仓库已保存的记录为准，已用于项目自建站点 [`site/ember-lab`](../../site/ember-lab/README.md)。原站点不由当前项目账号维护；本文件不表示原站点已更新。

## 总览

- 更新日期：2026 年 11 月 28 日。
- 下一步验证：先建立同模型、同负载、统一计时边界的 vLLM / SGLang 原生基线；同卡交替比较 PyTorch 与 FlashInfer chunk backend，并验收分页路径的 LOAD→HTTP。
- 当前证据：chunk 与 decode 已能交错执行，但三组错峰配对未显示稳定的短请求 TTFT 收益；多次整模型 forward 增加了完整响应成本。FlashInfer 分页 prefill 通过功能验收，单组性能结果尚不足以支持默认启用。
- 来源：[执行计划](ember-prototype-execution-plan.md)、[框架复用计划](framework-reuse-plan.md)。

## 新增实验记录

| 标题 | 状态 | 站点摘要 | 来源 |
| --- | --- | --- | --- |
| 10 ms 错峰混合请求配对 | 已记录 | H20 上三组 full 与 16-token chunk 配对均通过正确性检查。长请求 TTFT 中位数约 17.8 → 135.3 ms，短请求完成时间约 150.8 → 217.3 ms；短请求 TTFT 约 24.9 → 25.2 ms。交错执行成立，尚无稳定延迟收益。 | [错峰实验](../experiments/history.md#2026-11-28-h20-mixed-prefill-stagger) |
| Prefill / decode 分段开销 | 已记录 | 同步计时诊断中，full 的 2 次 prefill forward 合计约 42 ms，chunk 的 5 次合计约 96.4 ms；同步会影响时序，数据只用于定位成本，不能作为服务延迟结论。 | [分段计时](../experiments/history.md#2026-11-28-h20-prefill-stage-cost) |
| FlashInfer 分页 chunk prefill | 进行中 | 跨页、batch、eager、原生 Graph、Foundry SAVE/LOAD 的输出检查通过；一组 10 ms 错峰配对中，chunk 的长请求 TTFT 与短请求完成时间仍高于 full。LOAD→HTTP 和同卡多组 PyTorch/FlashInfer 配对待验证。 | [分页实验](../experiments/2026-11-28-h20-paged-prefill.md) |
| Foundry-vLLM 隔离基线准备 | 进行中 | 已建立干净的 Foundry fork worktree，流式脚本支持 10 ms 错峰并记录实际导入路径；尚未在该 worktree 运行 GPU 配对。该 fork 不代表上游 vLLM，跨框架 TTFT 计时边界仍需统一。 | [基线准备](../experiments/history.md#2026-11-28-h20-vllm-clean-prep) |

## 研究问题更新

“Chunked prefill 的额外开销来自哪里？”仍为进行中。同步分段计时支持“多次独立整模型 forward 是直接成本”的判断；尚需同卡比较两种 chunk backend 的页表、张量构造与 `plan()` 耗时，再决定优化 metadata/plan、合并 forward，或复用成熟框架路径。[来源](../experiments/history.md#2026-11-28-h20-prefill-stage-cost)
