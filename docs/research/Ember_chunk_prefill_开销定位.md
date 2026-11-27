# Ember chunk prefill 的开销假设与下一轮验证

> 2026-11-27。依据 `codex/chunk-prefill` 的 `273767c`、[h20 chunk 实验](../experiments/2026-11-27-h20-chunk-prefill.md)与[成熟框架复用计划](../strategy/framework-reuse-plan.md)。以下把代码事实、实测结果与待验证解释分开。

## 已观察到什么

在一个 51-token 长请求和一个短请求同时到达、每路生成 8 token 的负载下，8/16-token chunk 都让 prefill 与 decode 在同一 worker 轮次交错执行。三组交替顺序的配对测量中，16-token chunk 的短请求完成时间比整段 prefill 增加 66–103 ms，8-token chunk 增加 116–124 ms；短请求 TTFT 最多只改善约 1.6 ms。长请求 TTFT 分别增加 118–146 ms 和约 230 ms。这说明当前实现的执行交错尚未转化成该负载的延迟收益，不能据此否定其他请求到达时序或更高效的 chunk 算子。

## 代码中的成本位置

| 位置 | 当前行为 | 需要测量的问题 |
| --- | --- | --- |
| `Engine._work()` | 每轮只选一个请求、创建 token/slot/past-slot 三个 GPU 张量，执行一次 `model.prefill_chunk()`；如果存在 decode 请求，再单独执行一次 `graphs.execute()`。 | Python 调度、张量构建、一次 chunk forward 与随后 decode 各占多少时间？两个独立 forward 的启动与同步成本有多大？ |
| `Attention.prefill_chunk()` | 每层对历史 KV 做 `index_select`，与当前 K/V 拼接，构造 causal mask，再调用 PyTorch SDPA。 | 历史 KV gather、mask 与 SDPA 各自是否随 chunk 数和已处理长度增长？能否用已有的 paged prefill 算子减少中间张量？ |
| `Scheduler._admit()` | 请求入场时按完整 prompt 和最大生成长度预留 KV blocks，chunk 只改变执行次序。 | 在真实资源压力下，完整预留与 FIFO 等待是否抵消 chunk 的准入收益？ |

以上是**代码路径所提示的候选成本**，现有 profile 尚未逐项计时，不能将实测差值全部归因于某一项。8-token 比 16-token 更慢与 forward 次数增加相符，但仍需分段证据。

## 与成熟框架的下一步对照

[vLLM V1 Scheduler](https://github.com/vllm-project/vllm/blob/3fadb96f1caefc14a05b87bd33ace4084fd5e1e1/vllm/v1/core/sched/scheduler.py)用每步 token budget 表达部分 prefill；[SGLang 的混合 batch 路径](https://github.com/sgl-project/sglang/blob/c269302082327f0899ac3c470bf713fe1446a8fa/python/sglang/srt/managers/schedule_batch.py)可将运行中的 decode 并入 prefill。Ember 下一轮应先把上述成本分段，再验证复用成熟 paged prefill 算子或混合 forward 是否值得。若优化需要新增持久化资源，必须同时验证原生 Graph、Foundry SAVE 与新进程 LOAD 的地址、metadata 和输出。

已在实验脚本中增加 `--stagger-ms`，可让短请求在长请求提交后若干毫秒到达；默认 0 保持原负载。下一轮先用 10 ms 错峰、16-token chunk 与整段 prefill 做交替配对，保存实际提交间隔、每路 TTFT/完成时间及 chunk/decode 是否真正交错，再决定是否扩展到更多间隔。错峰运行即使没有交错也保留正确性和延迟数据，分析时必须单独标明这一点。该实验尚未在 GPU 运行。
