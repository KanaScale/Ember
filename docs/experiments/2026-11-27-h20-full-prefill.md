# 整段 prompt prefill 的正确性与初步性能（2026-11-27）

## 实现与验证范围

实验开关 `--full-prefill` 对每个新请求执行一次 causal PyTorch SDPA forward，按分页 KV slot 写入所有 prompt token，并直接采样首个输出 token。之后仍由现有 scheduler 和 FlashInfer decode Graph 处理。不同请求的 prefill 依次执行；此实现尚未分块，也未将多个请求一起做 prefill。`--full-prefill` 与逐 token 的 `--graph-prefill` 互斥，prefill 本身不进入持久化 Graph。

在 h20 上使用 Qwen3-1.7B BF16、FlashInfer 0.6.13、KV block size 16 和 max context 64。[跨页正确性 suite](../../experiments/results/h20-2026-11-27-full-prefill-boundary/summary.json)包含 51-token prompt 的 batch 3、长短混合 batch 2，以及跨 KV page 的写入；eager、原生 CUDA Graph、Foundry SAVE、独立进程 LOAD 的输出 token 全部与 Hugging Face 贪心参考一致，batch 3 使用 bucket 4，结束后 31 个可用 KV blocks 全部释放。四种路径的 `full_prefill_requests` 均为 5，suite 的 `all_passed=true`。

随后使用该 archive 在同型号 H20 的另一张卡上运行独立 LOAD→HTTP 服务。[HTTP 原始结果](../../experiments/results/h20-2026-11-27-full-prefill-boundary/http_batch.json)显示，四路并发请求均得到与 HF 前四个 token 一致的 8-token 序列；服务记录 4 个整段 prefill、7 次 batch 4 step，全部为 bucket 4 Graph replay。`passed=true`，服务停止后 GPU claim 已释放。LOAD 的[服务日志](../../experiments/results/h20-2026-11-27-full-prefill-boundary/http_server.stderr.log)记录了三张 Graph 的恢复及 bucket 4 的按需构建。

## 单次探索性测量

同一 51-token、batch 4、每请求最多 8 个输出 token 的负载，各模式先执行一组 warmup，再测量一组。TTFT 从请求完成 tokenization 并进入队列起算；整组输出速率从 `submit_many()` 调用起算，包含 tokenizer、prefill 和 decode。整段 prefill 的[原始摘要](../../experiments/results/h20-2026-11-27-full-prefill-profile-long/summary.json)与之前的[逐 token Graph prefill 摘要](../../experiments/results/h20-2026-11-27-graph-prefill-profile-long/summary.json)均显示 `all_passed=true`。

| 路径 | 逐 token Graph prefill TTFT | 整段 prefill TTFT | 逐 token Graph prefill TPOT | 整段 prefill TPOT | 整段 prefill 输出速率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| eager | 942.8 ms | 44.4 ms | 18.5 ms | 21.9 ms | 161.2 token/s |
| 原生 Graph | 287.9 ms | 45.8 ms | 5.7 ms | 9.6 ms | 282.1 token/s |
| Foundry SAVE | 288.6 ms | 45.8 ms | 5.7 ms | 9.6 ms | 280.5 token/s |
| Foundry LOAD | 342.7 ms | 45.1 ms | 6.8 ms | 10.7 ms | 265.3 token/s |

整段 prefill 的首 token 在这次负载下更快；后续 token 间隔却比先前的 Graph prefill 测量更长。这些是各配置仅一次进程运行的探索性数据，不能由此判断稳态 TPOT 的原因或 Foundry 冷启动收益。LOAD 的 Engine 构造为 2.84 秒，完整子进程为 8.82 秒；后者还包含 hook、模型加载、archive I/O、warmup 和两组请求。两组实验尚未分离这些成本。

## 下一步

重复相同负载的性能测量并保存每次原始数据；对 TPOT 差异做分阶段定位。已加入可中断的 `--prefill-chunk-size` 实验路径，CPU 小模型对照与调度测试通过，仍需 GPU token、SAVE/LOAD、HTTP 和公平性验收；现有整段路径保留为对照。GPU 实验须先通过 scheduler 领取或预约，结束后释放。
