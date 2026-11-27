# FlashInfer Graph prefill 初步测量（2026-11-27）

## 方法

在 h20 物理 GPU 4 上，用 Qwen3-1.7B BF16、FlashInfer 0.6.13、batch 4、KV block size 16、max context 64 比较 eager、原生 CUDA Graph、Foundry SAVE 和独立进程 LOAD。每个进程先完成一组 warmup，再测量相同的一组四请求。短 prompt 为 `The capital of France is`，生成上限 16 token；长 prompt 为 51 token，生成上限 8 token。四种路径的完整输出 token 均一致。

TTFT 从请求完成 tokenization 并进入 Engine 队列起算；TPOT 是相邻输出 token 的平均间隔。整组输出速率从 `submit_many()` 调用起算，包含 tokenizer、prefill 和 decode。所有数字均来自每个配置一次运行，是定位瓶颈的探索性数据，没有置信区间，也不能代表稳态服务 SLO。

原始结果：[短 prompt 基线](../../experiments/results/h20-2026-11-27-flashinfer-profile/summary.json)、[长 prompt 基线](../../experiments/results/h20-2026-11-27-flashinfer-profile-long/summary.json)、[Graph prefill 跨页正确性](../../experiments/results/h20-2026-11-27-graph-prefill-boundary/summary.json)、[Graph prefill 长 prompt](../../experiments/results/h20-2026-11-27-graph-prefill-profile-long/summary.json)。各目录保存四个子进程的 stdout/stderr；大型 Foundry archive 留在服务器，不入 Git。

## 观测

`--graph-prefill` 让 prefill token 和混合阶段也使用已捕获的 FlashInfer 单 token Graph；关闭时只有全 decode batch replay Graph。这仍是逐 token prefill，并非多 token/chunk prefill。

| 长 prompt 路径 | Graph prefill | 平均 TTFT | 平均 TPOT | 整组输出速率 |
| --- | --- | ---: | ---: | ---: |
| eager | 关 | 1.211 s | 19.0 ms | 23.8 token/s |
| eager | 开 | 0.943 s | 18.5 ms | 29.8 token/s |
| 原生 Graph | 关 | 1.180 s | 5.8 ms | 26.2 token/s |
| 原生 Graph | 开 | 0.288 s | 5.7 ms | 97.4 token/s |
| Foundry SAVE | 关 | 1.315 s | 5.8 ms | 23.6 token/s |
| Foundry SAVE | 开 | 0.289 s | 5.7 ms | 97.1 token/s |
| Foundry LOAD | 关 | 1.250 s | 6.9 ms | 24.6 token/s |
| Foundry LOAD | 开 | 0.343 s | 6.8 ms | 81.9 token/s |

短 prompt 基线的 TTFT 约 0.114–0.116 秒；长 prompt 升至约 1.18–1.32 秒。短 prompt 的 Graph TPOT 约 5.6–6.7 毫秒，eager 为 18.2 毫秒。长 prompt 的两组请求共调用 FlashInfer `plan()` 14 次，累计约 2.1–2.3 毫秒；短 prompt 共 30 次，累计约 3.4–4.4 毫秒。由此推断，当前长 prompt 的首 token 成本主要来自逐 token 模型执行与 kernel launch，而非 FlashInfer plan 的 CPU 部分。Graph prefill 后，长 prompt 的原生 Graph 与 LOAD replay 计数都从 14 增至 116；跨页 suite 的 eager/native/SAVE/LOAD 全部与 Hugging Face token 对齐。

单次冷启动也不能直接解读为 Foundry 收益。短 prompt 下，原生 Graph 的 Engine 构造约 2.94 秒，LOAD 约 2.81 秒，SAVE 约 11.30 秒。长 prompt 的 Graph prefill 运行中，原生 Graph 进程总耗时约 7.99 秒，LOAD 约 9.23 秒，SAVE 约 18.15 秒。这些数值包含环境 hook、模型加载、archive I/O 和请求执行。三种 Graph 模式的最大 PyTorch allocated 显存约 3.8 GiB，尚未统计驱动层或其他非 PyTorch 分配。

下一步实现真正的多 token/chunk prefill，再与同一 Graph prefill 负载对比 TTFT、显存和调度公平性；重复测量冷启动、TPOT 与 archive I/O，并区分进程加载、模型权重加载、Graph 构建和服务就绪时间。
