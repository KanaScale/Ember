# P38–P40 混合文本、向量与重排

2026-12-17。**三个真实模型已通过新进程 LOAD，均零捕获、零预热前向。** 向量和重排只保留一张预填充图，省去生成 KV 和解码图。普通 Qwen3-32B TP4 回归的 133 条输出逐条一致。[服务命令与接口](../team/interfaces.md#混合文本生成向量与重排) · [建设计划](../strategy/2026-12-17-architecture-gaps.md)

## 单卡结果

h20 GPU 4，CPU 123–130，Foundry v4，BF16，TP1，并发上限 4，上下文 128。服务端从创建进程前计时，Ready 计到 Worker 可以接单，首条计到首个请求返回。每个任务先 SAVE，再由新进程 LOAD 并核对结果，以下均为 LOAD。

| 任务 | Ready | 首条返回 | 请求峰值 MiB | 吞吐 | P99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| P38 Qwen3.5-0.8B 文本 | 2.681 s | 2.971 s | 2284.8 | 211.9 输出 token/s | 605.7 ms |
| P39 Qwen3-Embedding-0.6B | 2.702 s | 2.723 s | 1796.8 | 434.4 输入/秒，3366 输入 token/s | 10.0 ms |
| P40 Qwen3-Reranker-0.6B | 2.733 s | 2.755 s | 1796.8 | 428.4 对/秒，36199 输入 token/s | 9.3 ms |

首条依次为 1 个输出 token、5 条输入、5 个文本对。正确性检查后预热 1 批，固定每批提交 4 条，各批全部完成后提交下一批。P38 计 4 批 × 4 请求 × 32 输出 token，P39、P40 各计 32 批 × 4 请求，P99 为提交至完成的 API 请求延迟。有效并发分别为 4.00、3.96、3.93，零抢占。LOAD 共重放 626、35、35 次。NVML 按 10 ms 采样，单卡表扣除实测空卡固定占用 514.8 MiB。

## 正确性

- P38 复用 P37 的前缀和状态恢复。24 层中 18 层保留递归矩阵和卷积历史，6 层用分页 KV。CPU FP32 与 Transformers 从头重算对照 5711360 个 logits，最大绝对误差 1.91e-5。两个分支从第 5 个 token 后恢复，撤掉快照后从 0 重算，贪心一致。GPU 在分块预填充之后复用一张动态槽位解码图，三条验证序列与 CPU 一致。
- P39 使用最后有效 token 的 1024 维归一化向量，P40 保留模板尾部并计算 yes、no 两行的相对概率。CPU FP32 右填充与 Transformers 左填充对照，向量、分数最大绝对误差分别为 2.68e-7、5.91e-8，排序一致。GPU 上两项 LOAD 的完整响应摘要均与各自 SAVE 相同。
- 回归发现取消项挤占合批名额、重复文档因不同批次的浮点误差改变次序。已跳过取消项，按相同 token 行复用首个分数，并补全旧预填充测试中的缓存类型。121 项 CPU 测试和 4 个子测试通过，缺 Node.js 的一项在 Windows 补验。

用 CLI 分别 LOAD 三个归档并在 h20 回环端口发起 HTTP 请求。`/v1/completions` 返回 Paris，`/v1/embeddings` 返回两个 1024 维单位向量，`/v1/rerank` 在伦敦和巴黎中选择原索引 1 的巴黎。各服务均验证过重放后退出。

## 关闭任务的主线对照

复用 [TP4 原归档](2026-12-17-portable-startup.md) `archive-p17a` 和完整累计配置，h20 GPU 4–7，CPU 90–179，Qwen3-32B BF16，预算 32008 MiB/卡。新进程 LOAD、热页缓存、1+4 条预热、C64、128 条 2048 → 1024，取中间 65536 输出 token。核对配置、提示、token、文本及源码身份。

| 历史同归档 → 本轮 | Ready | 首条 32 token 完成 | 稳态 token/s | 请求峰值 MiB/卡 |
| --- | ---: | ---: | ---: | ---: |
| P34 后保留版 → P40 | 4.819 → 4.899 s | 5.157 → 5.226 s | 1893.3 → 1899.3 | 32563.7 → 32563.7 |

两组有效并发均为 64，抢占为 0。保持原 TP4 的 NVML 口径。h20 的 `experiments/runs/service-20261217/native-p19afinalpd-bench` 与 `native-p19atasks-bench` 保存原始记录。

## 证据

基于 `7d4aca8` 加工作区。两端 `experiments/results/text-tasks-20261217` 保留结果、权重与归档摘要、运行环境及分配信息。h20 的 `experiments/runs/text-tasks-20261217` 保留 CPU 记录、v2 初验、修复后 v3 归档和启动日志。入口为[混合对照](../../experiments/hybrid_checkpoint.py)、[池化对照](../../experiments/pool_reference.py)、[分配与计时](../../experiments/text_allocation.py)、[服务验证](../../experiments/text_checkpoint.py)。

适用范围：P38–P40 为 TP1 单任务首版，共享 GraphManager、资源 Schema、初始化恢复和模型层。混合预填充仍用 eager，解码逐行重放。TP4 的分片权重镜像、通信和 FlashInfer 专用优化不适用于这些单卡图。固定短窗口用于功能与初始性能记录，P99 不外推线上负载。SAVE 有 Foundry 内核属性 11 查询告警，未影响本组恢复与输出。TP4 对照为历史同配置单次记录，约 80 ms 启动差异未归因，不据此断言无回退。P34 继续暂停。
