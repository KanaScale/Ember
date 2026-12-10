# LOAD 权重 H2D 与资源准备流水

Qwen3-32B BF16 TP4/B64/context4096、GPU0–3，复用同一非打包归档；decode＋prefill InitPlan、tokenizer/worker 重叠及 `EMBER_WORKER_CPU_THREADS=4` 均开启。假设原双槽权重生产者在主线程准备 KV、通信和图资源时阻塞；候选用单独 CUDA stream 的传输线程及原两槽队列，从模型存储稳定后开始 H2D，图恢复完成后等待传输事件才发布 Ready。仅切换 `EMBER_WEIGHT_TRANSFER_OVERLAP=1`，两组使用完全相同的最终生产源码、dirty diff、Runtime 与归档，各一次 LOAD。h20 同机子进程从 Popen 到直接引擎 Ready 计时，原始配置、身份、逐 rank 计时和输出在 `experiments/runs/runtime-weight-transfer-20261210/{final-baseline,final-overlap}/`。

| LOAD 指标 | 原交接 | 早期 H2D |
| --- | ---: | ---: |
| Popen→Ready | 11.608 s | **10.961 s** |
| rank0 权重就绪，自 worker 起 | 10.169 s | **9.560 s** |
| rank0 producer→consumer 启动间隔 | 1.939 s | **0.001 s** |
| rank0 producer 等空槽累计 | 2.054 s | **0.269 s** |
| rank0 图恢复 submit→handover | 0.181 s | 0.329 s |
| 首次单请求 32 token | 0.636 s | 0.637 s |
| 四请求 32 token 吞吐 | 314.99 | 314.15 token/s |
| Ready / 请求后显存 | 17,653 / 17,813 MiB/卡 | 相同 |

启动减少 **0.647 s（5.6%）**。四 rank 各七图、LOAD 零 capture，首次与四请求 token ID 全同；最终源码相关 35 项 CPU `unittest` 通过。生产者只填 pinned host 双槽；单传输线程在独立 stream 上提交 H2D，slot 由对应 CUDA event 归还。图构造只绑定存储地址、不读权重值；handover 后 `finish_transfer()` join，全部 H2D 完成后才允许 prefill warmup 和全组 Ready。异常关闭会取消生产者、等待传输线程并清空双槽。没有新 SAVE、权重副本或持久化 schema。

重叠增加了 Driver 争用：rank0 图恢复窗口 0.181→0.329 s，host 拷贝及提交也变慢，但消除了约 1.94 s 的消费空窗，净启动仍下降。延迟到 `collective.prepare()` 后再开始 H2D 的同源码阶段对照为 10.998→11.145 s，无收益；阶段开关已撤回，最终生产源码 SHA 与上表验收完全一致。较早的同源码诊断对照 11.916→10.982 s，也呈同向收益。

适用范围：单模型、单配置、每组一次；Popen→Ready 是直接引擎边界，尚未复测 HTTP `/health`。独立 CUDA 提交线程只在显式开关、LOAD InitPlan 且已有权重流水时使用，其他模式保持原交接；不同 GPU/TP 配置和长时稳态尚未验证。GPU0–3 进程已清空，原预约保留。
