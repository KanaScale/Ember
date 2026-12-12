# EP4 权重流水与 InitPlan 启动优化（2026-12-11）

借鉴 [vLLM 的 EP 部署](https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/)和 [SGLang 的 EP 层](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/moe/ep_moe/layer.py)对路由、专家计算与合并的分层，Ember 保持自己的路由、worker、通信和图生命周期。本轮先处理启动关键路径：纯 EP4 允许现有双槽 `WeightPipeline` 在模型分配后并行读取分片；为 EP4 添加独立的 `bf16-paged-ep4` InitPlan 合同，使 LOAD 恢复初始化分配和 graph exec 时不执行 decode warmup。权重传输可与图恢复重叠。没有新建每 rank 权重副本。

假设：在 Qwen3-30B-A3B 的纯 TP1×EP4 LOAD 中，CPU 权重读取、资源准备及图恢复可以流水化，缩短 Popen→HTTP Ready。只测试这一模型和配置；基线为上一轮相同服务器工作区中的无 EP InitPlan 实验，新组同时启用 `--overlap-weight-loading`、`EMBER_NONFUSED_INIT_PLAN=1`、`EMBER_WEIGHT_TRANSFER_OVERLAP=1`，因此只归因组合收益。两组其余模型、GPU4–7、BF16、FlashInfer、batch4、context4096、KV1025块、prefill chunk128、权重与 Runtime 保持一致。tokenizer overlap、early CUDA、meta prewarm、worker/weight CPU 线程继续开启，权重打包关闭。

| 指标 | 旧 EP | 新 EP | 变化 |
|---|---:|---:|---:|
| SAVE Popen→Ready | 11.524 s | 9.631 s | −1.893 s |
| LOAD Popen→Ready | 10.519 s | 8.125 s | −2.394 s（−22.8%） |
| LOAD Ready 显存/卡 | 19,759 MiB | 19,857 MiB | +98 MiB |
| LOAD 首次 16 token 请求 | 0.384 s | 0.414 s | +0.030 s |
| LOAD 四并发各 16 token 墙钟 | 1.056 s | 1.061 s | +0.005 s |
| LOAD capture/rank | 0 | 0 | 持平 |

新组 rank0 在 3.36s 建好模型存储、3.99s 开始图物化、5.82s 权重就绪、6.55s worker 图就绪；17.58GB/rank 权重流水耗时2.395s，图恢复窗口约0.081s。新 SAVE 每 rank 捕获3图；LOAD 四 rank 零 capture，五条请求的 token IDs 与旧 EP 全同，实验前后源码身份全同。定向 CPU 测试 30 passed、15 subtests passed。服务器原始记录在 `experiments/runs/ep-initplan-qwen3-30b-a3b-20261211/`，脚本 `experiments/runtime_ep_initplan_acceptance.py`；新归档 `complete.json` SHA256 `83e2e85095a6c7553edd76b5531c619185798039b72abe83d4f1cdab9d6b332a`。源码 HEAD `b95805039828cc7091abbbb8705f81e63eac64b3`，未提交 diff 与 Runtime 哈希在 `identity_before.json` / `identity_after.json`。本人的 GPU4–7 预约 `r_8ea785b9079c43c0af924ccdd35ebd19` 为北京时间12:00–13:00；作业结束进程清空，预约保留。

另试将 EP prefill warmup 录入 InitPlan，复用上述权重流水，新 SAVE/LOAD 各一次：LOAD Ready 7.517s，但首次请求 1.205s，Ready 加首次请求为 8.722s，反而超过保留版本的 8.538s；四并发 1.072s。五条输出与旧 EP 一致、零 capture。准备工作被推迟到请求期，因此已撤回此代码，实验入口与数据保留于 `experiments/runtime_ep_prefill_init_acceptance.py`、`experiments/runs/ep-prefill-init-qwen3-30b-a3b-20261211/`。

后续 EP 计算优化重点是消除现有 mask 后仍为非本地 top-k 路由执行的矩阵乘法。FlashInfer 0.7.4 的 SM90 BF16 MoE 接口支持本地专家、CUDA Graph 与确定性合并，但要求 32 列 up/gate 交错权重；需将布局转换前移至加载/准备阶段，并量化额外启动、显存和数值变化后才能纳入主路径。一次单层算子诊断在首次调用时触发 FlashInfer 远程 JIT 文件拉取，已立即中止并清理 GPU/编译进程，未获得数值或性能数据，未接入生产代码。

适用范围：结果来自一组新 SAVE/LOAD 和一组历史同配置对照；组合内各项收益未单独拆分，不能据此声称单项稳定加速。HF BF16 严格逐 token 等价仍存在旧 EP 的分叉；本次只证明新旧 Ember 输出一致。新方案需要独立 SAVE 归档；未接入 expert-aware arena、operator resources、权重打包或 fused MoE。
