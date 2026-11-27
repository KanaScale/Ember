# Foundry-vLLM fork 的同模型可行性检查（2026-11-27）

本次使用 h20 上现有、可编辑安装的 Foundry-vLLM fork，而非干净的 vLLM 上游版本。checkout 为 `eed7819a258033030a03e0f56d8fc7543434e1dc`，`vllm/compilation/decorators.py` 有 3 行未提交修改：仅在 `FOUNDRY_LOAD_ALLOW_COMPILE=1` 时允许 LOAD 阶段编译；本实验未启用 LOAD。环境中的 vLLM 版本标识为 `0.1.dev18535+geed7819a2.precompiled`，PyTorch 为 2.11.0+cu130，FlashInfer 为 0.6.13。此环境用于确认匹配负载可运行，不作为最终上游性能基线。

两次实验都使用 GPU 6、Qwen3-1.7B BF16、一个 51-token 长 prompt 和一个短 prompt、贪心生成 8 token、`max_model_len=64`、`max_num_seqs=4`、`max_num_batched_tokens=64`、`enforce_eager=True`，关闭 prefix cache。每次先运行同样一组请求作为预热，再测一组。两份[离线输出摘要](../../experiments/results/h20-2026-11-27-vllm-fork-eager-smoke/summary.json)和[流式输出摘要](../../experiments/results/h20-2026-11-27-vllm-fork-stream-smoke/summary.json)均为 `passed=true`；长短请求的前四个 token 分别与 Hugging Face 参考 `[3555, 374, 279, 1790]` 和 `[12095, 13, 576, 6722]` 一致。

| 接口 | 预热后整组耗时 | 长请求 TTFT | 短请求 TTFT | 长请求完成 | 短请求完成 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 离线 `LLM.generate()` | 102.8 ms | 未提供 | 未提供 | 未提供 | 未提供 |
| 流式 `AsyncLLM.generate()` | 103.4 ms | 24.5 ms | 35.1 ms | 103.4 ms | 102.7 ms |

离线构造到 ready 为 81.4 s，流式构造为 8.6 s。这两个数字属于不同进程且首次 JIT/缓存状态不同，不应解释为两种 API 的启动性能差异。流式时间由客户端接收每次 token 更新时记录，包含该进程中的调度与 Python 事件循环开销；Ember 现有 profile 从请求进入内部队列开始计时。两者测量边界不同，不能据此宣称吞吐或 TTFT 优劣。正式比较还需固定干净 checkout、统一计时边界、交替重复运行，记录实际 attention backend 与 GPU 显存。

实验脚本为 [`vllm_baseline_smoke.py`](../../experiments/vllm_baseline_smoke.py) 与 [`vllm_stream_profile.py`](../../experiments/vllm_stream_profile.py)。GPU claims `c_ae38d8f806354fe4a71cc225667fc796`（北京时间 20:37–20:39）和 `c_b54e6a8b6a924ed99555769542adbb51`（20:44–20:45）均已释放，完整日志与摘要保存在对应[离线](../../experiments/results/h20-2026-11-27-vllm-fork-eager-smoke/)和[流式](../../experiments/results/h20-2026-11-27-vllm-fork-stream-smoke/)结果目录。
