# TP1 接入现代 worker Runtime 与 LOAD 启动（2026-12-10）

Qwen3-32B BF16、H20 GPU0、TP1、max_batch4、context4096、1025 KV blocks、FlashInfer。将 `TensorParallelEngine` 的 worker/SAVE/LOAD 路径扩至一个 rank：`TPCollective` 在单 rank 使用本地稳定 buffer，行输出不做跨卡归约、候选不做跨卡 gather；保持原图、调度、权重与请求路径。TP1 默认 CLI 改走新路径，旧 `Engine` 可用 `--legacy-single-engine` 明确选择。新归档启用非融合 InitPlan、tokenizer/worker 重叠、提前 CUDA、meta 预热、权重加载与 H2D 重叠、加载期8/服务期4线程，并对本机Qwen3-32B/H20选择精确 CuTe norm v2。

| Ember 单卡路径 | Popen→HTTP Ready | Ready 显存 | 16-token 首请求 | LOAD capture |
|---|---:|---:|---|---:|
| 原 `Engine` + Foundry LOAD | 22.175 s | 67,815 MiB | 与四组基线相同 | 图恢复 |
| 新 `TensorParallelEngine` + Foundry LOAD | **9.429 s** | 67,787 MiB | 与原路径逐字相同 | **0** |

新路径比原单卡 LOAD 少12.746秒（57.5%），Ready 显存少28MiB。新 SAVE 至 Ready 为12.943秒，原单卡 SAVE 为23.066秒；SAVE不混入LOAD比较。先前同机四组对照的 SGLang 1.0.0、vLLM 0.35.0、SGLang+Foundry 0.1.0 分别为72.302、71.709、38.408秒，详见[单卡四组记录](2026-12-10-single-gpu-startup-four-way.md)。本轮只重测改动后的 Ember，外部三组沿用该同机记录。

新 LOAD `rank_0` 的 `capture_calls` 与 `cuda_capture_calls` 均为0；归档中 `restore_protocol=backend-init-plan-v3-batch-prefill`，`norm_dispatch` v2 为 `direct-installed-cute-functions-v1`。LOAD 阶段有 `model_meta_prewarm`、`early_cuda_init`、权重流水与 H2D 记录。另一次正确性 LOAD 同时提交4条32-token请求，四条文本与原 TP4 Qwen3-32B 参考逐字相同，实际调度命中 batch2和batch4图，仍为零 capture。39项相关 CPU 测试通过。实验脚本、命令、逐组日志、profile、输出、`modern_identity.json`及归档在 h20 `experiments/runs/runtime-single-gpu-startup-20261210/`，入口为 [`runtime_single_gpu_startup.py`](../../experiments/runtime_single_gpu_startup.py) 和 [`runtime_tp1_verify.py`](../../experiments/runtime_tp1_verify.py)；新归档 `ember_modern_archive/complete.json` SHA256 `7453004d3859bd27ad86d4ed649642fd41b2dc9a609848e6ccb5edbdd2486821`。实验源自 commit `b95805039828cc7091abbbb8705f81e63eac64b3` 上的未提交增量，生产文件哈希及最终 diff 身份见该身份记录。服务进程已清空，原有GPU0–3预约保留。

适用范围：这是单模型/单配置、每组一次的启动对照；新路径仍使用 Foundry 作为图持久化后端，不能称为完全自主 Runtime。TP1 已使用共同 worker 与主要启动流水，但TP4专用的对称通信、prefill/decode 并发、整段 prefill 图及其初始化前移没有直接搬到单卡；这些能力需另行适配和验收。旧单卡归档须显式 `--legacy-single-engine`，新路径需重新 SAVE。单轮差值不能证明跨配置稳定性，也不能把12.746秒归因于某一单项优化。
