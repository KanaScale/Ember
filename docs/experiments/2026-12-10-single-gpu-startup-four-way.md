# 单 GPU 四组启动对照（2026-12-10）

Qwen3-32B BF16、H20 GPU0、TP=1、context 4096、最多4并发。四组在 h20 顺序启动，服务器脚本用 `perf_counter_ns` 记录进程 Popen 到 `/health` 首次 200；每组一次。Ember 与 SGLang+Foundry 均先 SAVE、退出进程后独立 LOAD；SAVE 时间不计入表中。Ready 后各做同一提示词 16-token 请求，四组文本一致。

| 组别 | Popen→Ready | Ready 显存 | 启动方式 |
|---|---:|---:|---|
| Ember 单 GPU | **22.175 s** | 67,815 MiB | Foundry 归档 LOAD，3 个 decode 图 |
| SGLang 1.0.0 | 72.302 s | 67,980 MiB | 原生启动，decode 图 capture |
| vLLM 0.35.0 | 71.709 s | 81,609 MiB | 原生启动，默认编译及图准备 |
| SGLang + Foundry 0.1.0 | 38.408 s | 67,986 MiB | 归档 LOAD，确认恢复 3 个图 |

本配置下，Ember 比 SGLang、vLLM 和 SGLang+Foundry 分别少 50.126、49.534 和 16.233 秒（69.3%、69.1%、42.3%）。单卡 Ember SAVE 至 Ready 23.066 秒；Foundry 组 SAVE 49.734 秒，均单独记录。各组启动命令、环境、日志、显存和请求结果在服务器 `experiments/runs/runtime-single-gpu-startup-20261210/`；复现入口为 [`experiments/runtime_single_gpu_startup.py`](../../experiments/runtime_single_gpu_startup.py)，原四组测量时脚本 SHA256 为 `dc9d9da5a75dbeaa4f8091642c954962c2f5231727ca30d486c3e324659859c1`，Ember commit `b95805039828cc7091abbbb8705f81e63eac64b3`。脚本随后加入现代 TP1 组，旧 `ember` 组现显式使用 `--legacy-single-engine`。实验期间源码未编辑，全部服务进程已退出，GPU0 进程清空；原有 14:00–17:00 预约保留，额外创建但未使用的 17:00–19:00 GPU0 预约已取消。

独立环境：SGLang 为[稳定版 1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0)，vLLM 为[稳定版 0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)；Foundry 组沿用官方 SGLang 源码 `3e966530a8fdbe60585f36e6898be27d94546b28` 的 Foundry adapter、`foundry-core 0.1.0` 和 SGLang 1.0.0 原生扩展。SGLang 两组参数相同、均指定 `--skip-server-warmup`、FlashInfer、decode FULL 图及 batch 1/2/4；vLLM 使用默认编译，三个外部组显存比例均为0.85。Ember 单卡使用 `ember.cli` 早期 `Engine` 路径、FlashInfer、batch1/2/4 图、1025 KV blocks 和 Foundry Runtime。

适用范围：这是单模型、单卡、每组一次的 LOAD 对原生启动比较；不同框架的图准备和预热策略并不相同。Ember 单 GPU 仍是早期 `Engine`/Foundry 路径，没有走当前 TP4 的原生 TP Runtime、meta 预热及精确 CuTe 默认优化；故该结果验证了单卡入口的实际启动优势，不能证明当前 TP4 优化在 TP1 也生效，也不能将差值全归因于 Framework + Runtime co-design。SGLang+Foundry 使用的 Python 源码与稳定版 SGLang 1.0.0 不完全相同，且不是完整最新版二进制安装。单轮数据不能确立跨负载、跨硬件或统计稳定的排名。
