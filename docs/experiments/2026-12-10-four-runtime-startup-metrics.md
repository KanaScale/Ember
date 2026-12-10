# 四组启动与请求指标（2026-12-10）

Qwen3-32B BF16、TP4、GPU 0–3、context 4096、最多 64 并发。四组在 h20 同机顺序运行；Popen→Ready 从启动进程到 `/health` 首次返回 200，首次请求为 32 token 完成时间，四请求吞吐为并发 4×32 token 除以最早发送到最晚完成的墙钟时间。Ready 显存为四卡 `nvidia-smi memory.used` 之和。

| 组别 | Popen→Ready | 首次请求 32 token | 四请求吞吐 | Ready 显存（四卡） |
| --- | ---: | ---: | ---: | ---: |
| Ember LOAD | 14.854 s | 1.746 s | 428.37 token/s | 70,612 MiB |
| SGLang 1.0.0 | 132.855 s | 21.940 s | 208.65 token/s | 126,240 MiB |
| vLLM 0.35.0 | 51.736 s | 0.269 s | 420.90 token/s | 127,604 MiB |
| 上游 SGLang + Foundry 0.1.0 LOAD | 36.199 s | 0.336 s | 207.81 token/s | 134,184 MiB |

四组首次及四请求输出文本一致，所有请求均完成 32 token。Ember 四 rank LOAD 均为零 capture；Foundry 四 rank 各恢复 7 个图。Foundry 用同版本 SGLang 原生服务先预热 JIT，再 SAVE 39.613 s，归档 136,975,113 字节；表中只计 LOAD。

最新版稳定 SGLang 1.0.0 安装包没有 Foundry 接口。Foundry 组使用官方上游源码提交 `3e966530a8fdbe60585f36e6898be27d94546b28`、`foundry-core 0.1.0`、Torch 2.14.1+cu130 和 FlashInfer 0.7.6.post1。官方 2026-12-10 nightly wheel 需要 glibc 2.39，h20 为 2.35，故使用该提交的 Python 源码及独立环境内 SGLang 1.0.0 的预编译原生模块。源码包 SHA256 为 `07e917c6b5d20b349a01de5ffa4be585f152d07457e5bc0b2f9d6341dba317f7`，Foundry adapter 的 Git blob 为 `72f614d4de7d85a432cc5031fa09bf5eb58ac636`。[官方 Foundry 配方](https://github.com/foundry-org/foundry/blob/main/recipe/sglang/README.md)、[SGLang 持久化说明](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/cuda_graph_persistence.mdx)。

同一上游源码和参数的原生诊断组为启动 38.512 s、首次请求 0.329 s、四请求 209.06 token/s、Ready 126,240 MiB。Foundry 最终 LOAD 相差启动 −2.313 s、吞吐 −0.60%、显存 +7,944 MiB；此前另一轮已预热 LOAD 启动 39.506 s，启动差距尚不足以确立稳定收益。首次未充分预热的 LOAD 为 37.000 s、首次请求 5.914 s、四请求 19.45 token/s；同环境预热后复测恢复到 207.15 token/s。SGLang 1.0.0 首轮与复测分别为启动 132.406/132.855 s、首次请求 21.958/21.940 s，结果可复现。

原始数据、命令、逐请求时间、日志、身份哈希及归档清单在 h20 `/home/kanascale/Ember/experiments/runs/runtime-four-metrics-official-20261210/`；汇总见 `comparison.json`，身份见 `preliminary_identity.json` 和 `identity_final.json`。GPU 0–3 进程已清空，既有预约保留。

适用范围：仅此模型、配置与单次正式测量；普通 SGLang 1.0.0 与 Foundry 组使用不同 SGLang 代码，不能把两者差值归给 Foundry。Foundry 组的 Python 源码是实验准备时官方 main 提交，原生扩展仍来自 1.0.0，尚非完整最新版二进制安装；四组内存预算策略也不同，不能据此给出通用性能排名。
