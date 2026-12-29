# 三框架启动复测

**Ember 在 4.814 秒就绪，4.879 秒返回首个 token。** 同卡组下，SGLang 和 vLLM 的就绪用时分别是 Ember 的 9.18 倍和 9.50 倍。

[同轴对比图](../../figures/timeline/comparison-en.png) · [矢量图](../../figures/timeline/comparison-en.svg) · [各阶段起止时间与计时来源](../../figures/timeline/stages.csv) · [原版中文图](https://github.com/KanaScale/Ember/tree/d4afea9a107270cec8d0a2c66f199bddc8cfd7bf/figures/timeline) · [12 月 18 日历史对照](2026-12-18-cross-engine.md)

| 引擎与详细时间线 | 本次 Ready | 历史 Ready | 变化 | 首 token | 32 token 完成 | 请求 TTFT |
|---|---:|---:|---:|---:|---:|---:|
| [Ember LOAD](../../figures/timeline/ember-startup-en.png) | 4.814 s | 4.861 s | −1.0% | 4.879 s | 5.130 s | 64.1 ms |
| [SGLang 1.0.1](../../figures/timeline/sglang-startup-en.png) | 44.183 s | 48.213 s | −8.4% | 44.271 s | 44.498 s | 86.8 ms |
| [vLLM 0.35.0](../../figures/timeline/vllm-startup-en.png) | 45.741 s | 48.351 s | −5.4% | 45.769 s | 46.017 s | 26.2 ms |

## 启动时间花在哪里

- **Ember** 的 CUDA 初始化与分词器、Worker 导入并行。权重读取与传输在 3.172–4.392 秒进行，覆盖模型绑定、通信与 Prefill 资源准备。图恢复于 4.552 秒提交，约 200 ms 的恢复与交接覆盖了 145 ms 图外算子准备。
- **SGLang** 的主进程导入和调度进程启动分别用时 9.706、10.378 秒。[上次反序样本](https://github.com/KanaScale/Ember/blob/65a2a83bfe0f69c7f2dc49b7490adc067dab0729/figures/timeline/sglang-startup.png)对应为 24.484、24.285 秒。两段合计缩短约 28.7 秒，约占 Ready 从 76.120 降至 44.183 秒的 90%。本次正式组在这些进程的采样区间内未观察到 Python 源码编译。
- **vLLM** 主进程导入用时 6.517 秒，配置与派发准备 4.850 秒，EngineCore 和 Worker 启动窗口分别为 6.524 和 7.122 秒。四卡均从缓存加载 AOT 编译产物，在线捕获 CUDA Graph 用时 4.223 秒。

## 如何复测

按[复现清单](startup-checklist.md)在 h20 GPU 4–7、CPU 90–179 上依次测 SGLang、vLLM、Ember。Qwen3-32B BF16，TP4，上下文 4096，最大并发 64。各框架用独立的 Python 字节码目录，先完整启动并跑 5 条短请求，退出并释放 GPU 后确认 17 个分片全部驻留，再用同一缓存启动新进程。三次预热进程的 Ready 分别为 64.086、61.552、10.593 秒，单独记录。

| 框架 | Torch / Transformers | 启动路径 |
|---|---|---|
| Ember `0d2268b` | 2.14.1+cu130 / 5.19.0 | Foundry v4、FlashInfer、`archive-p17a`、完整执行镜像、InitPlan，每卡 515 个权重视图、245 次传输、22 个 Prefill 图计划，在线预热前向和捕获均为 0 |
| [SGLang 1.0.1](https://github.com/sgl-project/sglang/releases/tag/v1.0.1) | 2.15.0 / 5.19.0 | FlashInfer，复用 JIT 缓存目录，在线捕获 Prefill 和 Decode 图 |
| [vLLM 0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) | 2.14.0 / 5.22.2 | FlashAttention，spawn 启动，复用 AOT 产物，在线捕获图 |

三组各 5 条短请求和 128 条长请求的 token ID 与文本逐条一致。C64 中段 65,536 个输出 token 的稳态吞吐分别为 Ember 1,897.4、SGLang 1,825.3、vLLM 1,779.0 token/s。

本次测量同机热缓存新进程，每组一次。使用服务器单调时钟和进程内探针，Ready、首 token、首条完成均从创建进程前起计，TTFT 从发出请求起计。未计入离线 SAVE 或预热，未测 HTTP 就绪。跨卡同一事件取最晚时刻，派发窗口从首个进程开始，嵌套与并行时段不可相加。12 月 18 日使用 SGLang 1.0.0，缓存准备和探针也有差异，历史偏差不能单独归因于版本或字节码。
