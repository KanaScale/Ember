# 上游 vLLM 0.33.0 流式基线（2026-11-28）

在 h20 GPU 6 上建立独立 Python 3.12 环境 `/home/kanascale/ember-baselines/envs/vllm-upstream-0.33.0`，安装官方发布的 vLLM 0.33.0、PyTorch 2.14.0+cu130。版本选择和 CUDA 安装方式参照 [vLLM 官方 GPU 安装文档](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/)。安装从 PyPI 镜像取得 PyPI wheel，PyTorch CUDA 包来自 `--torch-backend=cu130` 对应索引；未修改现有 Foundry-vLLM 环境。`vllm.__file__` 在该独立环境的 `site-packages` 内；它是上游发布包，并非 Foundry fork。

使用与 [Foundry fork 基线](2026-11-28-h20-vllm-clean-baseline.md)相同的 Qwen3-1.7B BF16 模型快照 `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`、51-token 长请求、短请求、目标 10 ms 错峰、每请求 8-token 贪心输出。两者均设置 `max_model_len=64`、`max_num_seqs=4`、`max_num_batched_tokens=64`、`gpu_memory_utilization=0.15`、`enforce_eager=True`、禁用 prefix cache。独立进程运行三轮，每轮先热身一次，再测量一次。[原始摘要与逐轮日志](../../experiments/results/h20-2026-11-28-vllm-upstream033-stagger10-3runs/summary.json)已归档。

| 指标 | 三轮中位数 |
| --- | ---: |
| 实际错峰 | 11.18 ms |
| 初始化至 ready | 11.70 s |
| 长请求客户端 TTFT | 27.59 ms |
| 短请求客户端 TTFT | 28.71 ms |
| 长请求完成时间 | 114.59 ms |
| 短请求完成时间 | 103.63 ms |

三轮都通过前 4 token 与既有参考的检查。长、短请求的完整 8-token 序列在三轮内一致，也分别与 Foundry fork 的三轮序列一致。首轮初始化至 ready 为 95.39 s，后两轮为 11.70、11.32 s；首轮日志提示 FlashInfer 预编译 kernel 缺失，启动时下载或编译并运行 autotune，因此中位数表示缓存可用后的近似热启动，不应把 95.39 s 当成常态，也不能从本次结果推断一般冷启动。

这两套 vLLM 测量使用相同客户端计时入口，但版本、依赖和 FlashInfer kernel 状态不同，运行顺序也没有交替。它们证明负载与输出可复现，尚不足以把数毫秒差异归因为 Foundry。Ember 的现有 TTFT 又采用内部入队边界，不能与这张表直接排名。下一轮需统一外部 HTTP 服务边界、固定缓存状态，并交替重复成熟框架和 Ember 的测量。

调度器 claim `c_47b47880d8ee4bef9fc6838ecff31834`，GPU 6，北京时间 17:30:22–17:33:19，作业完成后已释放。
