# Foundry-vLLM 隔离 worktree 流式基线（2026-11-28）

按[执行计划](../strategy/ember-prototype-execution-plan.md)在 h20 的 GPU 6 上运行了三轮独立进程的 Qwen3-1.7B BF16 流式基线。入口为 `experiments.vllm_stream_suite`，每轮一个长 prompt 和一个短 prompt，长请求先启动，短请求目标错峰 10 ms；各生成 8 个贪心 token。原始 [summary.json](../../experiments/results/h20-2026-11-28-vllm-clean-vendor-stagger10-3runs/summary.json)、逐轮 JSON 和 stdout/stderr 已归档。

## 环境与启动排障

Python 环境是 `/home/kanascale/envs/foundry-vllm`，运行时通过 `PYTHONPATH` 强制加载提交 `eed7819a258033030a03e0f56d8fc7543434e1dc` 的独立 worktree `/home/kanascale/ember-baselines/vllm-foundry-eed7819`。套件每轮验证 `vllm.__file__` 都在该目录；该 worktree 的 `git status --short` 为空。模型快照是 Qwen3-1.7B 的 `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`。

首次启动缺少 FlashAttention CUDA 扩展，第二次在 DeepGEMM 预热失败；两次都没有产生性能数据。干净 worktree 未包含原预编译安装中的 16 个 `.so` 和未纳入 Git 的 vendored DeepGEMM 运行文件。最终运行在独立 worktree 内引用了原安装 `/home/kanascale/foundry-vllm/vllm` 的同提交二进制，并补入其 vendored DeepGEMM 文件；这些文件为 Git 忽略项，原安装的未提交 Python 改动没有进入测量路径。因此这是**隔离的 Foundry fork Python 源码 + 同提交预编译组件**基线，不是独立构建或上游 vLLM 基线。

## 三轮结果

| 指标 | 中位数 |
| --- | ---: |
| 实际错峰 | 11.18 ms |
| 模型初始化至 ready | 8.47 s |
| 长请求客户端 TTFT | 24.15 ms |
| 短请求客户端 TTFT | 23.85 ms |
| 长请求完成时间 | 100.28 ms |
| 短请求完成时间 | 89.18 ms |

三轮均通过前 4 个 token 与既有参考的检查，长、短请求各输出 8 token，且各自的完整 8-token 序列在三轮间一致。这里的 TTFT 从客户端请求开始到收到首个流式 token；Ember 当前 TTFT 从内部入队计时，不能直接比较绝对数值。这个 fork 基线主要提供正确性、启动和输出节奏的参考。仍需真正上游 vLLM 与 SGLang 的隔离环境，以及统一外部服务边界的配对测量。

GPU 6 通过调度器即时领取；成功运行的 claim 为 `c_82d38c162eeb4043897f4bf0fa458f75`，北京时间 16:49:23–16:50:33，作业结束后已释放。前两次失败的 claim `c_15bea4779cf447c0a161211e7063fd37`（16:42:40–16:43:50）与 `c_7d536dceadd04f1293f34d029f7fa7b7`（16:45:31–16:46:22）也均在确认无进程后释放。
