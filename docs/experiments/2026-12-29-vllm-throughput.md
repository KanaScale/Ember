# 原生 vLLM 与 Ember 复用同版算子的吞吐对照

**Ember 复用 vLLM 算子时，稳态吞吐为 1780.9 token/s，原生 vLLM 为 1782.3 token/s，相差 −0.075%。** 两组处理相同的 65,536 个输出 token，Ember 多用 27.6 ms。计入全部 128 条长请求后，差距为 −0.31%。两组热缓存新进程到引擎 Ready 分别为 4.818 和 45.110 s。

| 路径 | 稳态输出 token/s | 128 条长请求 token/s | 稳态耗时 s | Ready s | 请求峰值 MiB/卡 |
|---|---:|---:|---:|---:|---:|
| Ember + vLLM 算子 | 1780.9 | 1765.8 | 36.799 | 4.818 | 32533.7 |
| 原生 vLLM 0.36.0 | 1782.3 | 1771.3 | 36.771 | 45.110 | 31909.7 |
| Ember 默认算子 | 1903.3 | 1896.0 | 34.432 | 4.775 | 32563.7 |

三组平均在途请求数均超过 63.999，零抢占。原生 vLLM 和 Ember 默认组的 133 条输出与项目参考逐条一致。Ember 复用 vLLM 算子时，128 条长请求的 token 与文本全部一致，另 5 条短请求中有 1 个 token 不同。首条第 16 个 token 为 ` graph`，其余两组为 ` Graph`，见[同前缀分数](2026-12-29-vllm-operators-tp4.md#输出与复现)。

## 差距集中在哪个阶段

按长请求的全局输出顺序，把第 32,768 至 98,304 个 token 之间的计时窗口等分为四段，每段 16,384 个 token。[分段 CSV](../figures/2026-12-29-vllm-throughput.csv)记录每段耗时、首 token、进入与完成请求数。首尾两段均有 64 条请求已返回首 token 并持续解码，期间没有请求进入或完成。中间两段合计发生 64 次请求更替。下表分别合并同类区间，按总 token 除以总耗时计算。

| 输出阶段，各 32,768 token | Ember + vLLM 算子 | 原生 vLLM | Ember 默认 | Ember + vLLM 算子相对原生 |
|---|---:|---:|---:|---:|
| 满批连续解码 | 3323.3 | 3366.0 | 4024.7 | −1.27% |
| 包含请求更替 | 1216.4 | 1212.0 | 1246.4 | +0.36% |

与原生 vLLM 相比，Ember 复用 vLLM 算子后在连续解码段多用 125.0 ms，在请求更替段少用 97.4 ms。两段差异部分抵消。与 Ember 默认组相比，切换算子后多用 2.366 s，其中 1.718 s（72.6%）落在满批连续解码段。后续定位适合优先检查批次 64 的 Decode 图和逐层内核耗时。

## 对照口径与证据

- **输入和负载**　h20 的 H20 4–7，CPU 90–179，Qwen3-32B BF16 TP4，上下文 4096，16-token 页，最大并发 64，批次预算 2048，贪心并忽略 EOS。先跑 1+4 条各输出 32 token 的短请求，随后 128 条各输入 2048、输出 1024 token。两端对 133 条文本用同一分词文件重编码，262,397 个输入 token 的 ID 序列摘要一致。统一用同机异步引擎接口和单调时钟，整批吞吐从首条长请求发出计至最后一条完成。
- **资源**　沿用[每卡 32 GiB 上限](2026-12-14-startup-fairness.md)。Ember LOAD 内部预算 32,008 MiB，原生 vLLM 的 `gpu_memory_utilization=0.315`，KV 容量 208,896 token。NVML 每 20 ms 采样，从首条请求发出取至全部完成的整卡最大值。Ember 复用算子组高出 624 MiB。两组前缀缓存均启用，Ember 记录命中 1,097 token，vLLM 为 0。
- **算子与运行时**　原生 [vLLM 0.36.0](https://pypi.org/project/vllm/0.36.0/) 用独立环境 `/data/nvme2/kanascale/envs/vllm-upstream-0.36.0`，Torch 2.14.0+cu130、Transformers 5.22.2、FlashInfer 0.7.6.post1。两端使用相同 wheel 的核心和 FA3 扩展，SHA-256 前缀分别为 `45d0655ae010`、`910d08e0edb5`。原生端使用 AsyncLLM、spawn、FlashAttention 3、MNNVL 融合归约，四卡 AOT 命中并在线捕获图。Ember 仍用自己的调度、通信、选词与图恢复，Torch 2.14.1+cu130、Transformers 5.19.0、FlashInfer 0.7.4。
- **复现**　原生端独立进程预热 5 条短请求，首次编译和预热进程 Ready 为 245.923 s，确认 17 片权重驻留后新进程正式计时。复用[两组 Ember 的正式记录](2026-12-29-vllm-operators-tp4.md) `bench4Bfix`、`bench4A`。原生端与 `bench4Bfix` 同一工作区 `0d2268b` 加现场改动，Ember 源码摘要 `e80309929ea2`，相同的驱动 `experiments/startup_fairness.py` 摘要 `4d00925ff39d`。原生端 2026-12-29 北京时间 15:57:30–16:03:57，claim `c_a520b82fd8524839846a133aa4455291` 已释放。
- **原始证据**　h20 的 `/home/kanascale/Ember/experiments/runs/vllm-ops-20261229/bench4V036/` 保留 `runner.py`、`measure.py`、环境和前后身份记录。实际配置、计数器和逐 token 数据在 `load/{actual,metrics,events}.json`。在 Ember 根目录、项目 Python 路径下，分别用 `compare.py` 和 `segments.py` 传入该目录的绝对路径，可复算 `comparison.json`、`segments.json`。

**范围。** 每组一次，三组同卡分时测量，原生组运行时 0–3 号卡另有作业。计时覆盖引擎接口，未测 HTTP。此处的接近仅描述这次负载。同一扩展允许不同的融合、调度和调用路径，分段结果来自请求时钟，无法单独归因于某个 CUDA 内核。
