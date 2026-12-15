# Resident Runtime · 常驻 GPU 进程和可卸载执行镜像

**Qwen3-32B TP4 完成首条 32 token 从 5.044 秒降到 2.153–2.168 秒，保留图重载为 1.408–1.452 秒。** 每卡空闲增量分别为 329 MiB 和 2003 MiB。建议优先常驻通用 Worker，把保留图的预算给近期可能再次加载的模型。

## 最终版 LOAD 对照

| 计时起点与 LOAD 路径 | Ready s | 首 token s | 32 token 完成 s | 首次 H2D s | 权重到齐 s | 稳态 token/s | 请求峰值 MiB/卡 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 正序 · 新进程 | 4.726 | 4.793 | 5.044 | 3.418 | 4.610 | 1890.66 | 32551.69 |
| 正序 · 通用 Worker 首次 LOAD | 1.849 | 1.915 | 2.168 | 0.439 | 1.576 | 1887.88 | 32551.69 |
| 正序 · 同镜像重载 | 1.141 | 1.168 | 1.408 | 0.143 | 1.138 | 1882.03 | 32549.69 |
| 反序 · 通用 Worker 首次 LOAD | 1.832 | 1.901 | 2.153 | 0.430 | 1.564 | 1893.00 | 32551.69 |
| 反序 · 同镜像重载 | 1.184 | 1.211 | 1.452 | 0.145 | 1.181 | 1885.05 | 32549.69 |
| 反序 · 新进程 | 4.726 | 4.793 | 5.044 | 3.439 | 4.587 | 1885.88 | 32551.69 |

- **起点。** h20 单调钟。新进程从创建进程前算起。常驻两组从读入本次 LOAD 配置前算起，包含选定模型后的绑定、tokenizer、全部权重传输和真实请求。首次 H2D 取最早 rank，权重到齐取最晚 rank。通用预热另用 2.816 / 2.829 秒。若进程也在请求时创建，常驻路径全程为 5.340 / 5.338 秒，其中固定等待 250 ms 采样空闲显存。收益依赖提前准备。
- **保留图的价值。** 在通用预热基础上再缩短 760 / 701 ms。重载时权重到齐到 Ready 仅需 3–4 ms。上次服务结束后的卸载用时 152 / 152 ms，卸载与重载到首条的耗时合计 1.560 / 1.604 秒。NVML 每卡空载 514.81 MiB，通用预热后 843.69 MiB，保留图后 2517.69 MiB。
- **稳态。** 798 条请求的 token 和文本全部一致。每卡预算参数 32008 MiB，449 组 KV，有效并发 64，零抢占。每 rank 的 132 个混合批次、6090 行混合 decode 和各桶回放次数相同。相对同轮新进程，通用预热的吞吐变化为 −0.15% / +0.38%，重载为 −0.46% / −0.04%。反序中 GPU 2 在首次激活、重载、新进程的稳态平均 SM 频率为 1964、1951、1956 MHz，温度为 54、60、58°C。其余卡平均频率约 1980 MHz。
- **修正前。** 首版重载沿用服务期 4 个线程，权重传输最慢 rank 用时 1.400 / 1.425 秒，首条 1.817 / 1.834 秒。统一为首次 LOAD 使用的 8 个读取线程，传输降到 1.000 / 1.041 秒，服务前恢复为 4 个线程。上表仅取修正后的两轮。

## 接入方式

沿用[执行镜像](2026-12-15-execution-image.md)及[通信和图外内核](2026-12-15-image-startup.md)的构建与索引传输配置。SAVE 增加 `EMBER_RESIDENT_WEIGHTS=1`，同时启用 `EMBER_EXECUTION_IMAGE=1`、`EMBER_IMAGE_STARTUP=full` 和权重打包。LOAD 自动识别归档中的权重映射，实验还设了 `EMBER_WEIGHT_RESTORE=root`。在 `CUDA_VISIBLE_DEVICES` 指定分配的 TP 组后，服务进程可在选模型之前准备好 Worker。

```python
from ember.distributed.resident import ResidentRuntime

with ResidentRuntime() as runtime:
    # 进入上下文已完成 prepare()。之后才选择模型和归档。
    engine = runtime.load(config)
    first = engine.generate_many(prompts, 32)
    parked = runtime.unload()
    engine = runtime.load(config)
    second = engine.generate_many(prompts, 32)
```

1. [通用预热](../../ember/distributed/resident_worker.py)并行准备 CPU 端 tokenizer 类与每卡独立进程、CUDA 主上下文、后端导入和 Gloo。首次 LOAD 按已选模型绑定权重、两套通信资源和图，仍经过全组 Ready。
2. [卸载](../../ember/distributed/worker.py)排空服务，等待两个流与所有 rank，重置通信状态，撤销 KV 和[权重根](../../ember/weights/weight_vmm.py)的物理映射。每卡保留同一虚拟地址、通信对象、10 张 decode 图和 22 张 prefill 图。清掉可释放的临时缓存后，诊断请求不再让下一次 KV 容量从 449 降到 446 组。
3. [重载](../../ember/distributed/resident.py)按配置、模型身份与归档执行计划匹配。命中时重读索引传输计划、校验分片并重新填充全部权重，创建新的调度器、请求状态与 KV 预算。两代权重的基址一致。每卡均提交 245 次 H2D，共 16,382,076,928 字节。
4. 默认保留一个镜像。可通过 `max_images` 限制活跃加停放的镜像数，按 LRU 淘汰。显式 `prepare()` 可另外准备一组通用 Worker。`idle_budget_mib` 在停放时按最满设备的 CUDA 用量淘汰停放组。`unload(retain=False)` 释放当前组，退出上下文关闭全部进程。

## 验证与复算

- h20 H20 0–3，同机 CPU 0–89，Qwen3-32B BF16 TP4，17 个分片热页缓存。完整累计配置保留执行镜像、通信和图外内核、根传输、共享 BLAS 工作区、双流、ReduceNorm、混合前向与动态 KV。SAVE 单独用时 18.69 秒，归档 443,414,659 字节。三种 LOAD 共用该归档。
- 首请求与 4 条预热各 32 token。C64 运行 128 条各 1024 token，取中间 65,536 个输出 token。检查 token ID 和文本摘要、各 rank 回放桶、混合批次、抢占和 NVML 请求峰值。另用 5 条参考回复独立检查两次激活，每次对比 SAVE 的 40 个 decode 输出摘要和 88 组 prefill KV。两代 PID 和图对象标识一致，权重和 KV 在每次停放后均为 0 字节，LOAD 无重新捕获。
- [实验驱动](../../experiments/resident_runtime.py) · [原始日志复算](../../experiments/resident_runtime_report.py) · [计时与身份摘要](../../experiments/results/resident-20261215/analysis.json) · [生命周期测试](../../tests/test_resident_runtime.py)。h20 的 `experiments/runs/resident-20261215/` 保留各组命令、事件、资源采样、工作区 diff 和逐文件摘要。在仓库根目录执行 `python3 -B -m experiments.resident_runtime_report`。CPU 257 项测试及 55 个子测试通过。
- 最终版本为 `a316e897` 加工作区 diff `0e78a67d16a4` 及未跟踪源码，Foundry v4，传输库 `786ded153ae2`，归档摘要 `ffdf0cf2abbb`。S3 生成归档，I_probe3 做正确性检查，I_cold_fix 和 I_cycle_fix 及其反序组做性能对照。各组前后检查源码、Runtime、归档与清理结果，GPU 0–3 已清空，保留已有预约。

**边界。** 只验证上述热页缓存、单个稠密 TP4 组的直接引擎入口。服务进程需持有 Runtime，默认新进程入口保持原行为。旧执行镜像可以预热进程，保留图需新 SAVE。跨模型轮换、多组共驻和空闲预算淘汰仅做 CPU 控制逻辑测试。反序 GPU 采样只能说明频率差异与吞吐变化同时出现，重载稳态仍待验收。
