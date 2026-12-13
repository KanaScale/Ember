# 固定物理 KV 容量消融

**Qwen3-32B TP4、24 GiB/卡、冷 C64 下，多给 KV 800 MiB/卡，整批吞吐从 1266.68 升至 1458.38 token/s（+15.13%）。** 两组均零抢占。容量改变了可接纳批量，进而影响图桶填充和最后一波请求的完成时间。

## 同归档配对

h20 H20 GPU4–7，BF16，context 4096，max batch 64。复用[原矩阵](2026-12-09-fixed-memory-matrix.md)的 128 条不同请求，2048 输入、1024 输出，greedy、忽略 EOS。假设降低物理 KV 上限会把主批量从 32 降至 27。先完整再限容，各一次独立 LOAD，无请求预热，唯一变化为 `load_device_memory_budget_mib` 23812→23012。整卡外部上限均为 24 GiB。服务端按最紧 rank 实际非 KV 占用绑定 32 MiB 物理组。

| 指标 | 完整容量 | 限容 |
|---|---:|---:|
| KV 组数 / 实际峰值 MiB 每卡 | 193 / 6176 | 168 / 5376 |
| 可用 KV token | 98,800 | 86,000 |
| Ready / 请求峰值 MiB 每卡，最满卡 | 18167.69 / 24359.69 | 18167.69 / 23559.69 |
| 主批量 / 含 decode 的计划步数 | 32 / 4333 | 27 / 5550 |
| 纯 decode 图重放 / 其中 32 行图 | 3943 / 3891 | 4616 / 4585 |
| 纯 decode 有效行占比 | 99.69% | 79.52% |
| 接纳推迟计数 / KV 抢占 | 3306 / 0 | 4416 / 0 |
| 整批秒 / 输出 token/s | **89.875 / 1458.38** | 103.477 / 1266.68 |
| TTFT 均值 / P99（秒） | 24.79 / 32.90 | 28.36 / 50.30 |
| 请求完成 P99（秒，AIPerf） | 46.76 | 64.38 |
| SSE 内容间隔 P99 / 最大（ms） | 60.71 / 301.41 | 58.84 / 322.82 |

## 为什么差了 13.60 秒

- 两组每 rank 绑定时的非 KV 占用均为 17620.875 MiB，前缀命中均 1115 token，实际 prefill 均 261029 token。NVML 峰值恰好相差 800 MiB。按每请求 3072 个 KV 槽位、另留一页写时复制，主批量估计 32 / 27，与实际众数相符。
- [图选择](../../ember/graphs/graph_manager.py)向上取二次幂，27 行也执行 32 行图。按图桶行数减去实际纯 decode 行数，填充从 394 增到 30111 行。混合批从 390 增到 934，prefill 图两组均零次重放。
- 第 108 条完成时，完整组用时 89.30 秒、限容组 88.23 秒。随后 20 条全部完成分别再用 0.58 和 15.25 秒。限容组有 874 步计划批量为 20，符合 128 = 4×27 + 20 的尾批。**净差集中在收尾阶段**，应分别考察有限突发和持续到达。

[历史 vLLM 0.35.0](2026-12-09-fixed-memory-matrix.md)同数据集为 86016 个 KV token、1305.48 token/s。本轮完整组高 11.71%，限容组低 2.97%。KV 容量变化足以解释这一量级的吞吐差。要进一步定位非 KV 空间来自哪里，应在相同 KV 上限下逐项比较工作区与图池布局。

## 验证与复现

h20 本机 AIPerf 0.14.0 按首请求开始至最后 SSE 包计算每组 131072 个输出 token，启动单列（Popen→HTTP Ready 9.431 / 8.032 秒）。20 ms 目标间隔 NVML。两组四 rank 均恢复 7 个 decode 桶，零 LOAD capture，256 条请求全部通过 SSE、usage、回分词与历史全文核验。前后代码、Runtime、归档哈希一致。GPU 已清空，沿用 10:00–13:00 北京时间预约，无新增 claim。

- 版本为 `d30644f` 加[实验脚本](../../experiments/kv_fixed_ablation.py)，生产代码无改动。Torch 2.14.1+cu130、FlashInfer 0.7.4、Runtime v4。SAVE 为 `runtime-fixed-startup-default-20261210/archive`，`complete.json` SHA256 为 `9287c69cce407364ef6edb0b0f46768af291ce0b7d8708fa9ad03f18b8d51c51`。
- 两组开启弹性 KV、共享工作区、权重布局、reduce-norm、prefill 图与融合、合批、首 token relay、mixed 2048、4 ms 接纳、两项 InitPlan、tokenizer/权重传输重叠、提前 CUDA、meta 预热与精确 CuTe，服务/权重线程 4/8。独立 rank 权重文件关闭。
- h20 主目录 `experiments/runs/kv-fixed-ablation-20261212/` 保存原始 SSE、NVML、配置、命令、完整身份及 `audit.py`。[复算结果](../../experiments/results/kv-fixed-ablation-20261212/analysis.json)与[身份](../../experiments/results/kv-fixed-ablation-20261212/identity-before.json)已同步本地。复现用 benchmark 环境执行 `python -m experiments.kv_fixed_ablation --allocation-id <有效分配> --output experiments/runs/<新目录>`。

适用范围为单模型、单配置、每组一次的闭环有限批次。历史 vLLM 来自另一时段和卡组，只作量级参照。配对验证的是 KV 容量及其引起的调度变化，尚未单独量化各项显存节省，也不能把 15.13% 外推为持续到达、跨框架或 Foundry 本身的增益。启动差异不作因果归因。
