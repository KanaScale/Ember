# 原生传输的 C64 稳态吞吐验收

**未观察到吞吐回退。** 同一 SAVE、相同累计优化 LOAD，启用原生权重传输后，稳态输出吞吐 1674.17 → 1677.64 token/s（+0.21%），整批 1692.21 → 1693.39 token/s（+0.07%）。保留[原生双缓冲传输](2026-12-12-native-transfer.md)。

| 观测项 | 原流水线 | 原生传输 |
| --- | ---: | ---: |
| 稳态输出 token/s | 1674.17 | 1677.64 |
| 稳态窗口时长 / 平均在途请求 | 39.145 s / 63.98 | 39.064 s / 63.98 |
| 整批 131072 个输出 token 耗时 | 77.456 s | 77.402 s |
| 平均 TTFT / P99 请求时长 | 10.165 s / 44.842 s | 10.142 s / 44.801 s |
| 每请求平均 token 间隔的均值 | 27.538 ms | 27.530 ms |
| 请求期峰值，最满卡 | 32543.69 MiB | 32543.69 MiB |
| KV 抢占 / LOAD 捕获 | 0 / 0 | 0 / 0 |
| 同次 LOAD 的 HTTP Ready | 7.378 s | 6.891 s |

## 计时和验证

h20 H20 4–7，Qwen3-32B BF16 TP4，B64，context 4096，LOAD 预算 32008 MiB/卡，449 个物理 KV 组。沿用上轮启用 InitPlan、图外算子离线准备、提前 H2D、合并 TP 缓冲区、并行 prefill 及 mixed 2048 的启动配置。先原流水线再原生，唯一性能开关差异为 `EMBER_WEIGHT_TRANSFER_LIBRARY`。两组都独立 LOAD，先完成相同的 1+4 条 32 token 请求，再由 AIPerf 0.14.0 在 h20 回环地址保持 64 并发，依次补入 128 条不同提示，每条 2048 输入、1024 输出，greedy、忽略 EOS。

- **稳态**按[基准服务](../../benchmarks/ember_server.py)收到引擎逐 token 输出时的单调时钟排序，取第 32768 至第 98304 个 token 的时间差，分子为新增 65536 个 token。两组窗口内均完成 64 条请求，包含后续请求的 prefill 和解码。平均在途量按各 HTTP 请求与窗口的重叠时长之和除以窗口时长计算。
- **整批**按 AIPerf 原始 SSE 的首请求发出至最后响应，分子为实际 completion usage 总和。NVML 取同区间最满卡采样峰值。两组每条长请求都经 HTTP、长度、结束标记和历史全文核验，连同预热共 133 条逐 token ID 一致。主批量均为 64，前缀命中分别为 1114 / 1110 token，每 rank 恢复 7 张 decode 与 22 张 prefill 图。
- **版本**为 h20 主工作区 `d30644f` 加未提交差异 `3dda740a6199`，两组及各自前后 416 项哈希一致。归档 `49a1ce44fcc1`、Runtime v4 `61afdcf610d3`、BLAS native-v2 `eff055342e65`、传输库 `eb0838c876b0`。基准服务按需记录，未修改模型执行代码。

## 复现

在 h20 的[验收环境](../team/server-workspace.md)中设置当前有效的 GPU 4–7 分配 `LEASE` 和新目录名前缀 `RUN_NAME`，执行以下[采集](../../experiments/load_init_ablation/run.py)和[复算](../../experiments/load_init_ablation/steady.py)。

```bash
export PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=4,5,6,7
run="experiments/runs/${RUN_NAME:?}"
args=("${LEASE:?}" early --steady --pack-tp-buffers
      --archive-aot experiments/runs/first-use-20261212-next-paired/archive-aot
      --transfer-library experiments/runs/native-weight-20261212/libember_transfer.so)
python -B experiments/load_init_ablation/run.py "$run-python" "${args[@]}"
python -B experiments/load_init_ablation/run.py "$run-native" "${args[@]}" --native-transfer
python -B experiments/load_init_ablation/steady.py "$run-python" "$run-native"
```

实际 `RUN_NAME=first-use-20261212-next-steady`。见[结果](../../experiments/results/steady-transfer-20261212/analysis.json)和[证据包](../../experiments/results/steady-transfer-20261212/evidence.zip)。解压后可将两个复算参数改为包内的 `python` 和 `native` 目录。后续验收按[项目约定第 8 条](../../AGENTS.md)执行。

单模型、单负载、每组一次，两项吞吐差异按持平解读。稳态窗口覆盖一次完整请求更替，未测长时间压力下的漂移。预算约束 KV 推导，NVML 峰值含整卡其他占用。使用相同启动归档，未启用另一套混合分桶、私有 FA3 与 cohort 调度。仅对本次原生传输开关作配对判断。GPU 4–7 已清空，本次 claim 已释放。
