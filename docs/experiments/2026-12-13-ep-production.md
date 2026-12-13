# EP4 正式接入分块、批量 prefill 与混合前向

**Qwen3-30B-A3B、EP4 + attention DP4、C16 长输入，整波合批将稳态从 1685.1 提至 2124.6 token/s（+26.1%）。** 比[同负载历史数据](2026-12-12-ep-dp-steady-three.md)中 vLLM 0.35.0 的 1797.0 高 18.2%，比 SGLang 1.0.0 的 2333.8 低 9.0%。混合前向没有显示额外收益。

## 最终代码的 LOAD 对照

| 配置 | 稳态 token/s | 整批 token/s | 平均 TTFT 秒 | 平均 TPOT ms | Ready 秒 | 峰值 MiB/卡 | prefill 批/混合批 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 + pack | 1685.1 | 1681.7 | 0.591 | 8.92 | 12.234 | 24385.69 | 48/0 |
| 8208 预算 | 1947.3 | 1946.6 | 0.779 | 7.46 | 10.228 | 24893.69 | 12/0 |
| 8208 预算 + 混合 | 1938.9 | 1939.2 | 0.787 | 7.49 | 10.131 | 24893.69 | 12/9 |
| 32768 预算 | **2124.6** | **2124.0** | 1.172 | 6.39 | 10.232 | 26723.69 | 3/0 |

- [分块与 pack](2026-12-13-ep-turnover.md) 已接入正式入口。沿用 `--tp-size 1 --ep-size 4 --ep-fused-moe --ep-attention-dp --ep-decode-relay --attention flashinfer` 和累计优化。省略分块时，长上下文新 SAVE 使用 2048，LOAD 从归档取值。旧 128 归档可原样加载，升级到 2048 需新 SAVE。归档为 `ep-turnover-20261213/archive-2048`。
- **吞吐优先**。SAVE 和 LOAD 增加 `--coalesce-prefill --coalesce-requests 16 --batch-token-budget 32768`，使用 `ep-production-20261213/archive-full`。每波 16 条一次 prefill，每卡多用 2338 MiB，平均首 token 多等 0.581 秒。
- **较低首 token 延迟和显存**。使用 `--coalesce-prefill --coalesce-requests 8 --batch-token-budget 8208`，归档为 `ep-production-20261213/archive-wide`。同归档开启 `--mixed-forward` 后，9 次混合前向合入 72 行 decode，稳态低 0.43%，默认关闭。两种合批归档首次 SAVE 加 16 token 请求及退出分别为 13.78、13.93 秒。

## 余下差距

按累计 token 切分稳态。两侧没有请求完成，中段完成 16 条。

| 组 | 8192→12288 秒 | 12288→20480 秒 | 20480→24576 秒 |
| --- | ---: | ---: | ---: |
| 2048 + pack | 2.077 | 5.614 | 2.031 |
| 8208 预算 | 1.817 | 4.832 | 1.765 |
| 32768 预算 | 1.656 | 4.454 | 1.602 |
| 历史 SGLang | 1.567 | 3.889 | 1.564 |

整波相对 SGLang 多用约 0.69 秒，约 0.57 秒在中段。用中段减去两侧合计，估算更替带来的额外耗时为 1.20 对 0.76 秒。更大的批次也缩短了两侧 decode 时间。负载中多条输出有重复片段，批内进度更齐可能改变专家路由分布。下一步优先拆解四个 rank 重复执行 prefill 注意力、专家计算和归约的耗时。

## 路径与证据

[引擎](../../ember/distributed/engine.py)复用 TP 的调度预算、合批和 `mixed_chunks`，在所有 rank 仍持有完整 KV、输入 token 已在主机且没有待回收 decode 时同步混合采样。一旦有行进入所属 rank 独立 decode，整步沿用原图和设备 token 接力。[调度器](../../ember/scheduling/scheduler.py)只将复制的 prefill KV 发布为共享前缀，避免后续请求命中其他 rank 未写入的生成段。同步与异步的部分页复用均有[回归测试](../../tests/test_ep_turnover.py)。

修复共享前缀前，正式 pack 为 1680.9，8192 预算为 1945.6，混合后为 1916.8。四条完整提示正好占满预算，混入 decode 后 prefill 从 12 批变成 13 批。增至 8208 后恢复 12 批，吞吐 1938.7。整波为 2114.4。最终代码重新测量了表中四组。

h20 GPU 0–3、CPU 0–89，同卡顺序执行。BF16、4097 个逻辑 KV 块、context 4096、greedy、忽略 EOS、5 ms 入队窗口。预热 16 条 2048 入 64 出，正式 32 条 2048 入 1024 出。服务端同机计时，稳态取第 8192 到 24576 个输出。每组有效并发约 16，48 条输出与原基线逐 token 一致，零抢占、零 LOAD 捕获。批次数含预热，显存取正式请求期每卡最大值。CPU 84 项通过、4 项跳过。9 个 claim 均已释放。

HEAD `d30644f`，tracked diff `55e6ac3c2ee7`，最终 engine `0765c9218`、scheduler `959902e63`。保留 InitPlan、加载重叠、EP 小专家、执行融合、输入 staging、计划复用、词表切分和 decode 接力。h20 原始目录 `experiments/runs/ep-production-20261213`。[命令、开关、归档与 GPU 租约时间（UTC）](../../experiments/results/ep-production-20261213/analysis.json) · [逐 token 时间、输出、哈希和复算脚本](../../experiments/results/ep-production-20261213/evidence.zip)。

**范围。** 每配置每版一次，外部框架沿用同卡同负载历史结果。峰值显存随 SAVE 规划容量变化，KV 预算保持不变。混合前向只验证了完整复制 KV 的路径，未复用 TP 专有预填充图。默认组本次 Ready 高于首次 10.228 秒，不据此判断启动收益。分段估算不能替代 GPU 算子计时。
