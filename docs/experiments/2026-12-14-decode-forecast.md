# 首次部署按长度预测 Decode 图桶

**SAVE 选桶不再需要历史请求记录。** 由模型配置、显存预算、并发和请求长度独立选出 `1 2 4 8 16 24 32 40 64`，与[使用历史分布的直接探测](2026-12-14-gemm-probe.md)一致。固定预测的 222 组 KV 后，主批 36 行预测与实测均为 2961 步，尾批 20 行预测 989 步、实测 990 步。

## 预测和预算

假设无共享前缀、固定并发补入时，CPU 调度模拟可以预测高频纯解码行数。[预测器](../../experiments/decode_forecast.py)按 TP 本地投影、归一化和词表分片估算 BF16 参数。用设备映射粒度、每卡 KV 头数、层数及页长构造 KVResidencyPlan。每卡 25 GiB，沿用 764 MiB 外部余量，内部 24836 MiB。权重估计 15623.17 MiB，本轮为运行时预留 2048 MiB，为 11 张候选增量图各预留 4 MiB。可绑定 222 个 32 MiB 物理组，每组 32 页，每页 16 token。

以不同首 token 生成互不共享前缀的合成请求，复用 Ember Scheduler 的 FIFO、分页、接纳、混合前向及释放逻辑。只累计走 Decode 图的步数。CPU 预测共 3984 步，实测直方图含预热共 4049 步，预热不涉及 20 和 36 行。预测混合前向内解码 4099 行，服务记录为 3883 行。高频批量配合[单层投影探测](../../experiments/gemm_probe.py)及原动态规划选择 B24、B40。预测与选择写入 `probe/selection.json`，先于最终 SAVE 和两组服务测量。

LOAD 实际绑定时非 KV 为 17622.875 MiB/卡。按相同预算可容纳 225 组，较保守分配多 96 MiB。从 222 增至 223 组就能容纳第 37 条等长请求。[事后 CPU 复算](../../experiments/results/decode-forecast-20261214/sensitivity.json)仅改变模拟容量，225 组时主批 37、尾批 17，仍选 B40、B24。

## 同预算 LOAD

| 指标 | 历史负载选桶 | 首次部署预测 |
| --- | ---: | ---: |
| 稳态输出 token/s | 1563.73 | 1565.37 |
| 整批输出 token/s | 1566.77 | 1571.23 |
| 平均在途 / 稳态完成数 | 62.151 / 72 | 62.155 / 72 |
| 36 行 GPU 单步中位耗时 ms | 11.955 | 11.992 |
| LOAD 至 HTTP Ready 秒 | 5.398 | 5.480 |
| 启动峰值 MiB/卡 | 18169.69 | 18169.69 |
| 请求峰值 MiB/卡 | 25285.69 | 25285.69 |

Qwen3-32B BF16 TP4，H20 4–7，CPU 90–179，context 4096、最大批量 64。两组固定 222 组 KV，均开启有效行分段、双 InitPlan、权重原生传输和索引、AOT、提前建模、通信合并、共享工作区、紧凑计划、Tensor Core、并行 prefill、动态混合前向、请求更替与 4 ms 接纳。热权重，先历史方案再预测方案，各一次。1+4 条 32 token 请求预热，同机 HTTP C64 补入 128 条 2048→1024 贪心请求，忽略 EOS。用服务器单调时钟统计第 32768 至 98304 个输出 token。两组各 133 条请求逐 token 匹配，零抢占和现场捕获，均重放 B40 共 2965 次、B24 共 998 次。

## 复现

[配对驱动](../../experiments/decode_bucket_density.py)使用 `--forecast`，依次执行 `save`、`baseline`、`candidate`。独立规划可运行 `python -m experiments.gemm_probe probe-config.json output-dir`，在标准 SAVE 配置顶层增加以下字段。输出目录预先创建，沿用 SAVE 的设备与 BLAS 环境。

```json
{
  "budget_mib": 24836,
  "workload": {
    "requests": 128,
    "concurrency": 64,
    "lengths": [[2048, 1024]],
    "runtime_reserve_mib": 2048
  }
}
```

预测及投影探测子进程 5.52 秒，峰值 1363.63 MiB/卡。最终 SAVE 17.29 秒，峰值 18217.69 MiB/卡。200 项 CPU 测试、24 个子测试通过。HEAD `a316e89` 加工作区增量，tracked diff `832e768b63a4`，Runtime v4，LOAD 传输库 `c3eb1ffcf46b`。基线 `gemm-probe-20261214/archive-direct`（`75d399dfad41`），候选 `decode-forecast-20261214/archive-direct`（`e29dd79d3404`）。[预测、逐卡采样、实测分布与哈希](../../experiments/results/decode-forecast-20261214/analysis.json)。h20 原始记录位于 `experiments/runs/decode-forecast-20261214`。各阶段前后身份一致。北京时间 2026-12-14 11:17:54–11:21:29，claim `c_95787bc72df242daaafbe61084ab425b` 已释放。

**范围。** 实验入口默认关闭。运行时和单图预留是估计值。两组绑定预测容量，因此验证了固定容量下的分布及布局，未实测 225 组或自动用尽显存。GPU 仅验收该同长稠密 TP4 负载，稳态 +0.10% 按持平处理，单次 Ready 多 82 ms。多组长度按顺序循环，仅有 CPU 测试。未模拟前缀共享、提前 EOS、真实到达时间和超时策略。试验框架复用环境与正确性参考，预测与选桶不读取历史请求轨迹。
