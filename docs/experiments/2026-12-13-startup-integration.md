# 统一启动计划与 LOAD 对照

**EP4 启动缩短 30.0%，DP4 缩短 16.3%。TP4 没有端到端启动收益，原归档可继续使用。** 六次 LOAD 均逐 token 一致、零 CUDA 捕获、零 KV 抢占。EP 和 DP 采用新启动路径，TP 保留原生产配置。

| 场景 | Ready 秒 | 首批首 token 秒 | 稳态输出 token/s | 变化 | 整批 token/s | 请求峰值 MiB/卡 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EP4 C16 | 10.333 → 7.231 | 0.819 → 0.818 | 2437.0 → 2431.7 | −0.22% | 2437.0 → 2430.1 | 26131.69 → 26111.69 |
| DP4 C16 紧凑 | 10.835 → 9.063 | 2.160 → 1.131 | 590.5 → 589.1 | −0.24% | 588.9 → 585.1 | 69811.69 → 69811.69 |
| TP4 C64 | 6.455 → 6.512 | 0.195 → 0.196 | 1879.9 → 1882.4 | +0.14% | 1871.8 → 1875.4 | 32543.69 → 32543.69 |

Ready 从启动进程计到 HTTP 服务就绪。首批首 token 从首批请求最早发送计到第一个输出，EP / DP 为 16 条长提示预热，TP 为单条短提示。请求峰值取正式请求期最满卡。两列时间分别计量。

## 启动差距来源

- **EP**　最慢权重流水线 2.428 → 0.982 秒。图恢复交接时由仍需等待 1.528 秒变为权重已提前 2.015 秒完成。权重阶段结束至 prefill 就绪的最长间隔 2.959 → 0.992 秒，首批预热仍执行一次模型前向。
- **DP**　每个副本加载 61.02 GiB 权重。最慢流水线 6.005 → 4.155 秒，最后一张图交接至全部权重就绪的间隔 4.648 → 1.146 秒。首批预热墙钟 6.79 → 5.65 秒。
- **TP**　原归档的权重已在图交接前 1.404 秒完成。新索引将最慢流水线 1.707 → 1.169 秒，缩短的时间原本就在图准备期间。两组各恢复 7 张 decode 和 22 张 prefill 图/卡。

## 变更与启用方法

[归档协议](../team/interfaces.md#启动计划) 使用 `GroupPlan` 版本 3。保留已有 `ember-tp-v2`、`ember-dp-v1` 外层格式、旧归档加载路径及稠密传输 ABI。

1. **P0**　[启动计划](../../ember/execution/startup.py) 将归档能力与进程级绑定分开。TP、EP、DP 共用提前建模、最终存储回调、双缓冲 H2D 和图恢复交接。启动期验证能力，稳态调度和生成循环保持原路径。
2. **P1**　TP4 与 DP 的 TP1 副本共用 prefill InitPlan、CuTe 归一化对象和 FlashInfer 离线库。EP 在 SAVE 导出 4 个 SM90 CuTe 对象，LOAD 预先计算 Triton 缓存键，绑定专家对象，保留一次现场 prefill 预热。EP 使用原 decode InitPlan。
3. **P2**　[权重索引](../../ember/weights/weight_index.py) 根据 SAVE 真正使用的分片记录源偏移、目标偏移、步长、补齐和专家配对。[原生传输](../../runtime/weight_transfer/transfer.cpp) 将每个专家的 up / gate 按 32 行交错写入双缓冲。EP 每卡 5054 → 3518 次拷贝，3507 条描述符。DP 每副本 707 条描述符，共享源文件页，各自向 GPU 传输完整模型。

在 h20 主工作区，沿用[原累计参数](2026-12-13-architecture.md)。本次新增的原生库可用以下命令构建。

```bash
out=experiments/runs/startup-integration-20261213
mkdir -p "$out"
g++ -std=c++17 -O3 -fopenmp -shared -fPIC -I/usr/local/cuda/include \
  runtime/weight_transfer/transfer.cpp -L/usr/local/cuda/lib64 \
  -Wl,-rpath,/usr/local/cuda/lib64 -lcudart -o "$out/libember_transfer.so"
```

- 新 SAVE 开启 `EMBER_WEIGHT_INDEX=1`，EP 增加 `EMBER_MOE_AOT=1`，DP 增加 `EMBER_PREFILL_AOT=1 EMBER_FLASHINFER_AOT=1`。所有组沿用 `EMBER_NONFUSED_INIT_PLAN=1` 和权重传输重叠。稠密组继续开启 `EMBER_PREFILL_INIT_PLAN=1`。
- 新 LOAD 开启 `EMBER_EARLY_MODEL_META=1 EMBER_WEIGHT_ON_STORAGE=1 EMBER_WEIGHT_TRANSFER_OVERLAP=1`，`EMBER_WEIGHT_TRANSFER_LIBRARY` 指向上述库。完整选项、原生库和归档 SHA-256 见[数据](../../experiments/results/startup-integration-20261213/analysis.json)。
- 新归档位于 h20 的 `experiments/runs/startup-integration-20261213/`，EP 为 `archive-ep-late`，DP 为 `archive-dp-v1`，TP 为 `archive-tp-v1`。离线 SAVE 分别为 16.39 / 21.69 / 19.24 秒，含验证与退出。索引总计 EP 2.07 MB、DP 0.48 MB，没有额外的模型权重副本。


## 验收条件与证据

h20 H20，BF16、context 4096，固定输出、忽略 EOS。同版源码先原归档后新归档，服务器单调时钟，取中间 50% 输出。EP4 用 Qwen3-30B-A3B 和 GPU 0–3，DP4 用 Qwen3-32B 和 GPU 4–7。两组分开绑定 CPU 0–89 / 90–179，独立端口和缓存，错开约 7.5 秒启动。各 16 条 2048 入 64 出预热，正式 32 条 2048 入 1024 出，平均在途 15.99–16.00，每组 48 条输出一致。TP4 用 Qwen3-32B，GPU 4–7 独占，LOAD 预算 32008 MiB、449 组 KV，预热 1+4 条，再发 128 条同长度正式请求，平均在途 64.00，两组各 133 条输出一致。

中间方案保留在 [analysis.json](../../experiments/results/startup-integration-20261213/analysis.json) 的 `preliminary` 中。早期八卡同时初始化时 CUDA 耗时不匹配，最终对照各场景两次 CUDA 初始化差值均小于 0.09 秒。将 EP 预热加入 decode 初始化记录的两次尝试稳态低 0.39% 和 1.00%，最终保留原捕获边界。DP 全量预映射两种方案 Ready 为 11.94 / 12.04 秒，均已撤回。

HEAD `d30644f` 加未提交变更，六组 Ember 源码清单摘要 `7c7b8eea1a8d`、Runtime v4 清单摘要 `a35c34984c6d`，新原生库 `6865b5eb0615`。各次前后源码、Runtime 和归档身份一致。398 项 CPU 回归及 193 个子测试通过。20 个临时 claim 已释放，保留原有 GPU 4–7 预约。[复算脚本、启动参数、测试日志、变更和逐 token 记录](../../experiments/results/startup-integration-20261213/evidence.zip)。

**适用范围。** 各最终配置一次，三组稳态差异均在 ±0.25% 内，不能排除小幅回退。DP 仍需向每张卡传送完整模型，各 worker 独立进行主机中转。新版本只验收上述硬件、模型与负载，未验证其他 MoE、冷盘或混合拓扑的启动收益。
