# EP4 将 prefill 算子准备前移到 SAVE

**Qwen3-30B-A3B EP4 的 LOAD Ready 从 6.126 秒降至 5.220 秒。** 最慢 rank 的 prefill 准备缩短 624 毫秒。首批首 token 用时基本一致，稳态吞吐变化 +0.44%。

| H20 0–3，同一归档 | 关闭新路径 | 直接绑定 |
| --- | ---: | ---: |
| 启动到 HTTP Ready，秒 | 6.126 | 5.220 |
| 权重就绪到 prefill 就绪，秒 | 0.995 | 0.371 |
| 其中完整预热前向，秒 | 0.981 | 0.336 |
| 首批首 token，秒 | 0.815 | 0.814 |
| 预热 16 条完成，秒 | 1.210 | 1.207 |
| 稳态输出 token/s | 2318.57 | 2328.87 |
| 整批输出 token/s | 2319.32 | 2328.24 |
| 有效并发 | 15.996 | 15.998 |
| 启动 / 请求峰值 MiB 每卡 | 24328 / 26112 | 24328 / 26112 |

## 保留的改动

原预热会构造 FlashInfer 路由 JIT 规格、反复校验头文件，并首次编译输入 RMSNorm。SAVE 在完整前向后收集实际映射的 moe_utils 和 batch_prefill 动态库，导出动态行数的首层 CuTe RMSNorm。新增二进制约 11.9 MiB/卡。LOAD 校验版本、目标和摘要，填充原路由缓存并恢复首层归一化，新对象绑定约 19 毫秒。保留原有四个专家对象、48 层真实预热、通信和 decode 图。现场仍有线性层首次调用、Triton 初始化、CuTe 硬件查询和注意力规划。

- 两层预热的 prefill 准备为 0.334 / 0.329 秒，稳态 2308.80 / 2327.99，对应基线 2333.73 / 2332.97。端到端收益不稳定，已撤回。同期完整预热的反序诊断有一次请求拆成 15+1，rank 0 的 prefill 从 24576 增至 49143 token，稳态 2111.43。
- 复用 SAVE 集群数的候选缩至 0.310 秒，两对 Ready 只分别改善约 0.40 秒，稳态 2292.62 / 2332.50，对应基线 2331.79 / 2332.48。撤回额外的硬件查询替换。诊断组与最终组分开记录。

## 运行和复核

h20 主工作区，CPU 0–89，BF16、TP1 EP4、Attention DP4、C16，4097 个 16-token KV 块，上下文上限 4096，批次 token 预算 32768。沿用提前 CUDA、主机准备与建模、索引权重和原生 H2D、专家 AOT、融合残差、词表分片、输入暂存、计划复用、按卡本地批量 prefill、单次通信与 decode relay。两组均由归档选择 dedicated / multimem。SAVE 增设 `EMBER_EP_PREFILL_AOT=1`，耗时 14.534 秒。LOAD 默认启用，基线仅设 `EMBER_EP_PREFILL_AOT=0`。

服务器单调时钟从进程创建计至 HTTP Ready。预热 16 条 2048→64，正式 32 条 2048→1024，取中段 16384 个输出 token，覆盖 16 条请求更替。两组各 48 条逐 token 匹配参考，零抢占、零捕获，每卡 3 次本地批量 prefill、24576 个输入 token、2109 次图重放。旧归档 archive-ep-late 的 16 条预热也逐 token 匹配。CPU 410 项和 193 个子测试通过。

版本 d30644f 加工作区改动，Ember 源码清单 d60c86933d2c，Runtime v4 清单 a35c34984c6d，原生传输库 c3eb1ffcf46b。PyTorch 2.14.1+cu130、FlashInfer 0.7.4、CUTLASS DSL 4.8.0。归档 `experiments/runs/ep-prefill-init-20261213/archive` 清单 4b0b98721995。见[逐组数据](../../experiments/results/ep-prefill-init-20261213/metrics.json)和[脚本、运行参数、源码差异、哈希与原始计时](../../experiments/results/ep-prefill-init-20261213/validation.zip)。

最终组按开启、关闭顺序各测一次。Ready 降幅 14.79%，其中 CUDA 初始化也从 2.872 降到 2.569 秒，不能把全部墙钟差归给预热。此前开启完整预热的诊断 Ready 为 5.327、5.423、5.421 秒。[历史 DP4](2026-12-13-shared-ready.md) 的 5.118 秒来自 Qwen3-32B 和 GPU 4–7，仅作量级参考。稳态结果限于本配置，未确认吞吐增益。
