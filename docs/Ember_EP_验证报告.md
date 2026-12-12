# Ember EP 验证报告（2026-12-12）

**结论：**在 Qwen3-30B-A3B BF16、四张 H20 的 EP4 场景，Ember 的 LOAD 启动约10秒；四并发吞吐已高于本轮 SGLang、vLLM 和 SGLang + Foundry 对照。扩展到16条常驻请求后，Ember C16 达到1806 token/s，与同一时段 SGLang 的1802 token/s基本持平。

## 1. 三框架并发对照

GPU0–3；每条请求输出128 token。Ember 使用当时完整累计优化及四槽 SAVE 归档。Ready 为进程启动到 HTTP 健康检查通过；C1/C4/C16 为聚合输出 token/s。[原始记录](experiments/2026-12-12-ep-concurrency-three-frameworks.md)

| 服务配置 | 常驻请求上限 | Ready | C1 | C4 | C16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ember LOAD | 4 | **10.731 s** | 181.352 | **648.046** | 676.323 |
| SGLang 1.0.0 | 4 | 228.994 s | 185.873 | 623.170 | 551.406 |
| vLLM 0.35.0 | 每 DP 副本4，合计约16 | 62.254 s | 167.512 | 533.047 | 1085.047 |
| SGLang 容量对照 | 16 | 229.602 s | 185.516 | 620.896 | 1873.875 |
| vLLM 容量对照 | 每 DP 副本1，合计约4 | 115.771 s | 168.483 | 506.624 | 508.222 |

四槽下 Ember C4 比 SGLang 快4.0%、比 vLLM 原配置快21.6%。C16 的差距主要指向常驻容量，随后将 Ember 扩展至16槽。

## 2. 十六常驻请求最终复测

GPU0–3；同一最终代码分别 LOAD 四槽和十六槽归档，与同一时段 SGLang 十六槽复测。每条请求仍输出128 token；吞吐单位为输出 token/s。[原始记录](experiments/2026-12-12-ep-c4-c16-followup.md)

| 服务配置 | 常驻请求上限 | Ready | C1 | C4 | C16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ember 四槽 LOAD | 4 | **10.226 s** | 180.027 | **638.989** | 666.358 |
| Ember 十六槽 LOAD | 16 | **10.326 s** | 180.093 | 629.471 | **1806.378** |
| SGLang 十六槽 | 16 | 228.875 s | 185.724 | 622.991 | 1802.412 |

十六槽把 Ember C16 从本轮四槽的666提升到1806 token/s，Ready 仍约10秒。按实际活跃行选图后，十六槽 C4 与四槽仅相差1.49%；大请求突发可在一轮内完成接纳和 decode。

## 3. SGLang + Foundry 的 EP C4 对照

GPU4–7；两组均最多4条常驻请求，先做相同的四请求预热，再测四条各128 token 的 C4。Foundry 先独立 SAVE，表内只计 LOAD；四个 rank 各恢复并使用1个 decode 图。[原始记录](experiments/2026-12-12-ep-c4-ember-foundry.md)

| 服务配置 | LOAD Ready | C4 墙钟 | C4 吞吐 | Ready 显存合计 |
| --- | ---: | ---: | ---: | ---: |
| Ember | **10.528 s** | **0.746 s** | **686.195 token/s** | 75,108 MiB |
| SGLang + Foundry 0.1.0 | 37.372 s | 1.034 s | 495.045 token/s | 98,776 MiB |

Ember Ready 少26.844秒、C4吞吐高38.6%。仅用单请求预热时，Foundry 首次 C4 为212.224 token/s；上表统一预热了四个 rank 后测量。

## Ember 的关键优化

- **LOAD 启动：**SAVE 预先确定算子策略、资源布局并捕获图；LOAD 恢复已有图。tokenizer、CUDA 初始化、模型元数据准备与 CPU/GPU 权重流水重叠，InitPlan 前移准备。上述测量中 Ember 四 rank LOAD 均为零 capture。
- **EP 执行：**attention DP 让各 rank 持有请求与 KV；专家阶段汇集 token、执行本地 fused MoE，再将结果送回请求 rank。融合 prefill、精确路由、少行数专家 kernel 和设备 token relay 缩短每步执行；输入打包、页表计划复用减少图外准备，词表分片减少末层通信与显存。
- **并发调度：**按活跃请求选1/2/4行图，避免 C4 在十六槽配置下执行空行；增大 HTTP 等待队列，并在大突发时有界延长接纳窗口，使 C16 由两轮八请求变为一轮十六请求。[优化过程](experiments/2026-12-12-ep-c4-c16-followup.md)

**适用范围：**三表来自不同顺序实验，GPU编号、预热方式和归档不同，不能跨表直接计算优化增幅；每个正式服务配置主要测一次。Ember 自主管理 EP 执行与调度，图持久化后端仍使用 Foundry；普通 SGLang/vLLM 为原生启动，SGLang + Foundry 使用上游 Python 源码与稳定版原生模块组合。各组并行拓扑、专家后端和 vLLM 每副本容量不同。请求完成及 token 数已核对，跨框架逐 token 等价不作为本报告结论；这些数据反映指定配置下的端到端服务表现，不单独证明某一优化的贡献或通用排名。
