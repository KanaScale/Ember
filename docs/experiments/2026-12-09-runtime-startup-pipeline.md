# 非 fused LOAD 启动流水线候选

## 假设与目标

Qwen3-32B TP4 非 fused FlashInfer、context4096 的既有 LOAD：Popen→Ready 21.257 s；rank0 模块装载 0.096 s、七个 decode 图的 warmup 3.356 s，图构建 0.353 s 被 warmup 覆盖。原始数据在 h20 `experiments/runs/fixed-memory-matrix-20261209/b32/long_c64/ember/load-evidence/startup.json`。目标是在同一模型、配置、Runtime v4 下，把 warmup 的真实分配事件移至 SAVE，并在 LOAD 重放；CPU 权重预取与资源准备重叠，最终图构建完成后才提交权重 H2D，避免与 CUDA Driver 密集的图构建争用。主要验收指标为 Popen→Ready，其次是 LOAD 输出、零 capture、实际显存和稳态吞吐。

## 实现与当前检查

- `EMBER_NONFUSED_INIT_PLAN=1` 仅为待验候选启用 BF16 TP4 非 fused FlashInfer InitPlan；使用独立的 `bf16-paged-tp` 合同身份和新 SAVE 归档。现有 fused 合同保持原身份；未设置环境变量时沿用已验收的普通路径。
- `GraphManager` 复用已提前启动的 CPU 权重生产者：SAVE 先填权重再记录初始化；LOAD 先重放初始化、重置状态及交接最终图，再消费权重 H2D。两种情况均只创建一条权重流水线。图计算和 Runtime v4 二进制未改。
- 服务器 `main` HEAD `a91a1bcc1e9aa0faf6fa2219751ad70a3dec4e03`，原工作区已有未提交成果，本轮仅叠加上述 Runtime/worker 与两个测试文件的增量。相关 24 项 `unittest`、语法编译及指定文件 `git diff --check` 通过。**状态：固定配置 GPU 验收通过，有 LOAD 启动收益，仍为显式候选。**

## GPU 验收结果

2026-12-09 北京时间 22:45–22:50，GPU 4–7、Qwen3-32B BF16 TP4、B64/context4096、FlashInfer、LOAD物理预算32008MiB与全部既有执行优化；仅切换 `EMBER_NONFUSED_INIT_PLAN`。服务器同一源码工作区顺序运行基线 SAVE/LOAD、候选 SAVE/LOAD，各一次。计时为 h20 单调时钟 Popen→模型 Ready；请求期为同一四条重复文本、每条32输出 token，首次单请求后清 KV 再计时。原始证据在 h20 `experiments/runs/runtime-startup-pipeline-20261209/`，`identity.json` 记录 commit、dirty diff 和 Runtime/源码哈希，`command.json` 记录每组环境与参数；两组归档均为新 SAVE。

| LOAD 指标 | 基线 | InitPlan 候选 |
| --- | ---: | ---: |
| Popen→Ready | 21.258 s | 20.252 s |
| rank0 decode warmup | 3.364 s | 0 forward |
| rank0 graph build | 0.405 s | 0.174 s |
| rank0 weight pipeline 总时长 | 5.560 s | 7.240 s |
| 四请求吞吐 | 310.442 | 314.585 token/s |
| Ready 后 NVML | 17655 | 17693 MiB/卡 |
| 请求后 NVML | 17761 | 17821 MiB/卡 |

LOAD 启动少 **1.006 s（4.73%）**。候选移除了 decode 前向，但权重流水线落在图交接之后，rank0权重数据就绪相对 worker 启动从11.554推迟至13.131 s；最终 prefill ready 从15.993提前至14.911 s。两组 SAVE/LOAD 四次模型执行的首次输出和正式4×32输出全部逐 token 一致；每rank七个图检查通过，两次 LOAD 均零 capture，候选四rank均零 warmup forward。24项相关 CPU 检查通过。第一次 claim 后监控仍显示刚退出的进程，脚本安全停止并释放；确认 GPU 实际空闲后复用已完成的基线 SAVE，第二次 claim 完成余下三组，最终 claim 释放且 GPU 4–7 无本任务进程。未更改既有预约。

适用范围：这是一个配置、每组一次的固定请求结果；+1.33% 请求吞吐只作观测，不判定稳态收益。NVML是 Ready 与请求后采样，不是请求期峰值。候选目前仍由实验环境变量启用，尚未推广到所有非 fused 后端；更长请求、首次 prefill 尾延迟、完整 logits 与更多后端未验收。
