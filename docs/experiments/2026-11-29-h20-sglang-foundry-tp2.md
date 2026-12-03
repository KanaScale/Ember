# h20：SGLang TP2 Foundry SAVE/LOAD 与原生通信对照

> 北京时间 2026-11-29 10:00–10:26。承接[原生 Custom / torch symmetric memory 筛选](history.md#2026-11-29-h20-sglang-tp2-torch-symm)，这次直接测量固定版本的 Foundry 集成，而非用上游开关差额代替 LOAD 结果。

## 环境与方法

- h20 物理 GPU 4、5（H20，TP2）；预约 `r_db13f180c88248e2899c88f89a849f08`。Qwen3-32B BF16；模型配置及权重索引 SHA256 分别为 `97e295b63283935788fac5e4f8860862a56d4089538cafc93f0431f2ebe483bb`、`bed42c6c55274bc08a1f616bceb3bcb84b3f02cb6584c573bd18c6519291ecd0`。
- 隔离环境安装 `foundry-org/sglang` 固定提交 `b8eab207d843333be3a5a6739678dd59fe47e89a`、`foundry-core==0.1.0rc5`；依赖检查通过。归档源码缺失发行版标签，包元数据报告 `sglang==0.0.0.dev0`；复现应使用提交号。原生臂与 Foundry 臂共用这一环境和服务配置。
- 四次独立服务依次为原生 Custom、原生 torch symmetric memory、Foundry SAVE、服务进程完全退出后的 Foundry LOAD。固定 decode Graph batch 1–32、关闭 Graph padding 和 prefill Graph、FlashInfer attention、最多 32 个运行中请求、context 256、显存分数 0.6。仅通信模式及 Foundry 持久化参数随臂变化。配置和完整服务命令见[首轮摘要](../../experiments/results/h20-2026-11-29-sglang-foundry-tp2/screen-summary.json)。
- 每臂均在 h20 本机通过 `127.0.0.1` 完成预热、并发 1/8/32、每请求 64 token、各三轮的 SSE 计时；每轮及每请求原始数据留在 h20 `/home/kanascale/Ember/experiments/runs/tp2-foundry-b8eab-2026-11-29a/`。Windows SSH 链路不在计时边界内。`all_passed` 表示所有请求完整返回，不代表输出严格等价。

## 结果

| 并发 | 原生 Custom tok/s | 原生 Symm tok/s | SAVE tok/s | LOAD tok/s | Custom 相对 LOAD |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 78.501 | 71.346 | 71.255 | 71.211 | +10.24% |
| 8 | 551.643 | 509.012 | 507.372 | 508.526 | +8.48% |
| 32 | 1775.589 | 1664.028 | 1663.286 | 1660.488 | +6.93% |

原生 Symm 相对 LOAD 只高 **0.19% / 0.10% / 0.21%**。SAVE 与 LOAD 服务日志均确认 Foundry 激活且无回退。这个结果表明当前负载的吞吐损失主要随兼容通信路径出现，跨进程 LOAD 本身没有可分辨的额外稳态损失。

随后复用同一 archive，按 **Custom→LOAD→LOAD→Custom** 重新启动四次服务，每臂相同三轮，[交替摘要](../../experiments/results/h20-2026-11-29-sglang-foundry-tp2/abba-summary.json)如下：

| 并发 | Custom ① | LOAD ① | LOAD ② | Custom ② | 相邻配对 Custom 增幅 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 78.620 | 71.262 | 71.297 | 78.669 | +10.33% / +10.34% |
| 8 | 553.378 | 508.750 | 504.037 | 553.431 | +8.77% / +9.80% |
| 32 | 1780.688 | 1663.091 | 1665.771 | 1777.649 | +7.07% / +6.72% |

三组差异在反向顺序仍同向。首轮启动至 ready：Custom 109.05 s、Symm 39.02 s、SAVE 42.02 s、LOAD 33.02 s；Custom 包含首次内核编译，启动只各测一次，**不能据此宣称 LOAD 启动加速**。

## 通信派发与输出

单独开启 SGLang profiler，只用来确认实际派发；Custom 与 LOAD 的 16-token 单请求输出一致。[双 rank trace 计数](../../experiments/results/h20-2026-11-29-sglang-foundry-tp2/kernel-counts.json)在 Custom 中均见 `sglang::all_reduce_1shot_push_kernel<__nv_bfloat16, 2u, true>` 3096 次，在 LOAD 中均见 `two_shot_all_reduce_kernel_inplace<c10::BFloat16, 16, 2>` 2193 次。CPU trace 中两者都有 `sglang::outplace_all_reduce` 258 次，LOAD 另有 `symm_mem::two_shot_all_reduce_` 258 次。trace 次数不能拿来比较速度；未开 profiler 的上述 SSE 测量才是吞吐依据。[Profiler 摘要](../../experiments/results/h20-2026-11-29-sglang-foundry-tp2/dispatch-summary.json)记录了来源和成功状态。

所有性能请求均返回 64 token，但四臂 `all_outputs_match_reference=false`。并发 1 三轮全部一致；并发 8 的原生 Symm、SAVE、LOAD 各出现相同的两种 token 序列集合，Custom 多一种；并发 32 四臂的两种序列及 93/3 计数相同。详见[逐序列分析](../../experiments/results/h20-2026-11-29-sglang-foundry-tp2/token-analysis.json)。因此 **LOAD 没有观察到超出原生 Symm 的新序列，但严格逐请求等价仍未通过**。

另用并发 8、每臂 24 个非流式请求采集 top-5 logprob；Custom 和 LOAD 均为同样两种序列、计数 21/3，首次分歧在第 48 token，该处前两名报告相同 logprob（差 0）。[诊断摘要](../../experiments/results/h20-2026-11-29-sglang-foundry-tp2/logprob-analysis.json)仅证明这个独立诊断负载存在并列候选；它**没有复现流式吞吐测试中最早第 26 token 的分歧**，所以还不能据此解释那处差异。原始概率保留在本机被 Git 忽略的 `experiments/runs/tp2-foundry-logprob-2026-11-29b/` 以及 h20 同名目录。

## 判断与下一步

当前最具体的优化目标是恢复 Foundry LOAD 中的 SGLang Custom AllReduce：原生路径的优势已在同版本、真实 SAVE/LOAD、独立进程、实际 GPU kernel 和反向顺序复测下成立。下一步先检查持久化 Graph 的 IPC/通信句柄生命周期，尝试最小范围的重建机制，再用相同负载验收派发、输出和吞吐；不因此预先扩建 Ember 核心。并发 8 输出的严格等价单列为未完成项，需在**相同流式请求和调度形状**下记录第 26 token logits 与实际 batch 形状。

实验结束后新鲜监测确认 GPU 4/5 无进程，北京时间 10:26:26 取消预约并归还剩余时段。
