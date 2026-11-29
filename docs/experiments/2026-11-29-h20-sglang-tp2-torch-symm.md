# h20：SGLang TP2 Custom 与 torch symmetric memory 原生对照

> 北京时间 2026-11-29 00:00–00:10。本轮承接[Custom 对强制 NCCL 的筛选](2026-11-28-h20-sglang-tp2-custom-ar.md)，检查 Foundry 集成可使用的 torch symmetric memory 替代路径是否追平 Custom。这里仍是**原生 SGLang**，没有加载 Foundry。

后续已完成[固定版本的真实 Foundry SAVE/LOAD 对照](2026-11-29-h20-sglang-foundry-tp2.md)；下文“下一步”保留为本轮结束时的判断。

## 配置与计时

沿用 h20 物理 GPU 6、7、Qwen3-32B BF16、SGLang 0.5.23、TP2、64-token 贪心固定长度请求、并发 1/8/32 各三轮、同机 `127.0.0.1` SSE 客户端及前轮相同的 Graph/KV/attention 配置。四次独立服务按 **Custom→torch symmetric memory→torch symmetric memory→Custom** 启动；基线只额外传 `--disable-custom-all-reduce --enable-torch-symm-mem`。服务命令和每臂中位数见[四臂摘要](../../experiments/results/h20-2026-11-29-sglang-tp2-custom-vs-symm/screen-summary.json)。性能客户端和服务都运行在 h20；原始每请求 token 与时间保留在 h20 `/home/kanascale/Ember/experiments/runs/tp2-custom-vs-symm-2026-11-29/`，实验结束后下载至本机被 Git 忽略的同名 `experiments/runs/` 目录。

| 并发 | Custom ① tok/s | Symm ① tok/s | Symm ② tok/s | Custom ② tok/s | 相邻配对 Custom 增幅 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 78.969 | 71.709 | 71.642 | 78.911 | +10.13% / +10.15% |
| 8 | 550.915 | 510.064 | 506.972 | 554.034 | +8.01% / +9.28% |
| 32 | 1784.064 | 1665.549 | 1668.637 | 1780.111 | +7.12% / +6.68% |

所有配对的吞吐差异同向，两次同模式重启的差异小于配对差异。服务端 e2e 中位数也同向：并发 1 的 Custom 为 0.809–0.810 s，Symm 为 0.891–0.892 s；并发 8 为 0.915–0.920 s 对 0.997–1.002 s；并发 32 为 1.128–1.131 s 对 1.209–1.211 s。TTFT 在并发 8 并非每个相邻配对都由 Custom 占优，不能把吞吐结论外推为每个请求阶段都更快。这里只有一个模型、短上下文、一个时间段与三轮重复；百分比不应作为普遍常数。

## 派发与输出核验

性能实验之后，在同一预约内沿用两种服务命令，用 SGLang profiler 分别捕获一个 16-token 请求。两种模式该请求的完整输出相同；两个 TP rank 的 GPU trace 均显示实际通信内核已切换：

| 模式 | GPU kernel | TP0 次数 | TP1 次数 |
| --- | --- | ---: | ---: |
| Custom | `sglang::all_reduce_1shot_push_kernel<__nv_bfloat16, 2u, true>` | 2709 | 2709 |
| torch symmetric memory | `two_shot_all_reduce_kernel_inplace<c10::BFloat16, 16, 2>` | 3096 | 3096 |

[Profiler 摘要](../../experiments/results/h20-2026-11-29-sglang-tp2-custom-vs-symm/dispatch-summary.json)和[内核计数](../../experiments/results/h20-2026-11-29-sglang-tp2-custom-vs-symm/kernel-counts.json)保留来源；原始压缩 trace 在 h20 `/home/kanascale/Ember/experiments/runs/tp2-custom-vs-symm-dispatch-2026-11-29/` 及本机被 Git 忽略的 `experiments/runs/` 中。Profiler 次数不可用于两种模式的性能比较；上表吞吐来自未开启 profiler 的四臂计时。

四臂所有请求都完成 64 token，但 `all_outputs_match_reference=false`，没有通过严格逐请求 token 等价。并发 1 全部一致；并发 32 的两种输出在四臂均为每臂 93/3。并发 8 的两次 Custom 各有三种输出，计数同为 14/6/4；两次 Symm 各只有其中两种，计数分别为 21/3 和 14/10。它们最早在第 26 个 token 分歧。这个模式与前轮 NCCL 对照一致地提示：在当前提示词、并发与 Graph 调度下，精确输出会受执行路径影响；尚无分歧位置 logits，不能直接认定是可接受数值差异或实现缺陷。性能比较只使用完整固定长度请求，正确性验收保持未通过。

## 研究判断与下一步

原生 Custom 对 **实际派发的 torch symmetric memory** 在该负载中有可重复的约 6.7%–10.2% 输出吞吐优势。这比 Custom 对强制 NCCL 的差额更接近 Foundry 集成需要面对的兼容配置，但**仍不是已测得的 Foundry LOAD 损失**：还没有运行 Foundry 的 SAVE→进程退出→LOAD，也没有核对 Foundry 运行时是否在相同 batch/Graph 下实际选择同一 Symm kernel。

下一步先在固定 Foundry/SGLang 版本中建立同配置原生 Graph、SAVE、独立进程 LOAD 的正确性和同机性能对照，分别报告启动、稳态吞吐、TTFT、输出分歧和实际通信派发。若差异成立，优先在现有集成中尝试最小的 IPC/通信资源重建；只有多个问题反复指向同一生命周期缺口，才考虑把相关机制扩展到 Ember 核心。另需针对第 26 个 token 的分歧采集 logits 与实际 batch 形状，再下功能正确性结论。

预约 `r_f194036250cd43deb7b24ec18fdb08a1` 原计划北京时间 00:00–01:00；四臂与 profiler 均退出、GPU 6/7 新鲜监测为空后，于 00:10:15 取消剩余时段。GitHub HTTPS 在 h20 一度超时，实验脚本通过校验过前置提交和目标提交的增量 Git bundle 快进到仓库 `112e5d9`；没有用未经版本核对的脚本或 Windows SSH 转发时间替代服务器实验。
