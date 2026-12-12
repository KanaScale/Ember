# EP 设备 token 接力与通信缓冲区试验（2026-12-11）

目标：在已验收的 fused prefill、EP attention DP 与启动优化上继续提高 Qwen3-30B-A3B BF16 吞吐。h20 H20 GPU4–7，TP1×EP4，四条短提示各生成128 token；服务器本机计时，吞吐为512输出 token 除以四请求首发至末次完成的墙钟。两次 relay 对照仅切换 `--ep-decode-relay`，共用原 SAVE 归档；每次各组一次 LOAD，四 rank 零 capture、五条输出逐 token 一致，Ready/请求峰值显存均为19,265/19,779 MiB 每卡。

| 对照 | Relay 关闭 | Relay 开启 | 增幅 | LOAD Ready 关闭/开启 |
| --- | ---: | ---: | ---: | ---: |
| 第一次 | 357.430 | 364.021 token/s | +1.84% | 10.524/10.324 s |
| 第二次 | 346.564 | 359.180 token/s | +3.64% | 11.033/10.534 s |

EP 请求继续固定归属 rank。coordinator 在 GPU 完成前把新 token 表示成设备槽位引用，worker 将图输出写入双缓冲槽位；下一轮在同 rank 从设备槽位直接填入图输入，CUDA 完成围栏后才合并各 rank 的 host token 并发布 EOS/结果。空闲 rank 仍参加原有通信序列。该 relay 仅改变运行时调度，不改变持久化图的执行形状和归档身份；保留为显式 `--ep-decode-relay`，与 `--ep-attention-dp` 联用。相关 CPU 38 项通过。

完整 fused attention-DP 图节点时间线中，四 GPU 汇总的 multimem AllReduce 占 kernel 时间29.3%，MoE 两个 GEMM 占32.6%，确定性 unpermute 占4.5%，AllGather 占3.6%。因此 relay 已减少主机等待，但距离此前同机 SGLang 621.068、vLLM 533.132 token/s 仍明显不足。下一项需要改变每层专家通信与 kernel 链本身；仅优化调度无法追平。

通信缓冲区借用候选省去 EP gather/reduce 后 clone，使用新 SAVE 归档。两次配对吞吐为354.118→362.442（+2.35%）和357.757→359.621（+0.52%）token/s，输出一致、请求峰值不变；收益落入本轮波动，生产增量已撤回。单卡 CuTe 探针中原子 fused finalize 0.261 对确定性 0.240 ms，数值不逐位相同；数种 tile 在 CUDA Graph replay 下默认战术最快，均未接入。

证据：数据盘 `experiments/runs/ep-decode-relay-ab-20261211/`、`ep-decode-relay-repeat-20261211/`、`ep-borrow-collectives-20261211/`、`ep-borrow-qualified-20261211/` 记录命令、环境、归档/源码/Runtime 身份、服务器计时、输出和 NVML。诊断时间线在 `ep-attention-dp-fused-profile-20261211/`；探针入口为 `experiments/runtime_ep_finalize_probe.py`。GPU4–7 本任务进程已清空，原 reserve 保留。

适用范围：仅本模型、H20 EP4、四并发短提示；跨框架数值引用此前各自版本和配置，并非本轮重新同步测量。relay 两次 A/B 都为正，但不足以证明跨负载稳定性或吞吐追平；微探针只用于淘汰候选。借用试验归档属于已撤回的代码候选，不用于当前 Ember 性能配置。
