# SAVE 打包 rank-local 权重：三组启动对照

在已验证的 decode＋prefill InitPlan 上，假设 LOAD 重复解析原始 safetensors 并执行 TP 切分拖慢权重就绪。候选在 SAVE 完成图 capture 后，为每个 rank 写出连续的本地权重与映射清单；LOAD 直接 mmap 该文件，继续使用原两槽 pinned host→GPU 流水。`EMBER_PACKED_WEIGHTS=1` 显式开启，基线仅关闭这一项。Qwen3-32B BF16 TP4/B64/context4096、GPU0–3、LOAD物理预算32008MiB；两组各一次新 SAVE/LOAD，SGLang 1.0.0 一次独立启动。h20 同机单调时钟计 Popen→Ready，请求32 token；完整命令、源码/Runtime SHA、dirty diff、归档、日志与原始结果在 `experiments/runs/runtime-rank-packed-three-way-20261210/`。

| 指标 | Ember 优化前 | Ember 优化后 | SGLang 1.0.0 |
| --- | ---: | ---: | ---: |
| Popen→Ready | 18.873 s | 18.463 s | 235.873 s |
| 首次单请求32 token | 0.644 s | 0.628 s | 0.281 s |
| Ready＋首次请求 | 19.517 s | 19.091 s | 236.155 s |
| 四请求32 token 吞吐 | 313.968 | 309.134 | 223.708 token/s |
| Ready 后 NVML | 17653 | 17653 | 31626–31866 MiB/卡 |
| 请求后 NVML / 请求期峰值 | 17813 / 未采样 | 17813 / 未采样 | 31646–31886 MiB/卡 |

Ember LOAD 完整启动少 **0.410 s（2.17%）**；rank0 权重就绪提前0.350 s，host准备累计4.735→3.908 s，权重流水线总时长7.152→7.042 s。SAVE Popen→Ready 25.160→40.478 s，其中 rank0 打包15.052 s；每rank产物16,382,076,928 B，四rank合计约61.03 GiB。两组各717个H2D chunk、128MiB pinned host staging/rank，显存不变。首次及正式四请求的三组输出 token ID 全部相同，Ember 四rank七图、两次 LOAD 零 capture；23项相关CPU检查通过。保留为显式候选，暂不默认启用。

SGLang 使用独立 `/data/nvme2/kanascale/envs/sglang-upstream-1.0.0`：torch2.14.1、sglang-kernel0.4.11、flashinfer-python0.7.4、transformers5.19.0、triton3.8.0；参数沿用已验证的32GiB C64配置，另关闭 radix cache，精确 argv 在 `sglang-retry/command.json`。其 Ready 包含42个 prefill 图形状的首次捕获，Ember 是持久化归档 LOAD。SGLang 首次测量已完成请求，但采样器将整数 GPU 编号误用为字符串索引，未写出汇总；修正后只重跑 SGLang，失败日志保留在 `sglang/`。实验后本任务无GPU进程，原预约 `r_5f0b304513544594b01e8b2e44daaef7` 保留。

2026-12-10 用户决定该方案仅保留为 opt-in。已按精确路径删除候选归档四rank的 `rank-weights.bin` 和 `rank-weights.json`，合计65,528,307,712 B；图归档、命令、日志、结果与清理清单保留在原 run，归档目录现约372 MiB。该候选归档若需再次开启 `EMBER_PACKED_WEIGHTS=1`，须重新 SAVE 生成权重产物。

适用范围：每组一次，0.410 s 启动差异尚未证明跨运行稳定；SGLang 经一次失败尝试后补跑，缓存状态可能不同。SGLang 使用 HTTP SSE 并包含本次图 capture，Ember 使用进程内 generate_many 与已保存图，所以请求吞吐和启动数字只展示各自这套配置的观测值，不作等显存、等服务接口或通用框架性能排名。Ember 请求期只记录 Ready/请求后显存，未采集连续峰值。
