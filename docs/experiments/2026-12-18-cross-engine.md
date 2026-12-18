# P73 后的五组引擎对照

2026-12-18 · [交互曲线](../figures/2026-12-18-cross-engine.html) · [计时、配置与 GPU 回执](../../experiments/results/cross-engine-20261218/summary.json) · [调度和 Foundry 验证](../../experiments/cross_engine.py)

**Ember 的启动时间最短，稳态和整批吞吐最高。** 相对另外四组，Ready 耗时缩短 86.1%–89.9%，稳态吞吐高 4.4%–10.5%。Ready 显存低约 13 GiB/卡，长请求峰值高 367–653 MiB/卡。

## 新进程与稳态

| 引擎 | Ready 秒 | 首 token 秒 | 首条完成秒 | 稳态 token/s | 整批 token/s | 进程到长请求全部完成秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ember LOAD | 4.861 | 4.928 | 5.179 | 1,898.9 | 1,892.8 | 74.718 |
| vLLM | 48.351 | 48.380 | 48.628 | 1,780.7 | 1,770.8 | 122.950 |
| SGLang | 48.213 | 48.291 | 48.525 | 1,818.4 | 1,644.2 | 128.699 |
| vLLM + Foundry LOAD | 39.653 | 45.540 | 45.812 | 1,718.4 | 1,712.3 | 122.746 |
| SGLang + Foundry LOAD | 34.927 | 36.016 | 36.269 | 1,800.8 | 1,554.6 | 120.934 |

前 3 列均从创建进程前起计。首条生成 32 token，整批只计算 128 条长请求。vLLM + Foundry 在 Ready 后又过了 5.887 秒才返回首 token，这段时间日志显示各 rank 加载 AOT 编译产物。Ember 在进程启动后第 60 秒累计输出 73,768 个 token，第二名 SGLang + Foundry 输出 25,230 个，均含预热。

## 显存

| 引擎 | Ready MiB/卡 | 请求峰值 MiB/卡 | KV 容量 token |
| --- | ---: | ---: | ---: |
| Ember | 18,151.69 | 32,563.69 | 230,400 |
| vLLM | 31,775.69 | 31,953.69 | 208,896 |
| SGLang | 31,830.50 | 31,910.50 | 196,608 |
| vLLM + Foundry | 32,059.75 | 32,125.75 | 195,152 |
| SGLang + Foundry | 31,916.50 | 32,196.50 | 163,840 |

Ember 开始时每卡只映射 1 组 KV，最高达到 450 组。每组 32 MiB，增加的 449 组正好是 14,368 MiB。每个 token 在本配置下占 64 KiB/卡，因此 450 组对应 230,400 个物理槽位，包含保留页。本轮显示了弹性映射在启动时的节省，以及同预算下可分给 KV 的容量。若目标是比较服务相同 KV 容量所需的显存，应另测固定 KV 槽位的对照。

## 控制条件与复核

- H20 4–7，CPU 90–179，同一台服务器顺序运行。同一 Qwen3-32B、17 片 BF16 权重驻留主机页缓存，每组独立进程、TP4、4,096 上下文、64 并发、2,048 分块预填充、单卡 32 GiB 实际请求上限。直接异步引擎输入文本，贪心、忽略 EOS。原生框架在线构图，持久化组走 LOAD。
- [共用请求和计时](../../experiments/startup_fairness.py)采用服务器单调时钟。1 + 4 条 32-token 预热后，闭环提交 128 条 1,024-token 请求。以第 32,768 到第 98,304 个输出 token 的时间差计算中间 65,536 token 的速率。显存由 NVML 采样，取 Ready 前最后一个样本以及长请求窗口内最满卡的峰值，包含相同的 514.81 MiB 空卡读数。
- Ember 使用 [P73 后的累计路径](../../experiments/feature_validation.py)，`archive-p17a`、32,008 MiB 规划预算、执行映像、AOT、权重传输重叠、融合归一化与弹性 KV。四个 rank 均零捕获、零抢占。各组稳态客户端平均在途约 64，每条长请求有 1,024 个独立出词时刻。外部日志未发现抢占或回撤告警。128 条长请求的 131,072 个 token 在五组间全部一致。vLLM + Foundry 首条短请求第 16 个 token 为 `graph`，另四组为 `Graph`，与两次 SAVE 的 5 条探针均一致。其余输出完全匹配。
- 原生组在实验前以 GitHub 正式发布和 PyPI 双重核实 [vLLM 0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) 和 [SGLang 1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0)，分别用独立环境。vLLM 使用 0.315 显存比例。SGLang 两组静态比例为 0.31。SGLang + Foundry 为上游 `3e966530` 与已验证原生模块，使用 `archive-c2`，关闭 prefill 图、定制归约与 FlashInfer 自动调优，启用对称内存。四个 rank 各加载 7 张 decode 图。
- vLLM + Foundry 采用 `eed7819` 和已安装的 `FOUNDRY_LOAD_ALLOW_COMPILE=1` 补丁、Foundry `pr_exact_20261118`、Torch 2.11.0、0.305 显存比例。按 TP 配方选 FlashAttention 和对称内存，关闭定制归约、归约归一化融合与前缀缓存，FULL_DECODE_ONLY 捕获 1/2/4/8/16/32/64。LOAD 跳过容量探测，四个 rank 各载入 7 张图，正式归档前后哈希一致。

## 复现与异常

服务器工作区 `/home/kanascale/Ember`，commit `7d4aca8` 叠加未提交成果。原始记录保存在 `experiments/runs/cross-engine-20261218/` 和 `experiments/runs/service-20261217/native-p19aextcross-bench/`。各组前后核对源码、依赖及归档，按组保存命令、时钟、逐 token 输出、显存曲线及清理回执。13 次临时分配全部释放。vLLM + Foundry 新建归档，容量探测和正式 SAVE 分别耗时 87.889 / 48.962 秒至 Ready，含 5 条短请求和进程退出的墙钟为 95.729 / 56.707 秒，峰值 32,267.75 / 32,041.75 MiB/卡。Ember 与 SGLang + Foundry 复用归档。所有 SAVE 均单列。

预检阶段修正了 Ember 运行名和调度器的 Python 环境。首轮 vLLM + Foundry 两次 SAVE 分用了不同 TOML 路径，配置哈希不同，正式捕获内触发 Inductor 常量折叠的同步操作而失败。保留 `vf-profile` 和 `vf-save`。正式组固定配置路径，两次 SAVE 共享编译缓存，只把容量种子传入新的归档目录。首轮 0.315 探测峰值 33,149.75 MiB，正式组改为 0.305。首轮不计入对照。

**范围**　每组一次，结果对应权重缓存已热的新进程引擎。各组保留自身的 KV 分配、算子、图桶和运行时策略，Foundry 组使用匹配的集成代码和依赖。组间差异包含软件栈和功能配置影响，不能独立归因于 Foundry 或外推到其他模型。外部引擎缺少同口径的内部抢占计数。显存为采样峰值。
