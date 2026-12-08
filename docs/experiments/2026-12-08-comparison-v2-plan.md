# 下一轮框架性能对照方案

状态：**方案已准备，尚未执行；新增采集能力待实现。** 保留[原七场景计划](2026-12-07-three-way-metrics-plan.md)和[原始结果](2026-12-08-three-way-metrics-results.md)，不改写历史数据。本轮先固定 Qwen3-32B BF16 / H20 GPU4–7 / TP4 / context 4096，每个实验单元一次；先补测量与对照，再扩场景。

## 判断：原实验回答了什么，还缺什么

原实验已经证明固定配置下的启动、显存和整批服务差异，也暴露了短请求和热缓存 decode 的弱项。下一轮应回答三个问题：**相对正常优化的 SGLang，当前 Ember 快在哪里；收益来自执行还是排队/发布；在持续请求和同等资源下，优势能否保持。**

| 原方案中的具体问题 | 下一轮处理 |
|---|---|
| 普通 SG 也设置了 `--disable-custom-all-reduce`、`--enforce-disable-flashinfer-allreduce-fusion`，并固定 prefill graph disabled、chunk 128 | 保留持久化兼容配置对照，增加不受 Foundry 兼容要求约束的原生 SG；核实可用优化后冻结配置 |
| C64 的约 28 倍首末 token 跨度差集中于首→次 token 等待 | 单列首→次间隔、后续间隔和服务端调度时间线；不以整批输出吞吐推导 kernel 倍率 |
| 七场景是 decode 优化前版本，后来只重测短请求/热 C16 | 用同一个最新 Ember 工作区版本重测，完整报告有利和不利场景 |
| “warm shared prefix”先跑相同 16 条完整 prompt，再原样重放 | 保留并标注“完整 prompt 热重放”，新增“公共前缀热、后缀未见” |
| 32–128 token 输出容易让 TTFT、首段等待主导整批结果 | 加入 512 token 长输出，检验持续 decode 和 64-token 前瞻之外的停顿 |
| 所有请求在 barrier 后集中释放 | 增加固定到达轨迹，测排队、尾延迟与满足 SLO 的吞吐 |
| Ember 24 GiB 预算与 SG 0.6 静态比例不同 | 区分实际用量、预留容量和同显存预算下的服务能力 |

依据：[C64 原始流复核](2026-12-08-c64-stream-review.md)、[当前 KV 前瞻结果](2026-12-08-kv-lookahead.md)，以及 [runner](../../experiments/three_way_metrics.py) 的 `command/request/prepare/run_one`。旧客户端已在 h20 loopback 计时；需要补的是服务端内部时间戳，不是把 Windows 计时搬到服务器。

## 1. 对照组与配置公平性

| 组 | 设置 | 回答的问题 |
|---|---|---|
| N：原生 SG | 同一冻结 SG 源码，启用其已验证、适合本负载的正常优化；不强加 Foundry 专属兼容限制 | Ember 相对现有框架正常服务能力的差距 |
| C：兼容配置的原生 SG | 与 F 相同执行/调度参数，仅关闭持久化并去掉 Foundry runtime | 分离兼容配置影响与持久化影响 |
| F：SG + Foundry | 原始 Foundry wheel，合格 SAVE 后 LOAD；使用其实际支持的优化 | 原生 co-design 相对现有持久化集成的净收益 |
| E：Ember | 最新合格累计优化，包括 TC decode、准备融合、紧凑上传、页表 RPC、KV 前瞻；SAVE/LOAD 合同匹配 | 当前完整系统效果 |

主表比较 E/N、E/F；C/F 是持久化对照，N/C 显示配置带来的差异。N 与 C 完全相同时合并该组。C、F 的差异仍包括 runtime 集成开销，不能单凭这两组归因某个底层机制。

执行前在冻结源码及实际 `--help` 中核实：prefill/decode 交错策略、chunk/token budget、通信实现与融合、graph 覆盖、attention 后端。原日志没有充分记录 mixed-chunk 生效状态，不凭选项名称推断。重点检查 N 能否避免 C64 中的 decode 饥饿；F 若也支持该能力，应一起启用，C 跟随 F。若某优化被持久化限制，记录具体失败/不支持证据。

配置选择只做小规模资格预检：用与正式 prompt 不同的 mixed/C64 fixture，比较冻结版本的推荐配置与原兼容配置；只有发现明确瓶颈才增加一个针对候选。按预先选定的服务 SLO 和吞吐选择，所有正式场景使用同一配置，不逐场景挑最有利参数。SG 两组共享相同源码、依赖和模型；不为追新自动升级。SG 的 chunk 大小、通信实现和图策略允许与 Ember 不同，记录实际执行 batch/token 分布。

共同约束：同模型/tokenizer/权重、BF16 权重与 KV、TP4、page 16、context 4096、max running 64、相同请求文本和到达轨迹、greedy 固定长度、相同 stream interval。逻辑 KV 上限沿用 262144 token，记录实际物理容量；相同的上限不代表相同的可用容量。保留每组 resolved args、实际后端、图命中、prefix 命中与抢占计数。

## 2. 分阶段执行，先拿最有解释力的数据

### P0：更新七场景，并纠正基线

复用原 fixture，七场景不改输入输出长度。先做 `mixed_c16`、`long_prefill_c64`，再做短请求、warm C16，最后补 balanced、cold shared、long context。四组各一次，共最多 **28 个正式波次**；每场景新进程，按场景轮换组顺序。两种持久化组各准备一次匹配归档，资格检查另计。

| 场景 | 输入 / 输出 token | 并发 | 核心观察 |
|---|---:|---:|---|
| short_decode | 128 / 128 | 1 | TTFT 优势是否掩盖持续 decode 差距 |
| balanced_c16 | 512 / 128 | 16 | 原异常波动场景、全段尾延迟 |
| long_prefill_c64 | 2048 / 32 | 64 | prefill 进度、首→次等待、decode 饥饿 |
| shared_prefix_c16_cold | 2048 / 64 | 16 | 波次内共享/COW、冷缓存入场 |
| shared_prefix_c16_warm | 2048 / 64 | 16 | **相同完整 prompt 热重放**、共同停顿 |
| mixed_c16 | 128/512/1024/2048 各四条 / 64 | 16 | 短请求是否被长 prefill 阻塞 |
| long_context_c4 | 3072 / 128 | 4 | 较长 KV 下 attention 与 decode 延迟 |

### P1：三个新增负载，补上现有盲区

使用 N/F/E，每组一次，共 **9 个正式波次**；先不扩第二模型或 TP 规模。

| 新场景 | 明确配置 | 判定重点 |
|---|---|---|
| long_decode_c1 | 无长公共前缀，128 输入 / 512 输出，C1，冷 prompt | 持续 decode 是否仍慢；逐 token 曲线及 KV 扩容尖峰 |
| long_decode_c16 | 16 条不同 prompt，128 / 512，C16，冷 prompt | 更长输出下共同停顿、动态 batch 与尾部缩批 |
| prefix_only_warm_c16 | 2048 / 64，C16；固定 1536-token 公共前缀，512-token 不同后缀 | 真实公共前缀复用，区分整条输入命中与部分命中 |

新增 prefix 场景先用另一组后缀预热，再测从未出现的后缀；按 token ID 验证公共前缀边界、后缀不同以及实际 cache hit。所有场景在 canary 后开始；canary 与正式输入不共享有效缓存页，保留实际命中统计。避免查询会触发 trim/清前缀的诊断接口。

### P2：持续到达下的吞吐与延迟

使用 N/F/E，输入长度按 128/512/1024/2048 各 25%，输出 128，prompt 后缀唯一；seed=20261208。所有组复用同一份泊松到达轨迹，不等待前一个请求结束，也不按客户端并发上限推迟计划到达。服务端仍最多运行 64 条，额外请求的排队或拒绝必须计入。

先用独立短预检估计 N 的饱和请求率 `lambda_ref`，随后固定 **0.5/0.8/1.1 × lambda_ref** 三档给所有组，每档一次，共 **9 个测量单元**。每档新进程，30 秒同负载预热后，固定 120 秒到达窗口，再最多排空 120 秒。测量请求按计划到达时刻属于哪个窗口归档；报告开始/结束 backlog、超时、拒绝和未完成数。若 1.1 档仍未覆盖共同拐点，只补一个更高负载点。

预注册示例服务门槛：每请求 TTFT ≤ 2 秒且 TPOT ≤ 30 ms，同时报告最大 ITL ≤ 100 ms 的严格流畅率。这些是本轮比较阈值；另附 TTFT 0.5/1/2 秒 × TPOT 15/30/50 ms 的离线敏感性表，不用重跑。goodput 为“同时满足 TTFT/TPOT 门槛的测量请求数 / 120 秒”；另报成功率、输出 token/s、请求端到端 P95/P99。只有 backlog 没有持续增长时，才称该档为可持续吞吐。

记录每条请求的计划到达与实际发出时刻，用户体验延迟从计划到达起算，网络/服务诊断另从实际发出起算；暴露客户端迟发，避免以客户端阻塞掩盖过载。测量窗内输出 token/s 与固定请求集合的总 token / 完整排空耗时分列，不能混用分母。

## 3. 统一计时：保留用户体验，增加内部归因

全部由 **h20 同机**采集单调时钟；HTTP 路径与正式服务相同。为每条请求分配跨客户端/HTTP/engine/worker 一致的 request ID，token 或 step 也带关联 ID。服务端使用同一主机的 `monotonic_ns`，记录进程身份并验证时钟口径一致。

| 时间点 | 定义 |
|---|---|
| t0 / ts | 计划到达 / 实际开始发请求；同步波次另保留 barrier 释放时刻 |
| tr | HTTP 应用层收到完整请求体；不是网卡收包时刻 |
| tq | tokenize 完成并进入 engine 队列 |
| tf | 首次获得执行机会/首个 prefill 被提交 |
| tk[i] | 第 i 个 token 结果在服务端可用，位于发布队列之前 |
| tw[i] | 对应 SSE write/flush 完成，异步服务记录实际可观察到的发送边界 |
| tc[i] | 客户端解析对应 SSE 的时刻及新增 token 数 |

主指标 TTFT=`tc[1]-ts`，持续到达另报 `tc[1]-t0`；服务端首 token 延迟=`tk[1]-tr`。分解 ingress、tokenize、排队、首结果产生、发布队列和客户端接收阶段。`tw-tk`、`tc-tw` 用于定位 SSE/HTTP，但 write/flush 不是对端收到的证明；异步 hook 不能伪装成 socket flush。

逐 token 同时保存 `tk` 和 `tc`。客户端首→次 token 间隔单列；全段 ITL 的均值/P50/P95/P99/max 为主，第 2 token 之后的间隔为辅助，不能删掉最长等待再宣称尾延迟优秀。TPOT 是每请求首末跨度除以 N−1，单独报告其请求分布；ITL 是 token 间隔分布，两者不混称。C1/C16 的 TTFT 样本少，列逐请求值，不把小样本 P99 描述为稳定尾部估计。

服务端时间戳只写内存缓冲，测量后落盘，不逐 token 打日志或同步 GPU。重型 GPU 诊断另外运行：只选 C64/mixed 的异常窗口和一个长 decode 稳定窗口，用 CUDA events/trace 对齐 GPU 执行、CPU 调度/RPC、结果回收、HTTP 发布；核对 prefill/decode 并发、batch、图命中、GEMM/attention/通信。重叠阶段不可直接求和成端到端耗时，四 rank 也不可求和。正式性能表使用关闭诊断的波次，并用一组轻量 A/B 估计时间戳采集开销。

启动保留两条边界：进程创建前→health Ready，及进程创建前→首个 canary 成功完成。记录轮询分辨率、模型加载/图恢复阶段、首次请求是否额外 JIT；不把可服务前的工作藏到计时之外。N/C 为 native 启动，F/E 为 LOAD；SAVE 墙钟、临时显存、归档大小单列。明确磁盘/page cache 状态，默认温文件缓存，不在共享机器上全局 drop caches。

## 4. 显存与 co-design 贡献怎样判断

第一张表报告各组真实配置下：Ready、canary 后、请求期采样峰值、请求结束后占用，每 rank 分列及最大卡；同时列逻辑 KV、物理 KV 容量/已提交、实际活跃/缓存 token、图/工作区预算、抢占和重算。采样间隔统一，补引擎分配高水位。把物理策略与容量一起展示，避免用“少预留 KV”直接证明效率优势。

如果要得出“同等显存下能力更强”的结论，再做一个同预算补充：以每卡总服务显存 24 GiB 为初始目标；不能全部完成则提高到共同可行值并提前冻结。调整各引擎容量参数，使实测峰值满足共同预算；max running/context 保持。选持续 mixed 高负载一档，各组一次，报告有效容量、goodput 和抢占。未达预算的组标为不合格，不暗中改请求轨迹。

机制归因只在主表发现值得解释的差异后做：优先 mixed/C64，E 在全部累计优化基础上关闭一个已有调度/流水能力，其他保持；涉及图合同时另做匹配 SAVE。每个消融一次，报告吞吐、ITL、实际 prefill/decode 重叠时间；不能把多个历史增量百分比相加，也不能将 E/F 的全部差距都归给 overlap。未证明实际 GPU 同时执行时，应写成调度或主机等待收益。

## 5. 执行入口与待补工具

当前 [runner](../../experiments/three_way_metrics.py) 仅支持原三组/七场景、同步波次和客户端计时；参数多处写死。**不能直接执行它就声称完成以上新方案。** 按以下顺序补齐同一套 harness，不另建互不兼容的计时口径：

1. 参数化 arm/实际服务参数、场景、组轮换顺序，默认每组一次；新增 N 并记录 resolved args。归档与参数身份绑定，不能跨不同合同复用。
2. 统一 request ID、时间戳 schema、服务端轻量 hook 和原始事件；保留失败/拒绝记录，不在第一条失败处丢掉整波次证据。
3. 生成三个 P1 fixture，增加计划到达式客户端、超时/排空边界、P2 汇总。校验 token 长度、公共前缀、轨迹 SHA256、分位数及 goodput 分母。
4. 先用 CPU 假服务验证到达时序、单/多 token SSE、错误/超时、排空及统计；GPU 只做所选配置的资格 canary、SAVE/LOAD 正确性和零 capture 检查后进入正式测量。

**现在可用的旧配置复测命令**如下，只完成历史配置的三组七场景更新（21 个正式启动），不包含 N/P1/P2/服务端分层。配置从[样例](../../experiments/three_way_metrics.example.json)复制，改为新输出目录与服务器工作区 `/home/kanascale/Ember` 路径；不要复用旧归档目录。运行前移除历史 `borrowed_gpu_permission` 字段，使用当前有效 scheduler 分配。

```bash
python experiments/three_way_metrics.py prepare --config /absolute/path/comparison-v2-history.json
python experiments/three_way_metrics.py run --config /absolute/path/comparison-v2-history.json --rounds 1
python experiments/three_way_metrics.py summarize --config /absolute/path/comparison-v2-history.json
```

正式执行先查询 gpu-scheduler 并获得 GPU4–7 有效分配；沿用 `/home/kanascale/Ember`，核对 dirty 内容后直接使用该工作区，记录 commit、未提交 diff、源码/Runtime/依赖/模型/归档哈希及运行前后身份；不创建隔离 source/candidate 副本，测量期间不修改源码。数据写原 runs 符号链接对应的 data 盘；仅清理本任务进程、释放本任务 claim，保留 reserve。新归档包含当前执行合同，历史归档只读保留。

交付每个单元的 `manifest/config/resolved_args`、fixture/trace 摘要、逐请求与 SSE 原始事件、服务端阶段事件、输出 token、内存/调度计数、日志和 cleanup；汇总按场景展示 E/N、E/F，附 C/F 与 N/C。每个场景同时列吞吐、TTFT、首→次、全段 ITL 尾部、E2E、失败数、显存。失败、异常和所有补测独立保留；若预检结论与正式结果冲突，先核日志、配置、缓存、外部占用再只补相关对照，不默认整个矩阵三轮重跑。

适用说明：本方案尚无新实验结果，P0 的四组入口、P1/P2 和服务端统一插桩尚待实现；旧入口只可执行明确标出的历史复测。每单元一次用于快速判断趋势，不给统计显著性或稳定排名；长输出仍是服务路径测量，不是纯 kernel benchmark。当前限定单模型/硬件/TP，若要宣称“普遍优于现有推理框架”，需另行加入合格 vLLM 基线、第二个有代表性的模型及相应上下文/并发范围；不把这些自动扩成此次必跑矩阵。固定长度 synthetic 性能也不能替代真实语料、EOS/采样与输出质量验收。
