# 当前状态与接续点

2026-12-30 [Mooncake Tool & Agent 离线五组](../../evaluation/02-serving/docs/toolagent.md)完成。Qwen3-32B BF16，TP4，每卡 32 GiB，40,960 上下文。2,048 条请求含启动耗时依次为 Ember + Native Ops 1,713.47 s、Ember + vLLM Ops 1,867.06 s、vLLM 1,963.15 s、SGLang 2,455.90 s、SGLang + Foundry 2,493.36 s。两套 Ember 用 H20 0–3，三组对照在 4–7 续跑，每组一次。验收表按最长总序列取输入长度，修正后复算计时不变。[实验数据](../../evaluation/02-serving/data/Mooncake-toolagent/summary.csv)

2026-12-30 [论文评测 2.5 端到端启动](../../evaluation/01-end-to-end/README.md)五组统一按 40,960 上下文重测，沿用 02 Azure 配置。Qwen3-32B BF16 TP4，H20 0–3，每卡 32 GiB。50 / 2,048 token 首发、固定输出 32 token，创建进程至首条正确回复分别为 Ember 默认 5.056 / 5.571 s、Ember + vLLM 算子 5.044 / 5.195 s、SGLang + Foundry 34.366 / 35.622 s、SGLang 49.887 / 46.400 s、vLLM 48.261 / 47.100 s。28 条正式与 8 条诊断请求的 ID 和文本均匹配。四卡进程已清空，保留预约。4,096 上下文旧测保留在 `e607c03`。

2026-12-30 [服务性能](../../evaluation/02-serving/README.md)按文档、配置、数据、图表与脚本分类。[Azure 离线](../../evaluation/02-serving/docs/azure.md)与[人工 C64](../../evaluation/02-serving/docs/c64.md)各自报告。探索材料移至实验盘 `evaluation-serving-20261229/serving-layout-20261230/archive/`，不参与主结果汇总。

2026-12-30 [Azure LMM 离线五组](../../evaluation/02-serving/docs/azure.md)已完成。Qwen3-32B BF16，4 × H20，TP4，每卡 32 GiB，模型默认上下文。4,096 条请求整批耗时依次为 Ember + Native Ops 2,082.72 s、Ember + vLLM Ops 2,261.22 s、vLLM 2,304.07 s、SGLang 2,992.22 s、SGLang + Foundry 2,993.61 s。两组 Ember 在全部累计完成点分列第一、第二。Native Ops 比 vLLM 少用 221.35 s。vLLM Ops 的处理时间与 vLLM 相差 0.09%，整批早 42.85 s 完成。[汇总](../../evaluation/02-serving/data/azure/summary.csv)与[复现配置](../../evaluation/02-serving/docs/reproduction.md#azure-lmm-离线实测)以五组统一记录为准。

2026-12-29 [论文评测 2.6 真实负载](../../evaluation/02-serving/README.md)统一使用实际模型默认上下文，不额外限长或截断。按模型可处理范围重抽 4 份离线样本共 12,288 条，保留 6 个在线窗口共 8,272 条。[覆盖率与分布](../../evaluation/02-serving/data/inputs/traces/stats.csv)、[排期矩阵](../../evaluation/02-serving/data/paper/matrix.xlsx)已更新，两端清单和估时一致。Azure LMM 离线已完成，其余三份离线和六个在线窗口待测。人工 C64 结果独立保留。

2026-12-29 [论文评测 2.6 服务性能](../../evaluation/02-serving/README.md)完成五组人工 C64。Qwen3-32B TP4，每卡 32 GiB，128 条 2048→1024。Ember + Native Ops、Ember + vLLM Ops、vLLM、SGLang、SGLang + Foundry 整批分别为 1900.7、1767.3、1784.1、1818.4、1555.3 输出 token/s。正式 640 条 ID 和文本一致，四卡已清空，claim 已释放。六份真实轨迹已冻结 5 分钟窗口，Azure 离线结果见上方五组报告。4096 归档对两份 Mooncake 的覆盖率为 32.19% / 28.39%。

2026-12-29 论文评测 2.5 端到端启动旧测（4,096 上下文，`e607c03`）。Qwen3-32B TP4 热缓存新进程，默认 Ember 短、长输入至首条正确回复 5.077 / 5.235 s，同版 SGLang + Foundry 33.268 / 33.284 s。同归档省去两组前向预热后，Ember 默认首请求 TTFT 增加 42.2 / 37.4 ms，反序复现，差距集中在 prefill 首层。两套算子、三组外部基线与前向对照的 28 条正式输出均匹配。四卡已清空，保留原预约。

2026-12-29 [原生 vLLM 与 Ember 复用同版算子](../experiments/2026-12-29-vllm-throughput.md)。Qwen3-32B BF16 TP4 C64，原生 vLLM 0.36.0 为 1782.3 token/s，Ember 复用同版算子为 1780.9 token/s（−0.075%）。128 条长请求输出完全一致。Ember 默认组为 1903.3 token/s，切换算子后增加的 2.366 s 中有 1.718 s 出现在满批连续解码段。原生组 claim 已释放。

2026-12-29 [TP4 两套算子的启动拆解](../experiments/2026-12-29-vllm-operators-tp4.md)。Qwen3-32B BF16 TP4 C64，默认组 Ready 4.775 s。vLLM 算子组按需导入融合通信后从 5.521 s 降到 4.818 s，仍依赖 CUTLASS 与 TVM FFI。固定算子延后等待权重分别省 742 / 471 ms。正常 LOAD 稳态 1903.3 / 1780.9 token/s，跨后端 131,232 个 token 有 1 个大小写差异。临时等待点改动已撤，claim 已释放。

2026-12-29 [算子切换的 LOAD 时间线](../experiments/2026-12-29-vllm-operators.md)。同一 TP2 对照中，vLLM 算子组提前 1.280 s 放行权重，放行后到 Ready 多用 0.192 s，净提前 1.088 s。Worker 省去 CUTLASS 与 TVM FFI 导入约 915 ms，符号形状导入推迟至通信分配。仅补追踪，未改引擎。

2026-12-29 [两套算子下的启动收益](../experiments/2026-12-29-vllm-operators.md)。SAVE 选 `--operator-backend ember|vllm`，LOAD 继承。Qwen3-32B BF16 TP2 C32，延后等待权重分别省 770 / 724 ms，四组各 69 条输出一致。默认组与 vLLM 算子组正常 LOAD 的 Ready 为 4.442 / 3.354 s，稳态 874.8 / 823.4 token/s。后者低 5.9%，保留为可选对照，默认仍为 Ember。临时补丁已撤，claim 已释放。

2026-12-29 [vLLM 的 PyNCCL 请求追踪](../experiments/2026-12-29-pynccl.md)。Qwen3-32B TP4 每卡请求期 2,182 次 PyNCCL AllGather 均用于 logits，PyNCCL AllReduce 仅初始化时调用一次。133 条输出一致，claim 已释放。

2026-12-26 [设备与通信初始化分解](../experiments/2026-12-26-device-init.md)。Qwen3-32B BF16 TP4 热缓存新进程，vLLM 0.35.0 设备初始化 5.463 s，分布式部分 2.474 s，其中 PyNCCL 1.628 s。Ember Decode 主通信及归一化 342.5 ms，四卡各自均与权重搬运重叠。两组各 133 条输出一致，已清理作业。

2026-12-26 [TP2 单槽 1–64 MiB 扫描](../experiments/2026-12-26-weight-slot-sweep.md)。Qwen3-32B TP2 独立权重传输每槽 20 MiB 首测最快，1,113.86 ms，较 64 MiB 缩短 11.60%。复核异常点后 18–22 MiB 相差不足 1%。75 组 GPU 权重一致，生产默认值未变。

2026-12-26 [锁页缓冲区大小对照](../experiments/2026-12-26-weight-slots.md)。Qwen3-32B TP2 独立传输每槽 16 MiB 最快，较 64 MiB 首轮缩短 19.6%，反序缩短 12.6%。完整 GPU 权重一致，未改生产默认值。 待验证完整 LOAD 和稳态。

2026-12-26 [传输计划填槽归因](../experiments/2026-12-26-weight-fill.md)。GPU 2–3 重放两个 TP4 分片，固定 951 次 H2D，改用计划偏移及按块切换槽后，CPU 填槽多 37.2 ms。固定 CPU 写入行为再合并到 245 次 H2D，填槽近似不变，等待少 160.1 ms。未改变生产路径。

2026-12-26 [TP2 滑动窗口注册文件页](../experiments/2026-12-26-weight-mmap.md)。Qwen3-32B TP2，GPU 2–3。独立传输双槽 1.326 秒，直接注册文件页单窗口 4.257 秒、双窗口 3.708 秒。完整权重一致，注册开销超过基线，默认关闭。 仅接入独立 WeightPipeline，未改 Native LOAD。

2026-12-26 [TP 多 rank 协同读取权重](../experiments/2026-12-26-weight-coop.md)。Qwen3-32B TP2，GPU 2–3，同进程搬运 1,256 → 1,336 ms。完整 LOAD 首轮 Ready 晚 142 ms，反序早 253 ms，反序提前 257 ms 开始读取。未见稳定加速，默认关闭。 服务库为 `experiments/runs/weight-coop-20261226/libember_transfer.so`。

2026-12-26 [权重写合并与独立提交](../experiments/2026-12-26-weight-overlap.md)。Qwen3-32B TP2，GPU 2–3，独立提交两组完整 LOAD 的 Ready 提前 20 / 67 ms，稳态 −0.97% / +0.41%，独立搬运在 8 核约束下变慢。写合并未改善 Ready。两项默认关闭，TP4 待测。最终库为 `experiments/runs/weight-overlap-20261226/libember_transfer-final.so`。

2026-12-26 [关闭 Native LOAD 的权重传输对照](../experiments/2026-12-26-weight-only.md)。Qwen3-32B TP4 启用计划后，每卡 H2D 717 → 245 次，四个 rank 搬运耗时中位数 1212.1 → 1157.8 ms，完整权重哈希一致。四卡墙钟受关闭组 Rank 2 填槽长尾影响。仅测权重，未测服务。

2026-12-26 [Qwen3 TP4 层数与执行镜像](../experiments/2026-12-26-image-depth.md)。16 → 256 层，扣除公共归档校验，Meta 构造 22.0 → 367.3 ms，镜像恢复 1.4 → 24.6 ms。256 层普通路径另用 810.2 ms 准备激活区，单独诊断主要耗在重新规划。只测 CPU，尚未验证新进程 Ready 和首条收益。

2026-12-24 [vLLM + Foundry 双层 fork](../experiments/2026-12-24-vllm-foundry-fork.md)实测 Qwen3-32B TP4 热缓存新进程。切换 spawn → fork 后，Ready 38.361 → 23.069 秒，首 token 44.190 → 30.468 秒。同卡原生 vLLM 0.35.0 + fork 首 token 32.985 秒。Foundry 专用分支需要启动适配，两种进程模式首条输出有一个 token 的大小写差异。

2026-12-24 [三框架启动复测](../experiments/2026-12-24-startup-timeline.md)。Qwen3-32B TP4 热缓存新进程，Ember、SGLang、vLLM 分别在 4.814、44.183、45.741 秒就绪。各组 133 条输出一致。[时间线与分阶段数据](../../figures/timeline/)。

2026-12-23 [Ember 优化机制与已有先例](../strategy/2026-12-23-optimization-precedents.md)整理 31 项机制。首项用权重传输说明如何消除实现引入的真实依赖。另见 [vLLM 延迟导入与间接依赖实测](../experiments/2026-12-23-vllm-imports.md)。

2026-12-23 [LOAD 初始化副作用分析](../experiments/2026-12-23-init-effects.md)已做 CPU 原型和六组历史回执复算。模型识别出五处候选清零，保留后端绑定、协议与屏障。首次复位整段消失的假想汇合收益为 0–10.61 ms，未改生产或做 GPU 验收。

2026-12-23 [优化组合冲突与已有解法](../strategy/2026-12-23-optimization-conflicts.md)整理 38 项交互。启动侧优先看跳过 Prefill 预热后缺失的后端状态，服务侧有 KV 回收策略与混合注意力选型的四格消融。依据已有记录，未新增 GPU 实验。

2026-12-23 [启动缓存排查](../experiments/2026-12-23-startup-cache.md)。Qwen3-32B TP4 新进程 LOAD 9.897 / 4.642 秒。依赖文件冷启动会推迟权重读取，全部驻留的权重在刚预读后和再次访问时也有明显差异。后续同机重启对照应统一各框架预热流程，分别记录依赖缓存和权重访问历史。

2026-12-21 已暂停[渐进式权重加载](../strategy/2026-12-20-progressive-weight.md)研究，保留实现，默认关闭。新进程与常驻重载均须设置 `EMBER_PROGRESSIVE_PLAN` 并传入 `initial_request` 或 `initial_requests` 才启用。未设置组表路径时，启动请求在 Ready 后按常规流程执行。

2026-12-20 `progressive-weight` 已验证[新进程启动前段与图恢复竞争](../experiments/2026-12-20-progressive-contention.md)。Qwen3-32B TP4 双请求，显式启用一维通信缓冲区直接绑定、启动绑核和辅助线程提交第二块。原渐进 → 完整 5.231 → 4.848 s，独立常规 LOAD → 完整复核 6.214 → 5.523 s。各组 133 条一致，C64 稳态 +0.62% / −0.38%，五次临时分配已释放。两次完整组相差 675 ms，主机调度与图恢复长尾仍待分离，保持显式启用。

2026-12-20 `progressive-weight` 已接入[长提示和启动批次](../experiments/2026-12-20-progressive-batch.md)。新进程 Qwen3-32B TP4，2,880 + 1,088 token，通信就绪到整批首 token 缩短 257 / 222 ms。创建进程到整批首 token 首轮晚 266 ms，反序早 246 ms，净收益未定。各组 133 条一致，稳态 +0.24% / −0.09%，KV 容量少 64 MiB/卡。保留显式入口，四次临时分配已释放。

2026-12-20 `progressive-weight` 分支已完成[渐进式权重加载与首请求验证](../experiments/2026-12-20-progressive-weight.md)。Qwen3-32B BF16 TP4 保留图重载首 token 1.480 → 1.339 s，32 token 1.744 → 1.590 s，稳态 1896.0 → 1895.9 token/s。新进程首版和调整版分别晚 392 / 54 ms，保持显式启用。六组各 133 条输出一致，零抢占，请求峰值 32563.69 MiB/卡。三次临时分配已释放。

2026-12-18 [包结构调整](project.md#源码导航)已完成，运行入口为 `ember` 或 `python -m ember`。旧导入参见[迁移表](interfaces.md#分布式执行入口)。`archives/`、`experiments/`、`tests/` 仅保留在工作站与 h20，暂停研究位于 `experiments/research/`。CPU 1004 项和 312 个子测试、CUDA 7 项、Node.js 流式客户端均通过。[TP4、EP4、DP4 LOAD](../experiments/2026-12-18-package-layout.md) 共 229 份输出一致，单次稳态吞吐变化 −0.22% 至 +0.01%。

2026-12-18 [启动归因](../experiments/2026-12-18-import-attribution.md)。原版 SGLang + Foundry 至 Ready 32.308 秒，并行拉起后 24.595 秒，累计移植后 19.225 秒，加 P0 后 16.659 秒，单加 P2 至 16.933 秒。Ember 4.819 秒，Worker 主线程约 2.86 秒导入与主上下文初始化几乎完全重叠。保留原有路径，未改生产代码。
2026-12-18 按用户决定暂停混合投机优化，保留 P70、P71 代码、归档和实验，原默认开关不变。下方同前缀差异与自适应建议暂停推进。P34 优化和跨 rank 模板继续暂停。[对照 vLLM 0.35.0、SGLang 1.0.0](../strategy/2026-12-18-architecture-after-p71.md)后，单机生成主链已基本齐备。[P72–P73](../experiments/2026-12-18-capability-service.md)已修复专家别名规划和向量请求漏计，加入静态任务查询、请求终态、等待原因、缓存隔离键与副本代次观测。H20 TP2 / EP4 别名与原名 256/256 token 相同，TP4 HTTP 两次未命中、两次命中、一次拒绝。默认 C64 稳态约 1,898 token/s，P72 Ready 4.815 s，P73 两测 5.014 / 4.903 s，启动差异原因未定。[P73 后五组同卡评测](../experiments/2026-12-18-cross-engine.md)已完成。Ember 新进程 Ready 4.861 s，稳态 1,898.9 token/s，Ready 17.73 GiB/卡、长请求峰值 31.80 GiB/卡。五组长请求逐 token 一致。vLLM + Foundry 一处预热大小写差异与自身 SAVE 相同。混合投机和 P34 优化继续暂停。

2026-12-18 [P71 重复率补测](../experiments/2026-12-18-mixed-traffic.md)。原优化保留，按需开启。高重复整批 +3.8%，只替换普通长提示后 −0.7%。低重复 64-token 请求 768/768 一致，接受率 11.9%，整批 −20.9%。五种 96-token 负载与关闭组输出分歧，其中三种在关闭前瞻、绕开验证图后仍复现。当时建议定位同前缀差异并评估自适应调度，已暂停。仅改实验脚本，八次临时分配已释放。P34 和跨 rank 模板继续暂停。

2026-12-18 [P71 混合投机尾段](../experiments/2026-12-18-mixed-tail.md)。原混合阶段普通请求进度落后，投机结束后批量缩小。新增可持久化的验证图和普通贪心前瞻。8 行、2 序列新归档，GPU 4–7 同版本 LOAD 开关对照，四路稳态 443.8 → 774.9 token/s，整批 408.8 → 419.9 token/s，1152 个输出一致，均 18211.7 MiB/卡。默认 C64 为 4.803 秒、1899.1 token/s、32563.7 MiB/卡，133 条一致。新能力按需开启，低重复率流量收益待验。P34 和跨 rank 模板继续暂停。

2026-12-18 [P69–P70](../experiments/2026-12-18-precision-mixed.md)。统一残差与专家归并后，两种 TP2/EP4 INT8 布局与 EP2 均为 256/256 一致，嵌套布局请用新 SAVE。混合投机同批 1152 个输出一致，C4 稳态 445.3 → 696.2 token/s，整批 410.8 → 398.0 token/s，默认关闭。下一步优先检查投机请求提前完成后普通请求的推进成本。默认 C64 为 4.880 秒、1902.3 token/s、32563.7 MiB/卡，133 条一致。20 次临时分配全部释放。P34 与跨 rank 模板继续暂停。

2026-12-18 [P64–P68 实施结果](../experiments/2026-12-18-layout.md)。等价注册继承融合与执行镜像，Qwen3.5 TP4 与 TP2 的普通及 MTP 解码 304 个 token 一致。TP2 上限 8192 的 512 短桶稳态 784.6 → 854.7 token/s，显存 +36 MiB/卡。DP2×TP2 故障后 307 ms 交付新请求首 token，4.19 秒恢复验对。TP2/EP4 默认共享行，分组虽少 174 MiB/卡但两次吞吐较低。默认 TP4 C64 为 4.901 秒、1901.0 token/s、32563.7 MiB/卡，133 条一致。临时分配已全部释放。后续优先定位 EP2 与 EP4 同前缀数值差异，再按[实际负载](../strategy/2026-12-18-architecture-after-p63.md#后续由负载决定)选混合投机调度或容量扩展。历史全库测试缺件见报告。P34 与跨 rank 模板继续暂停。

2026-12-18 [P63 后架构复核与后续规划](../strategy/2026-12-18-architecture-after-p63.md)。CPU 确认同一 Qwen3 适配器另注册后被三项融合校验拒绝，Qwen3.5-0.8B TP4 切片会拆开 KV 头。C4 每条有效 64 token，部署上限 128 → 8192 时混合图单层每 rank 读出的 K/V 张量从 0.5 增至 32 MiB。建议 P64–P66 先修这三项，P67–P68 接入混合任务副本池和独立通信组。尚未实施或测 GPU。

2026-12-18 [P60–P63](../experiments/2026-12-18-composition.md) 完成首轮。TP2 单 rank 图像编码使两卡合计峰值少 474 MiB，最高单卡持平。EP2 有 99.46% 输入行同时到达两端，保留原归并。两个 TP2 底座灰度切换后受控结束候选 Worker，新请求 281 ms 收到稳定版首 token，修复并验对 7.14 秒。持久层按成本跳过无提前量的读取，混合状态跨层发布等真实负载再做。默认 C64 两次 Ready 4.842 / 4.774 秒，1871.8 / 1896.4 token/s，均 32563.7 MiB/卡，133 条一致，零抢占。首轮吞吐差异未稳定复现。原预约到期，临时分配均已释放。P34 继续暂停。

2026-12-18 [P55–P59](../experiments/2026-12-18-inheritance.md) 完成。按 [ADR-102](decisions.md#adr-102-模型声明与通用机制继承) 统一继承适用能力。混合 TP2 Ready 4.297 → 3.843 秒，普通采样、限额、优先级和超时可独立启用。TP2 同一 MTP 归档投机稳态 +32.6%，端到端 +7.2%，平均首 token 多 9.8 ms。TP1 图文混批文本首 token 135.1 → 9.3 ms。默认 TP4 C64 同卡两次 5.356 / 4.755 秒，1899.9 / 1892.5 token/s，请求峰值均 32563.7 MiB/卡。启动波动未归因。原计划见[第二批](../strategy/2026-12-18-architecture-after-p54.md#第二批按负载决定)。

2026-12-18 [P54 后架构对照与 P55 起建设建议](../strategy/2026-12-18-architecture-after-p54.md)。h20 CPU 复核确认，Qwen3.5 普通生成可贪心，单独传非零温度、优先级或超时均触发 MTP 限制。建议先测 TP2 启动关键路径，再分离请求控制与采样输出。以上为 P55 前的复现。

2026-12-18 [P51–P54](../experiments/2026-12-18-scale.md) 首轮完成。Qwen3.5 TP2 每卡峰值下降 29.9%，LOAD 增加 0.921 秒。图文入口按实际视觉 token 排队。两组常驻 TP4 切换后新版首 token 25.9 ms，旧版请求完整结束。持久前缀计入预取 193.3 ms，重算 89.6 ms，保持按需启用。默认 Qwen3-32B TP4 C64 同配置 Ready 4.584 秒，1893.8 token/s，32563.7 MiB/卡，133 条一致。两次 claim 已释放。下一步优先看混合模型 TP2 的进程和通信启动成本，外部缓存等有提前量的实际负载再测。P52–P54 启用时稳态待验，P34 保持暂停。

2026-12-18 [P46–P50](../experiments/2026-12-18-continuous.md) 完成首轮建设。CLI、Python、HTTP 入口已对齐，批量 MTP 在 Qwen3.5 TP1 C4 端到端 593.1 → 646.6 输出 token/s，额外 268 MiB。INT8 专家和 INT8 底座 LoRA 通过固定题对照。EP2 静态重排恢复输出后仍降速，保留诊断，默认连续切分。BF16 TP4 C64 为 1888.8 token/s，133 条输出一致，Ready 比 P45 多 213 ms，待确认。原[建设计划](../strategy/2026-12-18-architecture-after-p45.md)已推进至 P54。P34 继续暂停。

2026-12-18 [P42–P45](../experiments/2026-12-18-extensions.md) 首轮建设完成。P42 混合 SSE 断连回收通过。P43 Qwen3-30B-A3B 的专家存储减少 49.9%。P44 Qwen3-32B INT8 双副本换槽保持在途请求版本。P45 Qwen3.5 单请求计数案例中，双 token 验证与下一步草稿共用持久化图，248.3 → 260.2 输出 token/s，显存 +102 MiB。原 BF16 TP4 C64 在 h20 0–3 上 4.673 秒就绪、1890.3 输出 token/s，133 条输出一致。临时分配均已释放，P34 保持暂停。下一步优先评估量化质量与 MTP 多请求调度，MTP 保持显式启用。

2026-12-17 [P36、P38 和 P41](../experiments/2026-12-17-hybrid-vision.md) 已通过 h20 验证。P36 同窗 C64 节省 480 MiB/卡，首轮 −0.58% 吞吐差异在反序复测未复现，默认仍关闭。P38 Qwen3.5-0.8B TP1 四请求 213.9 → 612.5 输出 token/s，峰值 +58 MiB。P41 复用该模型的视觉塔，已验证双图、动态 token、缓存、取消与 HTTP。[启动命令](interfaces.md#动态图文服务)已更新。按最新约定多模态提前为 P41，原请求前端与观测顺延至 P42。P34 继续暂停。

2026-12-17 [P38–P40](../experiments/2026-12-17-text-tasks.md) 三个真实模型已通过 TP1 SAVE、新进程 LOAD 和 HTTP 验证。Qwen3.5 文本、Qwen3 向量和重排 Ready 为 2.681、2.702、2.733 秒，零捕获和零预热前向。原 Qwen3-32B BF16 TP4 C64 为 1899.3 输出 token/s，133 条输出一致。见[服务入口](interfaces.md#混合文本生成向量与重排)。混合批解码、分块预填充图与 P36 实测见上方新记录。已释放本轮临时分配并保留原预约。

2026-12-17 **用户暂停 P34 优化**。保留已有路径、默认值、验证与归档。已按 vLLM 0.35.0 和 SGLang 1.0.0 核对[架构差距与后续建设计划](../strategy/2026-12-17-architecture-gaps.md)。[P36–P38 CPU 进展](../experiments/2026-12-17-window-state.md) 已同步。P36 在 P21 历史负载下模拟 KV 映射 8224 → 7552 MiB/卡，调度轨迹一致。P37 真实单层、P38 四层受控文本骨干通过数值对照。当时 P38–P40 进度由上方新记录更新，以下 P34 后续建议暂不执行。

2026-12-17 [P34 批量交接与解码分流](../experiments/2026-12-17-handoff.md)。修复交接前前缀被驱逐，导出结束前持有请求页。保留严格分离逐条默认值。MiniCPM3-4B TP2 × 2，C64，显式半批分流稳态 3058.0 → 3227.0 token/s，整批 2583.1 → 2608.9，长请求首 token 中位 0.19 → 2.65 秒。合并部署整批 3033.7。四条合批无吞吐收益。TP4 主机缓存开关复测接近。GPU 4–7 已释放。后续重点是降低混合执行的排队和尾部耗时。

2026-12-17 [P34 吞吐定位](../experiments/2026-12-17-split-serving.md)。MiniCPM3-4B BF16，TP2 × 2，C64。按块回收闲置前缀、复用注册缓冲、解码私有页及时释放。原分离复现 → 最终分离 → 合并对照，稳态 2573.9 → 2924.2 → 2918.6 token/s，整批 1514.5 → 2502.1 → 2930.3 token/s。主要退化来自页紧张时 512-token 分块缩为一页。剩余差距集中在排空阶段，下一步可尝试成批交接。保持显式分离开关，GPU 4–7 已释放。

2026-12-17 [P31–P35](../experiments/2026-12-17-kv-service.md) 完成本机 KV 传输、CPU 缓存、缓存路由、分离部署和副本恢复，均按需启用。MiniCPM3-4B C64 TP4 主机缓存关 / 开 2238.9 / 2232.9 token/s，峰值同为 11555.7 MiB/卡。TP2 双组基线 / 路由 / 分离 / 弹性副本 3006.3 / 3035.1 / 2636.5 / 3050.8 token/s，整组故障恢复 4.222 秒。GPU 4–7 已释放。[接口](interfaces.md#本机-kv-与多副本服务)。下一步优先处理分离部署的逐条预填充与主机中转开销。当前限同机同布局，分离部署保留为实验选项。

2026-12-17 [P29–P30](../experiments/2026-12-17-elastic-mla.md) 完成弹性 MLA 与空闲缩扩容。MiniCPM3-4B BF16 TP4 最终同版 C64 固定 / 弹性 LOAD 吞吐 2138.5 / 2151.4 token/s，启动峰值 11203.7 / 4069.7 MiB/卡，请求峰值 11251.7 / 11555.7 MiB/卡，133 条输出一致。固定归档保留为默认。弹性归档 `archive-p29b` 复用 P28 启动优化，支持[物理 KV 上限与空闲调额](interfaces.md#弹性-mla-与物理-kv-上限)。GPU 4–7 已释放。下一步可缩小物理组对齐开销。固定组本次启动波动在 KV 创建前已经出现，其他并行配置待验。

2026-12-17 [P26–P28 启动能力继承](../experiments/2026-12-17-portable-startup.md) 已完成。MiniCPM3-4B BF16 TP4 C64 累计 LOAD 就绪 6.828 → 4.407 秒，首 token 4.533 秒，首条 32 token 7.153 → 4.784 秒，稳态 1904.5 → 2143.0 token/s，请求峰值 11155.7 → 11251.7 MiB/卡。P28 首轮回退已按动态请求数和独立填充页修订，反序对照 P27 为 1986.8 token/s。每卡恢复 10 个解码图和 4 个预填充图，零捕获、零预热前向。133 条输出全同，旧归档与无原生库路径通过。Qwen3-32B 旧分数图 1899.6 token/s。393 项 CPU 测试和 142 个子测试通过，另在 Windows 补验 Node.js。新增模型按[适配器契约](interfaces.md#按能力继承启动优化)选取兼容能力，其他模型及并行配置待各自 GPU 验收。

2026-12-17 [P23–P25](../experiments/2026-12-17-mla.md)完成 MiniCPM3-4B BF16 TP4 真权重接入，Foundry 恢复 4 rank × 10 桶。C64 首条 32 token 用时 7.525 → 7.153 秒，吞吐 1555.0 → 1904.5 token/s，请求峰值 11203.7 → 11155.7 MiB/卡，133 条输出均一致。31、3076、7143 token 检索通过。旧 Qwen3-32B 分数图复验 1897.4 token/s。388 项 CPU 测试和 142 个子测试通过，Node.js 本机补验，5 次 claim 释放。模型在 h20 的 `~/models/MiniCPM3-4B`，最终归档为 `experiments/runs/mla-20261217/archive-p25a`。下一步优先让 MLA 支持弹性 KV 和预填充图。当前仅验证该模型的固定 BF16 KV 和 TP4，使用方法见[模型接口](interfaces.md#minicpm3-与分页-mla)。

2026-12-17 [P20–P22](../experiments/2026-12-17-precision-plan.md)已验证。Qwen3-32B TP4，FP8、INT8 的 W8A8 稳态分别为 2071.1、2287.0 token/s，较同权重 W8A16 提高 26.5%、42.5%。FP8 KV 每卡少 8190 MiB，固定题 48/48，与 BF16 一致 129/133。旧 BF16 归档首条 5.281 秒、1889.1 token/s、32563.7 MiB/卡。496 项 CPU 测试与 163 个子测试通过，Node.js 本地补验。7 次 claim 已释放。下一步优先接入真实 MLA 权重和 Foundry 恢复，验证长上下文质量。滑窗改变模型语义，MLA 目前只验算子，低精度保持显式启用。

2026-12-17 [P17–P19](../experiments/2026-12-17-scored-decode.md)完成。Qwen3-32B BF16 TP4，C8 混合采样 555.6 → 900.9、Logprobs 311.9 → 803.0、正则约束 851.0 → 898.6 token/s。重复序列的 GPU 批量投机 936.1 → 2170.2 token/s。最终 C64 首条 5.116 秒、1893.5 token/s、每卡请求峰值 32563.7 MiB。329 个 CPU 测试和 132 个子测试通过，Node.js 本机补验，6 次 claim 释放。下一步 P20 优先检查原生低精度 GEMM 和 KV 量化。P18 首次下降在反序中未复现。P19 性能场景接受率 100%，低接受率仅验正确性。

2026-12-17 [P16 全层 LoRA 和在线换槽](../experiments/2026-12-17-lora-scale.md)完成。Qwen3-32B BF16 TP4，两套 rank-16 因子覆盖 64 层 Q、V、O。C8 图外 / 图重放 184.8 / 687.9 token/s，2048 个 token 一致。普通 / 高秩归档纯文本 C64 首测 1900.2 / 1890.7，反序 1890.4 / 1893.8 token/s。高秩归档启动峰值每卡多 182 MiB，KV 组 449 → 443。旧归档兼容，318 项 CPU 测试及 132 个子测试通过，Node.js 本地补验。作业清空，保留原预约。下一步 P17 优先让混合采样复用解码图。P16 使用受控因子，高秩图覆盖单行和 16 行以内的连续分组，换槽约 0.21 秒，其他形状仍保留图外路径。

2026-12-17 [P15 多 LoRA 解码图](../experiments/2026-12-17-lora-graph.md)完成。Qwen3-32B BF16 TP4，C8 同归档图外 / 图内 524.7 / 928.3 token/s，2048 个 token 均与 P14 一致。无适配器时普通 / LoRA 归档首条 5.187 / 5.033 秒，C64 1898.1 / 1897.6 token/s，均为 32551.7 MiB/卡。作业已退出，原预约保留。下一步优先检查跨层部署的扩展成本。当前仅验证第 0 层 Q、V、O 的两套受控 rank-2 因子，分块预填充和自定义采样仍走图外路径。

2026-12-17 [P12–P14](../experiments/2026-12-17-service-extensions.md)完成。Qwen3-32B BF16 TP4 最终普通 LOAD 首条 5.105 秒，C64 1896.4 token/s、每卡 32551.7 MiB。P12 混合采样 498.4 → 554.7 token/s。优先级与过载验证通过。P14 基础模型加两套 LoRA 的混批 549.4 token/s，冷、热前缀共 256 个 token 和前三候选分数均与同形状对照一致。259 项 CPU 测试及 28 个子测试通过，补验 Node.js，8 次 claim 释放。下一步优先降低多 LoRA 批图外执行成本，并检查不同批形状下的数值差异。

2026-12-17 [P10–P11](../experiments/2026-12-17-request-control.md)完成。Qwen3-32B BF16 TP4 首条 5.079 秒、C64 1892.8 token/s、每卡请求峰值 32551.7 MiB。7 贪心加 1 采样的 C8 稳态从 415.0 到 498.4 token/s，2048 个输出 token 完全一致。取消、同批超时、断连和恢复服务通过。CPU 246 项及 28 个子测试通过，Windows 补验 Node.js。本轮分配已释放。下一步可优化自定义采样行本身的词表传输和 CPU 选择成本。GPU 验证限于上述 TP4 配置。

2026-12-17 [P5–P9 逐阶段验收](../experiments/2026-12-17-service-stages.md)完成。Qwen3-32B BF16 TP4，P4 反序 / P9 最终首条 5.129 / 5.102 秒，C64 1891.6 / 1893.5 token/s，每卡请求峰值 32551.7 MiB。P9 首测低 0.93%，反序未复现。Worker 就绪模块数恢复到 2470。各阶段 133/133 条输出正确。208 个 CPU 测试和 28 个子测试通过，另在本地补验 Node.js。GPU 4–7 已清空，7 次 claim 释放。功能与限制见[接口](interfaces.md#文本采样与约束)。下一步可优化启用采样时的分数传输和批内共存，单独验收启用路径性能。

2026-12-17 [整模型量化与真实图文](../experiments/2026-12-17-precision-llava.md)已验收。Qwen3-32B TP4 补齐 INT8、FP8 及四位 AWQ GEMM、顺序 GPTQ 的格式验证。完整 BF16 回归首条 4.983 秒、C64 1891.3 token/s，133 条输出一致。预训练 LLaVA-1.5-7B TP4 基础图文 9/9，4 路客户端、独立编码进程 4 → 16 线程，稳态 265.6 → 750.5 token/s。CPU 192 项与 28 个子测试通过。GPU 4–7 作业清空，分配均释放。社区量化检查点质量和复杂图片仍待验证。

2026-12-16 [P3 量化与 P4 图文](../experiments/2026-12-16-quantization-vision.md)已接入。用户已解除本轮 GPU 暂停。190 项 CPU 测试及 28 个子测试通过。Qwen3-32B TP4 完整 BF16 / INT4 / INT4 加视觉首条 5.174 / 5.232 / 5.351 秒，C64 为 1901 / 1812 / 1821 token/s。INT4 每卡节省 8998 MiB，显式选择。实际 GPU 已验收图恢复、受控 CLIP 图文顺序与原生 LoRA 切换，GPU 4–7 已清空，临时 claim 已释放。当前待验证预训练图文语义和其余量化格式的整模型 GPU 路径。

2026-12-16 [功能依赖和 LoRA](interfaces.md#功能依赖与-lora)已接入。Dense 与 MoE 共用投影布局，专家切片按需加载，新增独立导入检查和显式 `EMBER_IMPORT_AUDIT`。支持离线准备、启动时按副本合入 LoRA、空闲切换和卸载。h20 隐藏 GPU，20 个测试文件共 143 项及 22 个子测试通过，含 Qwen3 双进程 Gloo prefill / decode、BF16 TP1/2/4 切片、Qwen3 MoE 复制注意力和专家隔离。[建设原则](project.md#功能扩展与启动成本)已更新。用户要求等待通知再跑 GPU，之后先验证 Dense 关闭路径和 LoRA 启用路径的恢复正确性、绑定地址、启动、请求显存和 C64 稳态。量化、多模态及跨适配器混批待建设。

2026-12-16 [SGLang + Foundry 导入扩展](../experiments/2026-12-16-sglang-import-stages.md)。P1 进程分工、P2 算子按需导入、P3 分阶段导入均已实现并消融。Engine 导入 8.974 → 6.351 秒，最慢 Worker 完成导入 9.610 → 9.740 秒，首条 32 token 从同版 P0 的 17.967 秒延长至 19.264 / 19.397 秒。关闭 P1 最接近 P0（18.121 秒）。保留 P0，扩展仅作实验。11 组共 1,463 条正确，GPU 4–7 清空，原预约保留。

2026-12-16 [SGLang + Foundry 导入计划](../experiments/2026-12-16-sglang-import-plan.md)。在四项移植优化上复用 Transformers 索引并优先注册 Qwen3，TP4 每 rank 模型模块 338 → 14。对传输接近的补测基线，首条 32 token 19.914 → 18.348 秒，C64 1800.70 → 1801.70 token/s，显存持平。三组 399 条正确，GPU 4–7 已清空，原预约保留。实验仅改外部框架的独立加载入口，Ember 生产路径未改。

2026-12-15 [Native LOAD N0–N3](../experiments/2026-12-15-native-bootstrap.md)。Qwen3-32B TP4 首条 32 token 新进程提前 71 / 140 ms，常驻首次 2.443 → 2.106 秒，保留图重载 1.614 → 1.561 秒。常驻绑定期的全代 GC 已移至通用预热。最终版 1064 条输出正确，稳态 −0.19% 至 +0.29%，重载请求峰值每卡多 2 MiB。复用原归档，无额外权重副本，显式开启。GPU 4–7 清空，临时 claim 已释放，保留预约。当前设计聚焦单模型端到端启动速度。P4 [多模型渐进式切换](../Ember_未来探索方向.md)暂缓，见未来探索方向第 04 项。

2026-12-15 [连续权重镜像](../experiments/2026-12-15-weight-image.md)已撤回。TP2 热页缓存下首条快 21.7 ms / 慢 79.8 ms，额外权重文件占用 61.03 GiB。已删除本次专用归档并恢复 P3.1–P3.2 原始分片路径。原归档和原生库核对一致，263 项 CPU 测试和 55 个子测试通过。

2026-12-15 [P3.1–P3.2 无权重预恢复](../experiments/2026-12-15-prepared-image.md)。Qwen3-32B TP2 首次激活首条 2.496 → 2.121 秒。提前准备 1.376 秒，不打开权重分片，每卡工作区预热 2 MiB，准备峰值增量 1295 MiB，停放增量 1257 MiB。最终版 138 条正确，C32 稳态 +0.49%。GPU 2–3 已清理并释放 claim。TP4 新路径待验收。

2026-12-15 [Resident Runtime](../experiments/2026-12-15-resident-runtime.md)。Qwen3-32B TP4 常驻首次 LOAD 和保留图重载已通过两代物理映射与服务验证。首条 32 token 为 2.15–2.17 / 1.41–1.45 秒，每卡空闲增加 329 / 2003 MiB。最终版 798 条正确，稳态待验收。继续关注权重到齐与服务时钟。GPU 0–3 已清空，保留预约。

2026-12-15 [执行镜像的通信与图外内核](../experiments/2026-12-15-image-startup.md)。Qwen3-32B TP4 省去两套通信预热，SAVE 导出每 rank 四个图外内核。完整组首条早 185 / 81 ms，设备就绪已早 117 / 125 ms。798 条正确，稳态低 0.65% / 0.06%，待验收。默认关闭，下一步重点检查请求交替时的耗时。GPU 4–7 作业已清理。

2026-12-15 [机制一 · 执行镜像](../experiments/2026-12-15-execution-image.md)。Qwen3-32B TP4 实现无模型构造 LOAD，每 rank 直接绑定 515 个张量，保留混合服务。设备就绪至模型存储和 KV 就绪缩短 59 / 81 ms，首条晚 23 ms 或早 84 ms，稳态 −0.21% / +0.18%。最终版 532 条正确。SAVE 显式开启，下一步检查独立 prefill 通信和图外准备。GPU 4–7 已清空，保留预约。

2026-12-15 [P0-4 通信与图交接](../experiments/2026-12-15-graph-handover.md)。Qwen3-32B TP4，提前构图使首条结果晚 39 / 60 ms，已撤下并保留实验补丁。复用 SAVE prefill 布局每 rank 规划 66 → 22 次，首条晚 58 或早 44 ms，稳态 −0.06% / +0.12%。显式入口默认关闭。1064 条正确，GPU 4–7 已清空。后续关注通信就绪前的波动。

2026-12-15 [Native LOAD P0-1 至 P0-3](../experiments/2026-12-15-native-load.md)。Qwen3-32B TP4 同归档正反序，主机准备前移使首条正确结果提前 49 / 72 ms。三项累计快 92 或慢 14 ms，稳态 −0.77% / +0.09%，请求显存相同。1064 条输出匹配。保留显式入口，默认原路径。图交接仍比权重晚 143 / 201 ms。GPU 4–7 已清空，保留预约。

2026-12-15 [SAVE 权重传输计划](../experiments/2026-12-15-weight-transfer-plan.md)。新归档默认合并 H2D，索引直读在 CUDA 等待期提前回收。Qwen3-32B TP4 每卡 717 → 245 次，最慢 rank 权重流水线缩短 197 / 86 毫秒，最终四组 532 条正确，稳态 −0.19% / +0.36%。首条完成提前 253 毫秒或晚 24 毫秒，端到端收益未稳定。优先检查读权重前的波动和图交接尾部。GPU 4–7 已清空，保留预约。其他拓扑只有 CPU 分块核对。

2026-12-14 [LOAD 资源绑定](../experiments/2026-12-14-resource-bind.md)。通用优化与归档直绑已接入，复用现有 SAVE 格式。TP4 初测 399 条正确，绑定 136 → 37 毫秒，首条完成未改善。兼容性修复后 CPU 156 项和 49 个子测试通过。两次 claim 已释放。后续已在权重计划实验中补测 planned_r、generic_r 并验证新 SAVE 往返。其他并行配置已做归档 CPU 等价检查。

2026-12-14 [启动时间下限分析](../experiments/2026-12-14-startup-floor.md)。TP4 同卡新进程及纯传输校准 3.129 秒，真实 LOAD 首条完成 5.484–5.522 秒。CPU 根存储优先对照将重编译从 71.6 降至 6.3 毫秒，计划一致。优先检查重复解析、资源绑定和权重准备。生产代码未改，校准 claim 已释放。

2026-12-14 [图外算子五组对照](../experiments/2026-12-14-startup-prime.md)。独立空间并行组也能达到约 44 毫秒首请求 TTFT，完整 Ember 未显示稳定额外启动加速。共享空间启动峰值低 12 MiB/卡，请求峰值相同。1197 条请求、792 次独立图 KV 对照通过，插桩已撤，四次 claim 已释放。

2026-12-14 [启动相关工作对照](../strategy/2026-12-14-startup-related-work.md)已写入论文规划。Cairn、IgniteServe、HydraServe 均覆盖部分启动并行机制。六份归档的 20 份 rank 记录均为连续分配。优先验证持久化地址约束下图外算子的安全准备时机。本次只读复核，未运行 GPU 实验。

2026-12-14 [SGLang + Foundry 启动移植](../experiments/2026-12-14-sglang-port.md)。原版到完整移植首条正确结果 32.289→20.088 秒，稳态 −0.06%，相同请求峰值。三对延后等待从权重绑定到首条完成分别省 0.882、0.656、0.653 秒。九组合格，首次设备上下文超预算已修正。实验隔离，原安装和生产代码不变，原预约保留。

2026-12-14 [免预热与逐事件恢复对照](../experiments/2026-12-14-startup-counterfactual.md)。TP4 同归档下 InitPlan 较精简预热省 0.587 秒（9.35%）。三次连续 20 MiB 分配可由区间预留替代，两次对照未测出逐事件恢复的独立速度优势。798 条输出全部匹配，生产源码已还原，原预约保留。

2026-12-14 [启动公平性对照](../experiments/2026-12-14-startup-fairness.md)已完成。Qwen3-32B 同归档仅调整三处等待，TP4 首条正确结果 10.593→5.746 秒，TP2 为 9.547→5.498 秒。13 组 1601 条输出全部匹配，临时等待补丁已撤除，三次 claim 已释放。

2026-12-14 [十桶固定 KV 显存对照](../experiments/2026-12-14-memory-ten.md)。TP4 每卡固定 225 组，保留激活复用，Attention、cuBLAS、图池和权重布局合计实省 2010 MiB/卡，其中 Attention 1280 MiB/卡。主动清空前缀另可释放 7 GiB/卡，仅计空闲期。临时插桩已还原，claim 已释放。

2026-12-14 [本地 64 行默认十桶](../experiments/2026-12-14-default-buckets.md)。新建计划与 SAVE 默认增加 B24、B40、B48，LOAD 省略参数沿用归档布局。TP4 225 组 KV 下旧七桶与新十桶均通过 133 条输出校验，稳态 +8.20%，请求峰值 +8 MiB/卡。保留显式布局和其他局部容量的默认值。GPU claim 已释放。

2026-12-14 将通过 Schema 进一步节省显存、扩充 KV Cache 以提升吞吐的研究列入[未来探索方向 03](../Ember_未来探索方向.md)。保留已验证的优化，暂缓为此开展大规模非 KV 动态驻留改造。

2026-12-14 [额外 KV 容量收益](../experiments/2026-12-14-kv-ceiling.md)。同一 TP4 十桶归档模拟每卡增加 320、896、2048 MiB KV，37→39、42、48 行，等量吞吐 +1.48%、−1.23%、+3.55%。48 行稳态 +3.54%、整批 +5.23%、平均 TTFT −42.20%、平均 TPOT +20.06%。建议优先查 42 行单步成本，按延迟目标控制接纳。未改变服务默认配置。作业已清理，保留预约。

2026-12-14 [同等工作量下的接纳效率](../experiments/2026-12-14-matched-work.md)。错峰 TP4 离线配对，130504 个输入、65536 个输出、64 次更替时保护组快 2.10%。纯 Decode 少 91 步，节省 1.017 秒，混合步多用 0.224 秒。原轻量固定窗口 −2.85%、整批 +1.00% 仍保留。短步单独优化潜力约 0.4%，维持默认接纳，长期吞吐待验证。

2026-12-14 [混合执行成本分解](../experiments/2026-12-14-mixed-cost.md)。错峰 TP4 保护组窗口内提前处理 7 条新请求，多算 14274 个输入 token。稳态多用 1.206 秒，其中净步数变化贡献 0.865 秒。整批少用 0.858 秒。短混合步从 63–65 行变为 67–69 行，差异主要集中在 GEMM。建议先比较同等工作量的两步分块总成本。默认不变，作业已清理。

2026-12-14 [错峰服务两阶段验收](../experiments/2026-12-14-lifetime-service.md)。TP4 225 组 KV 下，生命周期接纳使纯 Decode 峰值 37→49。结合图桶和 FA2 分段保护后峰值 39，相对同版原规则，平均 TTFT −10.78%，整批 +1.31%，稳态 −2.41%，请求峰值持平，零抢占。两项均默认关闭，稳态优先保留原接纳。测试作业已清理，保留既有预约。

2026-12-14 [生命周期感知 KV 接纳](../experiments/2026-12-14-lifetime-admission.md)。先暂停继续调选桶评分。同长 C64 同时到达时，提前接纳只扩大活跃队列，实际 Decode 仍最多 37 行。错开首批到达后，峰值达 47，纯 Decode 步数少 4.96%，但有 1841 步补到 B64。仅 CPU 原型，未改服务。优先评估自然错峰及 B40→B64 的执行代价。

2026-12-14 [TTFT 与排空](../experiments/2026-12-14-ttft-drain.md)。实验入口 `--joint --mean-ttft-ms auto` 以自动容量方案的预测平均 TTFT 为上限，按整批吞吐选 225 组、9 桶。相比原联合规划，平均 TTFT 18.47→15.75 秒，排空 11.88→10.55 秒，整批 −0.28%，稳态 −1.33%，P99 TTFT 增加 0.38 秒。默认不变，claim 已释放。

2026-12-14 [联合规划](../experiments/2026-12-14-joint-decode.md)。TP4 25 GiB，304 个候选中选 193 组 KV、8 桶。相对自动 225 组、9 桶，稳态 +0.63%，整批 −0.47%，请求峰值每卡少 1028 MiB，平均 TTFT 多 2.76 秒。保留实验入口 `--joint`，建议下一步考虑首 token 延迟约束。配对 LOAD 已在有效时段内重做，claim 已释放。

2026-12-14 [SAVE 预测非 KV](../experiments/2026-12-14-non-kv-prediction.md)。TP4 25 GiB，利用 SAVE 快照、schema 和图节点经验增量，误差 +92.291→+0.422 MiB/卡。预测与 LOAD 自动绑定均为 225 组。相比固定 222 组，主批 36→37，稳态 1569.64→1558.80 token/s。保留实验入口 `--schema`，默认不变，GPU 已释放。

2026-12-14 [首次部署预测选桶](../experiments/2026-12-14-decode-forecast.md)。实验驱动 `--forecast` 以 CPU 调度模拟替代历史 LOAD 记录。TP4 25 GiB 预测 222 组 KV，36 行 2961 步准确、20 行差 1 步。两种选桶均为九桶，稳态 1563.73→1565.37 token/s，按持平处理。LOAD 可容纳 225 组，CPU 复算仍选 B24、B40。默认不变，GPU 已释放。

2026-12-14 [启动异常复核](../experiments/2026-12-14-gemm-probe.md)。主机负载降低后，同一直接探测归档 LOAD 从 14.313 秒恢复至 5.359 秒，稳态从 1028.70 恢复至 1568.75 token/s。代码与归档一致，GPU 已释放。

2026-12-14 [SAVE 直接探测 GEMM](../experiments/2026-12-14-gemm-probe.md)。实验驱动 `--direct` 用七桶负载和单层投影得到 B24、B40，跳过稠密模型归档与校准 LOAD。TP4 两份九桶稳态 1018.22→1028.70 token/s，主机负载高，按持平处理。默认不变，GPU 已释放。

2026-12-14 [GEMM 边界与实测耗时选桶](../experiments/2026-12-14-decode-gemm.md)。Qwen3-32B TP4，25 GiB/卡，217 组 KV。两组有效行分段开启。18 桶→自动 9 桶（额外 B24、B40）稳态 1558.38→1562.15 token/s，按持平处理，每卡请求峰值少 22 MiB，归档小 19.59%。复用稠密归档做离线校准，服务默认不变，GPU 已释放。

2026-12-14 [有效行 KV 分段](../experiments/2026-12-14-decode-live-kv.md)。LOAD 可选 `EMBER_DECODE_LIVE_KV=1`，复用已有 FA2 图。Qwen3-32B TP4、235 组 KV、主批 39 用 B40，同归档稳态 1491.55→1543.67 token/s（+3.49%），峰值持平，逐 token 正确。后续该配置累计实验开启。默认关闭，其他配置待验收，GPU 已释放。

2026-12-14 [Decode 跳变归因](../experiments/2026-12-14-decode-nodes.md)。TP4 B41、B49 增量的 95–98% 来自 MLP 和 QKV 投影。4096 token 下 39 条补到 B40 使 KV 两段变一段，慢 1.471 ms，36 条换同样的图仍分两段，快 0.093 ms。建议按归档内核变化和实际 KV 分段选桶。仅诊断，GPU 已释放。

2026-12-14 [四档上下文的 Decode 曲线](../experiments/2026-12-14-decode-context.md)。Qwen3-32B TP4、128–4096 token，B40→41、B48→49 跳升稳定，B39→40 从 −0.122 变为 +1.438 ms。实际 36 行 B64→36 省 2.030–3.792 ms。建议固定有效行数比较 B39、B40 并按长度加权。仅诊断，默认不变，GPU 已释放。

2026-12-13 [B1–B64 解码成本曲线](../experiments/2026-12-13-decode-curve.md)。Qwen3-32B TP4、固定 2560 token，满桶在 B39–B41、B48–B49 跳升。相同请求数下 B36 换图省 3.103 ms，B53 从 B64 换至 B56 仅省 0.092 ms。按实际行数和图大小配对估算，分开处理稳态和尾批。仅诊断，生产默认不变，GPU 已释放。

2026-12-13 [按负载和预算离线选桶](../experiments/2026-12-13-decode-auto.md)。28 GiB/卡保留 321 组 KV，旧记录选出 B56、B24。当前 TP4 C64 固定八桶 → 自动九桶，填充少 74.22%，稳态 1918.75 → 1922.91 token/s，整批 +0.91%，请求峰值 +4 MiB/卡。主批 B53 单步仅快 0.086 ms。保留实验工具，默认不变。GPU 已释放。

2026-12-13 [每四行一档的 Decode 图桶](../experiments/2026-12-13-decode-step4.md)。`--decode-buckets step4` 在局部上限 64 时生成 18 桶。Qwen3-32B TP4 固定 217 组 KV，对比 B36 八桶，稳态 1554.78 → 1554.54 token/s，整批 +0.59%，请求峰值 +26 MiB/卡，Ready +146 ms。收益集中在 B20 收尾。保留可选预设，当前负载推荐八桶。新归档 `decode-step4-20261213/archive-step4`，两组逐 token 一致，GPU 已释放。

2026-12-13 [增加 B36 解码图](../experiments/2026-12-13-decode-b36.md)。Qwen3-32B TP4、25 GiB/卡、217 组 KV，主批 36，七桶 → 八桶稳态 1382.33 → 1555.38 token/s（+12.52%），请求峰值 +2 MiB/卡，Ready +19 ms。两组 133 条逐 token 匹配，零抢占、零捕获。显式 `--decode-buckets 1 2 4 8 16 32 36 64`，归档 `decode-b36-20261213/archive-b36`。保留默认七桶，其他布局待验收。GPU 已释放。

2026-12-13 [显存归因与固定预算对照](../experiments/2026-12-13-memory-attribution.md)。Qwen3-32B TP4 固定 KV 时，attention 共槽实省 896 MiB/卡。固定 24 GiB/卡时，省下的空间增加 28 组 KV，主批量 27 → 32，C64 稳态吞吐提高 3.71%，整批提高 13.35%。五次 SAVE、十次 LOAD 均通过。消融只在显式配置时生效，默认布局与归档兼容性保持不变。GPU 已释放。

2026-12-13 [高到达率外部对照](../experiments/2026-12-13-external-rate.md)。4.44、5.92、7.40 请求/秒时，Ember 默认策略严格达标 271、25、0 条，SGLang 与 vLLM 三档均为 0 条，每组 444 条。Ember 全程输出吞吐比两者中较快的一组分别高 16.3%、52.4%、58.5%。两套外部框架的请求在派发前已全部超过首词预算。GPU 已释放。

2026-12-13 [积压恢复期间穿插解码步](../experiments/2026-12-13-backlog.md)。固定 4.44 请求/秒，积压后穿插纯解码步使两轮严格达标从 267 / 272 增至 308 / 309 条（每组 444 条），第 30 秒后到达的 295 条均达标。C64 稳态 1875.10 → 1875.43 token/s。5.92 请求/秒时仅多达标 3 / 7 条，基本达标减少，全程输出吞吐低约 1.3%。 `--recover-backlog` 默认关闭。GPU 已释放。

2026-12-13 [固定动态 prefill 参数的到达率对照](../experiments/2026-12-13-arrival-rate.md)。Qwen3-32B TP4 固定参数，动态组在 1.48、2.96 请求/秒时全程严格达标率为 97.3%、93.7%。3.70 请求/秒时每秒完成 2.83 条严格达标请求，为实测最高值。5.92 请求/秒时仅 5.6% 达标，7.40 起两组均为零。 4.44 档后段以平均 TPOT 超时为主，7.40 起最后 171 条均在派发前超过首 token 预算。GPU 已释放。

2026-12-13 [Ember 动态 prefill 与历史基线对比](../experiments/2026-12-13-p03-dynamic-prefill.md) · [交互图表](../figures/2026-12-13-p03-dynamic-prefill.html)。Qwen3-32B TP4，同一条含 444 条请求的轨迹，第 150 秒Ember / Dynamic、Ember / Old、SGLang + Foundry、SGLang、vLLM 严格达标 410 / 32 / 28 / 17 / 14 条。两版 Ember 基本达标均为 411 条。对照沿用历史外部数据。

2026-12-13 [动态 prefill 默认启用](../experiments/2026-12-13-default-prefill.md)。符合条件的混合前向默认使用 512 行、TTFT 2000 ms、步耗时估计 100 ms。同归档 Qwen3-32B TP4，444 条持续到达请求严格达标 37 → 416 条。C64 稳态均值 1884.27 → 1877.47 token/s（-0.36%）。 复用原 SAVE。显式传入 `--streaming-prefill-tokens 0` 关闭，单独传入正限额保留固定策略。

2026-12-13 [按首 token 截止时间调整 prefill](../experiments/2026-12-13-deadline-prefill.md)。Qwen3-32B TP4，从固定 512 改成动态限额，就绪后清空同一批 21 条请求由 8.03 秒缩短至 6.34 秒，排空后严格达标 410 → 416 / 444。C64 正反序稳态均值 1880.57 → 1879.16 token/s（-0.075%）。启动期 27 条请求出现超过 100 ms 的出词间隔。在原配置 `streaming_prefill_tokens=512` 上启用 `streaming_ttft_ms=2000`，步长估计 `streaming_step_ms=100`，作为可选策略保留在统一调度路径，当时默认关闭。仅运行时生效。GPU 4–7 本次 claim 已释放。

2026-12-13 [持续到达出词停顿与混合批限额](../experiments/2026-12-13-streaming-prefill.md)。同一份 TP4 LOAD 归档下，444 条持续到达请求的严格达标数从 36 提高到 410（8.1% → 92.3%）。C64 稳态 1874.36 → 1879.85 token/s，未观察到回退。基本达标数 416 → 410，首条达标完成 12.27 → 14.06 秒。在原 TP4 配置上设置 `streaming_prefill_tokens=512`，默认 0。实验已释放 claim。

2026-12-13 [P0-3 从启动到达标服务](../experiments/2026-12-13-p03-service.md)。Qwen3-32B TP4，444 条请求从进程启动起按计划到达。150 秒内 Ember、SGLang + Foundry、SGLang、vLLM 基本达标 411 / 231 / 171 / 173 条，严格达标 32 / 28 / 17 / 14 条。Ember 比 SGLang + Foundry 早 29.65 秒就绪。用同一 Ember LOAD 推迟到第 35.02 秒才放行，150 秒内基本达标数从 411 降至 245，少了 166 条，相当于两系统实测差额 180 条的 92.2%。每卡少给 KV 800 MiB 后，150 秒内基本达标数仍为 411，严格达标数从 32 变为 38。六组输出均匹配，GPU 4–7 本次 claim 已释放。

2026-12-13 [统一并行优化能力](../experiments/2026-12-13-parallel-capabilities.md)。新增项目原则第 9 条。启动、注意力、资源、调度、权重和通信按执行条件复用，查询 /stats 中各 rank 的 stages.optimizations。TP4 短 TTFT 224.23 → 45.85 毫秒。DP2 新归档 capabilities-20261213/archive-dp2 每卡 H2D 减半，Ready 6.186 → 5.247 秒。TP4、TP2、EP4、DP4 和 DP2 的配对 LOAD 共 322 条逐 token 一致，稳态变化均在 ±0.5% 内。DP4 正式 Ready +72 毫秒，请求峰值约 +2 MiB。其他新布局待 GPU 验收。

2026-12-13 [TP2 首请求与出词延迟](../experiments/2026-12-13-tp2-latency.md)。Qwen3-32B C32、47 GiB，提前准备图外操作并启用 TP2 Tensor Core decode。短 TTFT 189.84 → 42.42 毫秒，长 TPOT 38.95 → 30.98 毫秒，稳态 718.58 → 874.84 token/s，Ready 均值 5.130 → 5.141 秒。使用 `tp2-latency-20261213/archive-tc`。混合前向期间间隔 P99 仍约 547 毫秒。缩小预算至 512 可降低尾部但损失吞吐，保留 2048。

2026-12-13 [TP2 统一启动](../experiments/2026-12-13-tp2-ready.md)。H20 Qwen3-32B 两卡，64 槽、C32、47 GiB，旧版 / 新调度关闭启动优化 / 完整版 Ready 为 12.526 / 15.827 / 5.176 秒，稳态 622.44 / 710.46 / 714.96 token/s。新归档 `tp2-ready-20261213/archive-fast`。每组 69 条逐 token 匹配，零捕获和抢占。短请求 TTFT 33 → 191 毫秒，物理 KV 上限 471 → 444 组，后续可定位首请求初始化开销。

2026-12-13 [P0、P1 启动稳定性](../experiments/2026-12-13-load-stability.md)。热页缓存下单组独立 LOAD 各五次，TP4、EP4、DP4 Ready 均值 5.393 / 5.268 / 5.150 秒，变异系数 0.64% / 2.06% / 1.02%。双组同时启动一次 TP / EP 为 8.154 / 8.339 秒。TP4 新配置 5.386–5.656 秒，TP1 5.952 秒，TP2 13.243 秒。TP2 尚缺重叠权重加载和 InitPlan。七组扩展 TP4 在第 16 个 token 有大小写差异，均匹配同配置 SAVE。仅测启动和输出，未改推理代码。

2026-12-13 [TP4 提前导入与 EP4 默认预处理](../experiments/2026-12-13-tp-comm-ready.md)。TP4 C64 沿用原归档，正反序 Ready 均值 5.827 → 5.273 秒，稳态 1880.24 → 1879.49 token/s。权重仅领先图交接 29–115 毫秒。EP4 C16 默认 SAVE 产出 `tp-comm-ready-20261213/archive`，LOAD 6.122 → 5.323 秒，稳态 2331.96 → 2332.89 token/s。已调整本地 EP 空闲入场窗口，最终两组均未拆批。六组输出逐 token 匹配，零抢占、零捕获。

2026-12-13 [EP4 prefill 归档](../experiments/2026-12-13-ep-prefill-init.md)。Qwen3-30B-A3B C16 在同归档下 Ready 6.126 → 5.220 秒，其中 prefill 准备 0.995 → 0.371 秒，CUDA 初始化也快了 0.303 秒。稳态 2318.57 → 2328.87 token/s，两组各 48 条逐 token 一致。新 SAVE 在原 EP 配置上加 `EMBER_EP_PREFILL_AOT=1`，已验收归档 `ep-prefill-init-20261213/archive`。保留完整前向，撤回短前向和集群数复用。

2026-12-13 [TP、EP、DP 统一启动](../experiments/2026-12-13-shared-ready.md)。TP4 C64、EP4 C16、DP4 C16 的 LOAD Ready 均值为 5.775 / 6.075 / 5.118 秒，稳态 1877.73 / 2330.04 / 588.87 token/s。14 组逐 token 一致，零捕获和抢占。TP4、EP4、DP4 分别用 `startup-integration-20261213/` 下的 `archive-tp-v1`、`archive-ep-late`、`archive-dp-v1`，原生库统一改用 `shared-ready-20261213/libember_transfer.so`。保留 TP 模块导入重叠和 DP 自动 NVLink。EP 的现场预热和历史吞吐波动仍待定位。

2026-12-13 [DP4 默认 NVLink 和启动重叠](../experiments/2026-12-13-dp-ready.md)。Qwen3-32B DP4×TP1、C16，本轮已开启 NVLink 的对照组 Ready 5.922 → 5.220 秒，稳态 590.09 → 589.92 token/s，四次 LOAD 逐 token 一致、零捕获与抢占。启动峰值每卡增加 128 MiB，Ready 和请求峰值持平。复用 `startup-integration-20261213/archive-dp-v1`，改用 `dp-ready-20261213/libember_transfer_files.so`，符合条件时自动汇集并重叠加载。最终权重比图交接晚约 0.26 秒。

2026-12-13 [DP4 NVLink 权重汇集](../experiments/2026-12-13-dp-nvlink.md)。Qwen3-32B DP4×TP1、C16，LOAD Ready 均值 8.783 → 5.719 秒，稳态 590.85 → 590.70 token/s。复用 `startup-integration-20261213/archive-dp-v1`，新库 `dp-nvlink-20261213/libember_transfer_vm.so` 配合 `EMBER_DP_WEIGHT_GATHER=1`。每卡 H2D 降至 15.26 GiB，NVLink 补齐 45.77 GiB。正反序各组 48 条逐 token 一致，零捕获、零抢占，Ready 后 NVLink 数据计数无增量。该配置推荐开启，其他配置沿用原路径。

2026-12-13 [统一启动计划与 LOAD 对照](../experiments/2026-12-13-startup-integration.md)。组计划版本 3，旧归档继续可用。新 SAVE 权重索引、提前建模和原生传输接入 EP 与 DP，EP 导出 SM90 专家对象，DP 复用稠密 AOT。EP4 Ready 10.333 → 7.231 秒，DP4 紧凑 10.835 → 9.063 秒，TP4 6.455 → 6.512 秒。稳态分别 −0.22% / −0.24% / +0.14%，逐 token 一致、零捕获与抢占。推荐 h20 `experiments/runs/startup-integration-20261213/` 下的 `archive-ep-late`、`archive-dp-v1` 和原 TP4 归档。新库、开关及约束见[启动计划](interfaces.md#启动计划)。

2026-12-13 [并行架构整合与 LOAD 验证](../experiments/2026-12-13-architecture.md)。统一调度策略、请求/KV 归属、通信容量和后端选择。新归档包含版本 2 执行计划，保留历史归档路径。TP4 原归档 C64 首测 / 复核 1871.3 / 1883.3 token/s，EP4 C16 2434.8，DP4 紧凑 C16 595.0，均逐 token 一致、零抢占和零 LOAD 捕获。八卡 DP2×EP4 与 DP2×(TP4+EP4) 功能验证通过。新归档位于 `experiments/runs/architecture-20261213/final-ep` 和 `final-dp`。混合组持续补入与不等宽子组仍未验收。

2026-12-13 [DP4 长输入与紧凑归档](../experiments/2026-12-13-dp-turnover.md)。Qwen3-32B、DP4×TP1、C16，复用 TP 分块回收、FA2 Tensor Core decode 和 QKV 融合。紧凑组 518.2 → 589.8 token/s，平均 TTFT 4.356 → 2.393 秒，峰值 69811.69 MiB/卡，与历史 SGLang 587.7 持平。吞吐优先组 595.4 token/s。推荐 `dp-turnover-20261213/archive-compact`。四组各 48 条逐 token 一致，零抢占、零 LOAD 捕获。

2026-12-13 [EP4 按请求分片 prefill 与单次归约](../experiments/2026-12-13-ep-local-prefill.md)。Qwen3-30B-A3B C16 长输入，整波合批叠加 `--ep-prefill-dp --ep-one-shot`，LOAD 2335.1 token/s，与历史 SGLang 2333.8 持平。平均 TTFT 0.622 秒，请求峰值 26131.69 MiB/卡。48 条逐 token 一致，零抢占、零 LOAD 捕获。新归档 `ep-local-prefill-20261213/archive-shot`。两项均显式启用，下一步关注异长、持续补入与前缀复用。

2026-12-13 [EP4 正式接入分块与批量 prefill](../experiments/2026-12-13-ep-production.md)。Qwen3-30B-A3B C16 长输入，默认 2048 + pack 为 1685.1 token/s，8208 预算为 1947.3，整波 32768 为 2124.6，距历史 SGLang 低 9.0%。整波平均 TTFT 1.172 秒，峰值 26723.69 MiB/卡，需新 SAVE。混合前向同归档 1938.9，默认关闭。修复 owner 本地 decode KV 被跨 rank 复用的问题。最终四组各 48 条逐 token 一致，零抢占、零 LOAD 捕获。下一步拆解更替段 prefill 注意力、MoE 与归约。

2026-12-12 [源码分层](project.md#源码导航)与[入口迁移](interfaces.md#分布式执行入口)完成。TP 和 EP 共用 `ember.distributed.worker`，DP 按副本复用同一引擎。88 个模块迁入子包，CLI 参数和 `ember-tp-v2` 格式保持不变。四进程 CPU 握手、配置兼容性和 wheel 检查通过。CPU 全套 673 项通过，原有 53 项失败和 19 项错误名单未变。本轮未运行 GPU 负载。

2026-12-12 [TP4 正式路径与反序对照](../experiments/2026-12-12-tp-production.md)。Qwen3-32B TP4、C64、每卡 32 GiB，Ember 两轮稳态 1879.4 / 1881.3 token/s，较 SGLang 高 3.09% / 3.30%，较 vLLM 高 4.39% / 5.54%。三项策略在符合条件的 TP4 上默认开启，复用 SAVE。关闭只需 `optimize_turnover=False`。平均 TTFT 仍慢于 vLLM。115 项 CPU 测试通过，133 条输出逐 token 一致，零抢占、零 LOAD 捕获。GPU 4–7 三次 claim 均已释放。下一步验证从启动到持续服务的达标吞吐。

2026-12-12 [TP4 C64 吞吐定位](../experiments/2026-12-12-tp-turnover.md)。P0-2 差距集中在请求更替。Qwen3-32B TP4、449 组 KV，同归档 LOAD 诊断中按混合查询分布选 FA2、按目标分块回收前缀并筛选物理组，稳态 1704.7 → 1887.6 token/s，平均 TTFT 10.11 → 5.54 秒，平均请求 TPOT 26.82 → 28.55 ms。133 条逐 token 一致。本轮使用实验脚本。七个 claim 已释放。

2026-12-12 [P0-2 外部启动与 C64](../experiments/2026-12-12-p02-external.md)首轮完成。Qwen3-32B BF16 TP4，32 GiB/卡，Ember 热、冷权重首请求 7.631、21.015 秒，最快对应 Foundry LOAD 37.664、46.141 秒。SGLang 预取仅扩展 TP4 适用范围，按研究对照列出。Ember 热 C64 稳态 1692.4 token/s，较稳定版原生 SGLang、vLLM 低 7.1%、5.1%。后续测启动起的达标吞吐。稳定版 SGLang 指定真实 JIT 缓存路径避免重编译。h20 原始记录在 `experiments/runs/p02-20261212/`，7 次 claim 均释放，GPU 4–7 已清空。

2026-12-12 [CUDA 初始化期间提前构建 TP 模型](../experiments/2026-12-12-early-meta.md)。保留显式 `EMBER_EARLY_MODEL_META=1`，Qwen3-32B BF16 TP4 完整累计 LOAD 复用原归档。最晚开始读权重提前 117 / 104 ms，Ready 一次提前 273 ms、反序晚 16 ms，均值 6.841 → 6.713 秒。C64 稳态均值 1678.10 → 1680.66 token/s，四组 133 条输出逐 token 一致，显存相同。通信提前绑定无稳定收益，已撤回。后续优先拆解传输结束时的主机资源释放和跨 rank 等待。GPU 4–7 已清空，本任务 claim 已释放。

2026-12-12 [原生传输 C64 稳态验收](../experiments/2026-12-12-steady-transfer.md)。Qwen3-32B TP4、449 组 KV、128 条 2048 入 / 1024 出，稳态 1674.17 → 1677.64 token/s，整批 1692.21 → 1693.39 token/s。两组均无抢占，逐 token 一致，最满卡峰值相同。单次对照按持平解读。后续性能优化按 [AGENTS 第 8 条](../../AGENTS.md)验证稳态吞吐，发现下降先核查，确认回退则修复或撤回。

2026-12-12 [原生双缓冲权重传输](../experiments/2026-12-12-native-transfer.md)。Qwen3-32B BF16 TP4 同归档反序 LOAD，最慢 rank 权重流水线 3.513 → 1.717 秒，Ready 7.403 → 7.131 秒，首个正确请求 7.862 → 7.598 秒。保留显式 `EMBER_WEIGHT_TRANSFER_LIBRARY`，复用原归档。134 项 CPU 通过，45 条全文一致，正式四组请求显存峰值相同。权重比图提交早 1.57–1.75 秒到齐，后续优先看 norm 与通信初始化依赖。首轮存在约 0.2 秒启动偏差，四项小改动已撤回，GPU 4–7 已清空并释放本次 claim。

2026-12-12 [合并 TP 缓冲区与精简资源规划](../experiments/2026-12-12-packed-tp.md)。Qwen3-32B BF16 TP4 累计 LOAD，Ready 7.855 → 7.408 秒，首个正确 32 token 请求完成 8.311 → 7.886 秒。保留 `--pack-tp-buffers` 和新 SAVE，规划器直接生效。133 项 CPU 测试通过，25 条输出一致，零捕获。最终组最晚权重到齐 6.934 秒，图提交 7.152 秒，下一步拆解 CuTe 绑定和通信准备。单次热缓存，请求至首段多 19 ms，全请求峰值高 28 MiB。提前规划方案已撤回，GPU 4–7 已清空，原预约保留。

2026-12-12 [图外 prefill 离线编译与权重提前传输](../experiments/2026-12-12-first-use.md)。Qwen3-32B TP4 同归档 LOAD，Ready 8.242 → 7.891 秒，首段等待 1413 → 237 ms，首个正确 32 token 请求完成 9.899 → 8.378 秒（−15.4%）。最终三组请求期峰值相同，15 条全文一致、零捕获，47 CPU 通过。保留三项显式开关及新 SAVE，见报告。提前传输后最晚权重到齐 7.305 秒、图提交 7.633 秒，下一步拆通信与执行资源准备。GPU 4–7 已清空，原预约保留。

2026-12-12 [P0-1 启动消融完成](../experiments/2026-12-12-load-init-pair.md)。固定通用并行、提前 H2D 和图集，Qwen3-32B TP4 的常规恢复 → InitPlan → 延后等待，HTTP Ready 11.684 → 8.540 → 7.993 秒，首个正确 32 token 请求完成 11.958 → 10.162 → 9.670 秒（−19.1%）。两轮延后等待分别净省 0.491 / 0.600 秒，传输尾段均与图提交前准备重叠。首轮 C 的请求自身比 A 慢 1.403 秒，优先定位首段内容之前的开销。25 条全文一致，四 rank 零 LOAD capture，42 CPU 通过。实验插桩已撤回，GPU 4–7 claim 已释放，原预约保留。

2026-12-12 [同归档启动流水消融](../experiments/2026-12-12-load-stage-pair.md)。Qwen3-32B TP4，阶段串行 → 完整流水，HTTP Ready 15.134 → 8.466 秒（−44.1%），首个 32 token 请求提前 6.603 秒完成。到所有 rank 开始读权重时已领先 6.012 秒。两组均保留加载器内部双缓冲，页缓存已热，输出一致、零捕获。实验补丁已归档撤下，GPU 4–7 claim 已释放，预约保留。

2026-12-12 [固定 cohort 单图消融](../experiments/2026-12-12-cohort-replay.md)。同归档、193 组 KV，关闭 `2048×16` 重放后吞吐 1569.85→1571.75 token/s，仍高于同期原调度 6.68%。主要收益来自调度，首条内容仍晚约 7.7 秒。三组全文一致、零抢占、零 LOAD 捕获。计量补丁已归档并撤回，四个 claim 已释放，原预约保留。

2026-12-12 [FA3 修复与主动图调度](../experiments/2026-12-12-fa3-graph-scheduling.md)。普通 FA3 同层重复比较差异从 5/8448 降到 0/8448。固定 KV 的冷 C64 下，相对仅修 FA3，按已有 `2048×16` prefill 图轮转使吞吐 1454.73→1520.76 token/s（+4.54%），流式内容间隔 P99 60.60→21.17 ms，LOAD Ready 增加 0.415 秒。纯 prefill 图命中 116 次，混合图 0/11。保留实验开关，默认关闭。

2026-12-12 [Mixed Forward 实测选桶](../experiments/2026-12-12-mixed-tuned.md)。`buckets-v2` 固定 193 组 KV，冷 C64 填充 3481→602 行，峰值 −24 MiB/卡，吞吐 1479.29→1472.65 token/s（−0.45%）。新版 150 个配对回放步隐藏状态一致。普通 FA3 重复调用也能复现差异，内核原因待查。保留实验选项，默认关闭。

2026-12-12 [Mixed Forward 性能分解](../experiments/2026-12-12-mixed-profile.md)。362 个真实混合步配对共省 337 ms，48 行桶贡献 246 ms。中等桶填充抵消精确命中收益。按上轮命中数估计整批省 255 ms，实测 283 ms。FA3 有 3 个 2048 行步的隐藏状态不同，最终文本一致，保留实验开关默认关闭。

2026-12-12 [Mixed Forward 分桶](../experiments/2026-12-12-mixed-buckets.md) 在[单形状图](../experiments/2026-12-12-mixed-backbone.md)上增量扩展。Qwen3-32B TP4 固定 193 组 KV，冷 C64 混合批次覆盖 3.56%→85.54%，吞吐 1470.14→1474.82 token/s（+0.32%），峰值 +66 MiB/卡。两组 LOAD 的 128 条文本一致。分桶默认关闭，合成请求的跨进程 SAVE/LOAD 差异待定位。

2026-12-12 [固定 KV 容量消融](../experiments/2026-12-12-kv-fixed-ablation.md)：Qwen3-32B TP4、24 GiB/卡、冷 C64、128 条 2048→1024，同归档完整累计优化 LOAD 各一次。193→168 组使物理 KV 少 800 MiB/卡，主批 32→27、吞吐 1458.38→1266.68 token/s（−13.14%），两组零抢占、全文一致、零 capture。净差集中在最后 20 条，纯 decode 有效行占比 99.69%→79.52%。验证容量与调度的联动，稳态收益和显存来源待分开验证。GPU4–7 已清空，原预约保留。

2026-12-12 [实验材料收敛](../../archives/experiment-diagnostics-2026-12-12.md)：归档13份未被现行文档引用的历史记录、46个无活动依赖的一次性诊断脚本；本地/服务器11个不同版本分别保存在两份ZIP及逐文件SHA256清单中，双端互备并校验。核心EP/Runtime/固定显存报告、复现入口、生产代码、测试与runs/results保留；无GPU作业。

2026-12-12 [EP 验证报告](../Ember_EP_验证报告.md)：汇总三框架并发、十六槽最终复测及 SGLang + Foundry C4 对照三表；解释累计 LOAD、EP 执行和请求接纳优化。原始实验及限定条件仍见各来源报告；本轮仅整理文档，无新 GPU 实验。

2026-12-12 [EP C4 Ember 与 SGLang + Foundry](../experiments/2026-12-12-ep-c4-ember-foundry.md)：H20 GPU4–7、Qwen3-30B-A3B、EP4/attention DP4、四常驻请求。两组相同四请求预热后，Ember 完整累计 LOAD Ready10.528s、C4 686.195 token/s；SGLang+Foundry LOAD 37.372s、495.045 token/s。Foundry四rank各恢复1个batch1 decode图并在请求期使用；只预热单rank的首轮Foundry C4为212.224，不能代表各rank已预热吞吐。两组身份稳定、GPU4–7进程清空，原reserve保留；数据与版本见报告。

2026-12-12 [EP C4/C16 跟进](../experiments/2026-12-12-ep-c4-c16-followup.md)：修复十六槽 C4 误用四行图，吞吐530.335→646.644；最终代码旧四槽/十六槽同机配对638.989/629.471，仅余1.49%单次差异，四条输出一致。C16 主要受 HTTP 默认5位等待队列影响，16请求分两批八请求；接入队列128位及大突发5→10ms有界接纳后，16条同轮、C16两次1789.486/1784.386，最终配对1806.378 token/s，同时段SGLang复测1802.412，基本追平。完整16批形输出可复现，四rank LOAD零capture；最新相关32 CPU通过。十六行原生小专家候选严重回退已撤回；CuTe tactic调参无收益。现保留图桶、HTTP backlog和自适应接纳，使用原archive-ep16，无新SAVE；GPU claim释放。具体数据与边界见报告。

2026-12-12 [EP十六常驻请求](../experiments/2026-12-12-ep-max-requests16.md)：H20 GPU0–3、Qwen3-30B-A3B、完整累计优化，`--max-batch 16` 以每rank四行attention/KV及全局十六行专家执行，需新SAVE。LOAD Ready10.326s，C1/C4/C16吞吐169.074/530.335/967.080 token/s；原四槽181.352/648.046/676.323，C16提升43.0%、C4回退18.2%。初试发现原生小专家只支持全局四行，修正形状分派后21条输出与旧合格配置逐token一致，四rank零LOAD capture；初试错误结果作废。39CPU与6子测试通过，归档和身份见报告，GPU claim释放。下一步优先优化十六行专家执行，减少C4代价并继续缩小C16与SGLang差距。

2026-12-12 [EP并发三框架补测](../experiments/2026-12-12-ep-concurrency-three-frameworks.md)：H20 GPU0–3、Qwen3-30B-A3B，当前完整累计Ember LOAD Ready10.731s，C1/C4/C16吞吐181.352/648.046/676.323 token/s；SGLang四槽228.994s、185.873/623.170/551.406；vLLM每DP副本四槽62.254s、167.512/533.047/1085.047。容量对照：SGLang十六槽C16=1873.875，vLLM总四槽C16=508.222。Ember当前attention DP最多四个常驻请求，C4领先但C16扩展落后十六槽配置。每组一次、128token/请求，五组全部输出长度正确、身份稳定，Ember四rank零capture；两次claim释放、本任务进程清空。后续优先扩展EP attention DP常驻容量，并保持完整累计优化与新SAVE合同。

2026-12-11 [EP词表分片与受控接纳](../experiments/2026-12-11-ep-vocab-admission.md)：当前GPU0–3完整累计LOAD647.162 token/s，本次SGLang复测621.551，高4.12%。发现首段合批混杂后，采用已有5ms有界接纳窗口：旧词表640.766、分片词表647.162，调度均32token/4请求prefill＋127步decode4；词表受控单项+1.00%，稳定间隔−2.01%，每卡峰值减444MiB至19,291，Ready10.733s。新路径复用TP VocabHead/精确候选归约，decode汇集hidden、embedding保留复制；修正prefill全部rank投影参与。61CPU通过，528token全同、零capture；末层尾段192→71μs。后续须加EMBER_EP_VOCAB_SHARD=1及全部既有累计开关，使用ep-vocab-shard-20261211/archive-vocab-shard-v2；四并发吞吐配置使用 --admission-window-ms 5。SAVE12.033s单列。首组599.563→635.062混入1＋3/2＋2接纳差异，不作为词表独立收益。GPU已清空，无新claim，23:00–次日00:00预约保留。

2026-12-11 [EP decode图外开销优化](../experiments/2026-12-11-ep-decode-host-overhead.md)：GPU0–3完整累计LOAD565.483→586.482→599.547 token/s（+6.02%），528token全同、零capture，Ready10.932s、请求峰值19,735MiB/卡不变；较本日同卡vLLM高12.42%，较SG低3.57%。复用TP pinned输入打包，再按未变物理页表复用SIMT计划；trace图提交前754→202μs、同步8→0.194次，专家计算不变。59CPU及6subtest、28GPU attention边界案例通过。后续须开EMBER_EP_INPUT_STAGING=1、EMBER_EP_PLAN_REUSE=1及原EXECUTION_FUSION/SMALL_EXPERTS等累计能力，使用ep-input-staging-20261211/archive-input-staging；计划复用可单独关闭且沿用该归档。两项专家N16候选无收益已撤回。SAVE11.532s单列。GPU清空、无新claim，23:00–次日00:00 reserve保留。下一步做同上下文整层差距闭合；不将SGLang启动慢作为吞吐解释。

2026-12-11 [EP完整路由融合与原生小行数专家](../experiments/2026-12-11-ep-route-small-experts.md)：GPU0–3累计LOAD514.169→541.683→567.965 token/s（+10.46%），528token全同、四rank零capture，Ready10.928s、请求峰值19,735MiB/卡（少42MiB）。同卡组最新稳定版复测vLLM533.304、SG621.732，当前高6.50%/低8.65%。完整softmax/top8融合精确4136行；原生M16专家最慢分区52.886→42.464μs、四分区逐元素一致。稳定图868→724kernel、6.318→5.562ms，归约到达差21.825→13.365μs；44CPU与4GPU通过。TP Tensor Core attention迁入反而变慢且输出分叉，已撤回。后续测试须开EMBER_EP_EXECUTION_FUSION=1、EMBER_EP_SMALL_EXPERTS=1并用ep_decode_moe v5的archive-small-experts；原生专家默认0保留旧入口。SAVE12.029s单列，GPU清空、无新claim、21–23点reserve保留。下一步重点为专家第一GEMM、图间执行组织，并以同上下文完整decoder层对照SGLang剩余差距。

2026-12-11 [EP组合数值修复](../experiments/2026-12-11-ep-tp-reuse-numeric-fix.md)：GPU0–3，已定位CuTe线程内顺序累加/升序butterfly与RoPE FMA次序差异；共享融合路径对齐算术，并用显式vector8单warp布局恢复性能。完整累计LOAD472.862→514.169 token/s（+8.74%），528token全同，真实48次QKV/96次add-norm及最终logits逐元素相同；HF相对RMSE恢复基线3.606%、top1相同。Ready10.327→11.233s，显存不变，四rank零capture；39CPU及2GPU数值回归通过。组合在此配置已验收，后续测试须显式设EMBER_EP_EXECUTION_FUSION=1并使用v4 archive-tp-reuse-cute-vector8；默认0保留旧入口。SAVE15.944s单列。GPU0–3清空，无新claim，21–23点reserve保留。下一步继续补齐EP尚未接入的资源/prefill图执行机制，并定位剩余吞吐差距。

2026-12-11 [TP/EP结构复核](../experiments/2026-12-11-ep-structural-review.md)：调整优先级。相同输入/tactic的Ember/vLLM专家约53.1μs，最大kernel不等于最大相对差距；SG Triton约38.5μs单独处理。源码确认EP未继承TP ResidualBackbone/add-norm、QKV准备融合、已验收attention签名及operator resources/prefill图流水，主要被fastpath/模型布局资格耦合隔离；TP固定预算优势还包含KV容量/免抢占，当前EP C4不具备同等资源压力。vLLM实际AgRs、确定性CuTe；SG无DeepEP/双批重叠/EPLB，不以泛化特性归因。现runner仅请求前保存profile，下一步先补整步成本、同上下文完整layer对照，再迁入共用执行优化；不继续盲调tile。本轮只读审查/文档，无生产改动、无GPU/claim。

2026-12-11 [EP专家复查与精确归一化融合](../experiments/2026-12-11-ep-moe-followup.md)：保留原softmax、精确求和/div并入单warp top-k，4136行逐元素一致，完整累计LOAD465.432→478.292 token/s（+2.76%），Ready10.128→10.028s，显存不变，528token全同、四rank零capture、51 CPU及19 subtest通过。需v3资源合同与新archive-router-normalized，SAVE13.029s单列。新局部trace第一专家GEMM33.64μs、第二15.86μs；合并分块仅省约0.3μs，两个N128 tile都使最慢分区变慢，均未接入生产。距历史vLLM/SG低10.29%/22.99%，下一步研究第一GEMM少量活跃行执行及精度；GPU清空、claim释放、次日reserve保留。

2026-12-11 [EP decode精确top-k融合](../experiments/2026-12-11-ep-router.md)：保留64行tactic及完整累计优化，融合top-k选择/排序/ID生成，原softmax和归一化保留。各一次LOAD吞吐445.866→464.935 token/s（+4.28%）、Ready10.024→10.030s、请求峰值19,779→19,777MiB/卡，528token全同、四rank零capture；168行路由逐元素一致，51 CPU及19 subtest通过。局部路由20.767→11.136μs；选中项softmax曾达487.464 token/s但输出分叉，已撤回。新v2资源合同与archive-router-exact必需，SAVE12.628s单列。距历史vLLM/SG分别低12.79%/25.14%，下一步优先精确小token专家路径。GPU清空、claim释放、次日reserve保留；原当晚reserve在查询时已被外部取消。

2026-12-11 [EP decode SAVE固化tactic](../experiments/2026-12-11-ep-decode-tactic.md)：保留完整fused prefill、attention DP、设备relay及累计启动优化，64行CuTe decode策略写入现有执行资源合同并生成新SAVE。Qwen3-30B-A3B/H20 EP4，各一次LOAD吞吐362.616→441.963 token/s（+21.88%），启动10.633→10.426s，首次16token0.208→0.182s，请求峰值19,779MiB/卡不变；528token完整输出一致、四rank零capture，51 CPU及19 subtest通过。SAVE准备12.428s单列，不新增LOAD调优；仅两份生产文件改变，自动限定已验收形状，新归档archive-tile64。GPU清空、无新claim、reserve保留。

2026-12-11 [EP 同输入专家对照](../experiments/2026-12-11-ep-same-input-moe.md)：H20 GPU4、真实首层4token固定输入，CuTe0.7.4/0.7.6默认最慢分区均约91.8μs；使用原vLLM缓存T4的64行tactic后均约53.1μs。Ember局部耗时−42.16%，四分区输出逐元素一致，无需升级FlashInfer。SGLang Triton约38.5μs但数值不同。优先将tactic纳入SAVE图规划，再做完整累计配置的新SAVE/LOAD输出及吞吐验收；本轮生产未改。五组各一次、原始输出与身份已存；GPU4–7清空、claim释放、reserve保留。

2026-12-11 [EP 稳定 decode 迟到定位](../experiments/2026-12-11-ep-stable-decode-diagnosis.md)：已有完整fused attention-DP trace拆出76次完整稳定重放、3648层；专家GEMM开始rank间差0.871μs、累计耗时差41.007μs，AllReduce到达差41.568μs，最后rank到达后归约5.811μs。耗时差/到达差相关0.99936；稳定段专家GEMM40.75%、AllReduce13.69%，旧29.3%混入图外长等待。优先定位小token专家计算及rank不均衡；真实张量同输入fixture和对照脚本已准备、CPU检查通过。GPU4–7被其他用户占用，三后端GPU对照未执行，无生产变更、无claim；已有12月12日10:00–13:00 reserve保留。原始trace未含relay，细节与证据见报告。

2026-12-11 [EP 设备 token 接力](../experiments/2026-12-11-ep-relay-throughput.md)：完整 fused prefill + attention DP 的同归档两组各一次 LOAD，`--ep-decode-relay` 使四路128 token吞吐357.430→364.021（+1.84%）和346.564→359.180（+3.64%）token/s；五条输出逐 token 一致、四 rank 零 capture、请求峰值19,779MiB/卡不变。机制复用 TP 设备 token 双缓冲并固定 EP rank 槽位；保留显式运行时开关。Nsight 汇总指出 AllReduce 29.3%、专家 GEMM 32.6%，仍是追平 SGLang/vLLM 的主要方向。通信缓冲区借用两次+2.35%/+0.52%，未见稳定收益，生产增量撤回；原子 fused finalize 与 tile 变体无收益。38 CPU，通过；GPU清空、reserve保留。

2026-12-11 [EP 吞吐机制复测](../experiments/2026-12-11-ep-throughput-followup.md)：此前三框架对照的 Ember 开启 `EMBER_EP_EAGER_PREFILL=1` 以缩短 LOAD，GPU 时间线里专家权重索引与 BF16 copy 合计35.1%。同一 attention-DP 归档关闭该开关、使用完整 fused prefill 后，单次四路128 token吞吐273.726→352.837 token/s，Ready8.622→10.431s。融合 prefill 配置下配对对照：旧 EP/attention DP 吞吐328.001/353.413 token/s（+7.75%），Ready均约10.33s、每卡请求峰值20,065/19,779MiB，五条输出逐token一致、零capture。SGLang/vLLM此前621.068/533.132 token/s，差距仍在。CuTe小 tile 微基准无可测收益，未接入；无生产改动，GPU清空、原reserve保留。

2026-12-11 [EP attention DP 与图内贪心输出](../experiments/2026-12-11-ep-attention-dp.md)：真实 Qwen3-30B-A3B/H20 GPU4–7，纯 EP4 四路各128 token。在已保留启动及 fused 专家优化上，`--ep-attention-dp` 使请求 decode attention/KV/输出归属单 rank，MoE AllGather→本地专家→AllReduce 后取本 rank；batch1 图同一 SAVE/LOAD 恢复。基线/候选 Ready8.420/8.622s、吞吐261.792/273.726 token/s（+4.56%）、请求峰值20,335/20,049MiB/卡；五条输出逐token一致、四rank LOAD零capture。图内贪心输出已接入但无可分辨额外吞吐收益；BF16 ReduceScatter 因输出分叉撤回。Nsight 图节点时间线显示专家权重索引/拷贝及 AllReduce 是后续重点。28 CPU及13 subtest通过，GPU进程清空、既有reserve保留。

2026-12-11 [EP4 三框架对照](../experiments/2026-12-11-ep-three-framework-comparison.md)：Qwen3-30B-A3B/H20 GPU4–7，同机四卡纯EP4、四并发各128 token。Ember 使用 fused decode + eager prefill、现有累计启动优化和同一SAVE归档，LOAD Ready8.526s、吞吐263.731 token/s、Ready/请求峰值19,819/20,335 MiB/卡。SGLang1.0.0缓存就绪 Ready228.309s、吞吐621.068、显存20,392/20,906；vLLM0.35.0缓存就绪65.423s、533.132、39,655/40,169。SGLang首轮吞吐428.612，vLLM首次JIT/下载使Ready461.446s；细节及口径见报告。五组均完成512输出token，Ember零capture；GPU清空，既有reserve保留。启动优势成立，EP长输出吞吐仍有改进空间。

2026-12-11 [EP 数值、启动与长输出验收](../experiments/2026-12-11-ep-three-gaps.md)：新增 `EMBER_EP_EAGER_PREFILL=1`，在既有 `--ep-fused-moe` 及同一 SAVE 归档上使用 BF16 eager prefill、保留 fused decode；默认仍为完整 fused。Qwen3-30B-A3B/H20 GPU4–7 纯 EP4 各一次四并发128-token并采样显存：默认 EP / 完整 fused / 混合的 LOAD Ready 8.221/9.920/8.424s，吞吐80.877/335.152/255.430 token/s，请求峰值显存20,375/20,065/20,337 MiB/卡。相同归档受控消融使 fused Ready10.329→8.525s，四 rank 零 capture；混合固定上下文 logits 与旧 EP 完全一致，首层拆读局部结果与原 EP 逐元素相同。与 HF 同输入首层比较：embedding 全同，RMSNorm 后相对 RMSE 0.288%，MoE 同输入输出差0.236%；全模型差异并非 EP 单独造成。CuTe 磁盘缓存与后台预编译均无启动收益，未保留。17项 EP CPU 检查通过，诊断插桩已撤回，GPU清空、提前claim释放、14:00–17:00 reserve保留。其他模型及 TP+EP 未验收。

2026-12-11 [EP 本地专家 fused MoE](../experiments/2026-12-11-ep-fused-local-experts.md)：`--ep-fused-moe` 以最终交错布局加载专家权重，FlashInfer SM90 BF16 只计算本地路由，保留 Ember 路由、all-reduce 与图归档。Qwen3-30B-A3B/H20 GPU4–7 新 SAVE/LOAD，五条输出与原 EP 全同、零 capture；四并发各16-token聚合输出吞吐60.33→211.09 token/s（3.50倍）、Ready显存每卡−306MiB，但 LOAD Ready8.125→9.924s。故保留为吞吐优先 opt-in，默认 EP 启动路径不变；32 CPU、15 subtests 通过，GPU清空、reserve保留。启动取舍的后续结果见上条。

2026-12-11 [EP4 启动优化](../experiments/2026-12-11-ep-initplan-startup.md)：纯 EP4 接入已有双槽权重流水、独立 `bf16-paged-ep4` InitPlan 与权重传输/图恢复重叠。Qwen3-30B-A3B/H20 GPU4–7 同配置各一次新 SAVE/LOAD，LOAD Popen→Ready 10.519→8.125s（−22.8%），Ready 显存+98MiB/卡；四 rank 零 capture、五条输出与旧 EP 全同。30 CPU、15 subtests 通过；组合收益保留，单项归因未拆分。额外试验跳过 prefill warmup，Ready 7.517s 但首次请求升至1.205s，已撤回该代码。新归档在数据盘 runs，GPU 清空，原 reserve 保留。下一步评估本地专家 fused MoE 以消除非本地路由空算。

2026-12-10 [服务器存储整理](server-workspace.md)：六处旧基线环境及历史 Foundry/vLLM 目录迁至 `/data/nvme2/kanascale`，原路径保留链接并完成 checksum、元数据与环境导入验证；`/home/kanascale` 占用 72.47→21.81 GB。当前 Ember 验收环境、独立测试环境与源码继续留系统盘，避免改变后续性能实验读取路径。迁移清单在数据盘 `Ember/experiments/runs/storage-migration-20261210-cold/manifest.json`；其他账号的 `/tmp` 未动。

2026-12-11 [Qwen3-30B-A3B 实模型 EP4 验收](../experiments/2026-12-10-native-ep.md)：16 个权重分片 SHA256 通过；H20 GPU4–7 纯 TP1×EP4 新 SAVE/LOAD，LOAD Popen→Ready 10.519s、每卡 Ready 19,759MiB、四 rank 零 capture、四并发各16 token 墙钟1.056s。独立 HF BF16 对照五条请求的相同前缀为 13/16、10/16、16/16、11/16、16/16；实模型服务链路通过，严格逐 token 等价未通过，需继续定位 BF16 形状和分片误差。归档 181MiB，实验前后身份一致；claim 已释放，reserve 保留。

2026-12-10 [原生 Qwen3 MoE EP 基线](../experiments/2026-12-10-native-ep.md)：加入专家分片、复制路由、固定形状 top-k 执行与现有 all-reduce 合并，沿用 Ember SAVE/LOAD。TP4+EP4 与纯 TP1+EP4 均在 H20 GPU0–3 的小型同结构模型上完成 SAVE/LOAD，LOAD 6.394/5.516s、请求与单卡全专家输出一致；四卡算子 CUDA Graph 重放一致，官方30B checkpoint 18,867 个键名全匹配。37 CPU、18 subtest 通过；原预约保留。

2026-12-10 [原生 DP2/DP4 启动验收](../experiments/2026-12-10-native-dp-startup.md)：新增 Ember `--dp-size` 副本并行启动、独立 GPU/调度/KV/归档、按在途请求数分发、全局 CPU 规划与 tokenizer 导入重叠。Qwen3-32B BF16/H20、TP1/副本，开启适用累计优化且关闭权重打包；GPU0–1 DP2 LOAD Ready9.124s，GPU0–3 DP4新SAVE17.842s、LOAD Ready11.030s，显存各68,365MiB，四并发32-token输出与参考一致、每rank零capture。18 CPU通过，最终归档281MiB；GPU0–3清空、reserve保留。

2026-12-10 [TP1 累计 prefill 优化 LOAD](../experiments/2026-12-10-tp1-full-optimizations.md)：在现代单卡 Runtime 上接入 operator resources、prefill/decode 并发、worker 准备、prefill 持久化图/页尾图及 InitPlan 前移、QKV 融合、KV 裁剪、合批、首 token relay 和 mixed forward；权重打包关闭。同源码原配置→累计配置各一次 HTTP LOAD Ready 9.521→8.422s（少11.5%），显存67,787→68,365MiB，归档27→71MiB。四并发32-token参考全同、LOAD零capture、12 CPU通过；新SAVE15.735s。显式开关及新归档保留，GPU0进程清空、预约保留。

2026-12-10 [TP1 接入现代 worker Runtime](../experiments/2026-12-10-tp1-modern-runtime-startup.md)：Qwen3-32B BF16/H20 GPU0/TP1，新TensorParallelEngine单rank本地collective加InitPlan、tokenizer/提前CUDA/meta/权重流水及精确CuTe，独立新SAVE后HTTP LOAD Ready9.429s，对旧单卡Engine LOAD22.175s少12.746s（57.5%）、Ready显存67,787对67,815MiB。16-token请求与旧路径一致，另四条并发32-token输出与TP4参考全同、batch2/4命中、LOAD零capture；39项CPU通过。CLI单卡默认新路径，旧路径用`--legacy-single-engine`；GPU0进程清空，原预约保留。

2026-12-10 [单GPU四组启动对照](../experiments/2026-12-10-single-gpu-startup-four-way.md)：Qwen3-32B BF16/H20 GPU0/TP1/context4096/最多4并发，h20同机每组一次Popen→HTTP Ready：Ember单卡Foundry LOAD22.175s/Ready67,815MiB、SGLang1.0.0原生72.302s/67,980MiB、vLLM0.35.0原生71.709s/81,609MiB、SGLang+Foundry LOAD38.408s/67,986MiB。四组16-token请求文本一致；Ember及Foundry组各恢复3图，SAVE耗时另计。单卡Ember仍走早期Engine/Foundry路径，不代表TP4原生Runtime优化在TP1生效。GPU0清空，原预约保留，额外预约已取消。

2026-12-10 [两项启动优化默认开启](../experiments/2026-12-10-runtime-startup-default-on.md)：`EMBER_MODEL_META_PREWARM`与`EMBER_EXACT_CUTE_NORM`保留开关、默认1，显式0可分别关闭；依赖的`EMBER_EARLY_CUDA_INIT`亦默认1、可关闭。精确CuTe仅自动选择已验证Qwen3-32B BF16/TP4/H20签名，默认SAVE使用`norm_dispatch` v2；旧v1归档LOAD需exact=0或新SAVE。无三个变量新SAVE/HTTP LOAD Ready8.121s，单关meta9.326、单关CuTe8.721、双关9.934s；四组输出/显存一致、四rank零capture，36 CPU通过。上一轮六轮数据已证明两项Ready收益方向均6/6为正、无稳定请求期回退。本任务GPU进程清空，14:00–17:00既有预约保留。

2026-12-10 [两项启动开关六轮稳定性](../experiments/2026-12-10-runtime-startup-switch-stability.md)：Qwen3-32B TP4/GPU0–3，固定其余优化，meta预热与精确CuTe按00/10/01/11四组做六轮24次HTTP LOAD，前四轮平衡顺序。Ready中位9.777/8.875/9.225/8.223s；同轮配对meta独立省0.903–1.052s、CuTe独立省0.505–0.652s、两项合开省1.703s，以上比较均6/6轮更快。交互量4/6轮为正、范围−0.611至+0.600s，无稳定协同；首次请求和四请求吞吐正负交错，无稳定回退。全部输出一致、四rank零capture、显存一致，源码/Runtime/归档身份前后稳定。两项保留可组合显式入口，当前配置建议合开；GPU进程清空，14:00–17:00既有预约保留。

2026-12-10 [原 CuTe norm 函数精确绑定](../experiments/2026-12-10-runtime-exact-cute-norm.md)：在 meta 预热等已启用流水上，`EMBER_EXACT_CUTE_NORM=1` 直接绑定安装包中原 CuTe RMSNorm/fused-add 函数，SAVE 将原函数源码 SHA 与绑定方式写入 `norm_dispatch` v2，需新归档。Qwen3-32B TP4/GPU0–3，同源码同旧归档 HTTP Ready 8.729→8.021s；新 SAVE／LOAD 对照8.831→8.226s（少0.605s），首次1.729→1.799s、四请求420.00→414.16 token/s，显存相同。两宽度算子原始字节逐位一致、首次和四请求文本一致、四rank LOAD 零capture、32 CPU通过。保留显式opt-in，未默认开启；本任务GPU进程清空，14:00–17:00既有预约保留。

2026-12-10 [Runtime关键路径与机制尝试](../experiments/2026-12-10-runtime-critical-path-exploration.md)：Qwen3-32B TP4/GPU0–3，meta预热后的模型物化中 `PreparedNorm` 约1.586s，权重到Ready仍约3.5s。逐项同机HTTP LOAD试了映射权重视图、norm导入提前、双/四槽host流水、SAVE二进制直接绑定及原后端延后绑定：均无可保留的端到端收益；直接JIT后端输出不一致，其余成功组输出/零capture/显存通过。候选生产改动均撤回，只保留上一轮`EMBER_MODEL_META_PREWARM=1`及显式阶段诊断计时。下一步针对原CuTe DSL后端的精确SAVE/轻量LOAD绑定，避免改变图/数值；GPU进程清空，14:00–17:00既有预约保留。

2026-12-10 [CUDA等待窗口内预热模型元数据](../experiments/2026-12-10-runtime-meta-prewarm.md)：`EMBER_MODEL_META_PREWARM=1`在已有提前 CUDA primary context 的线程并行窗口里触发 PyTorch meta 模块首次初始化。Qwen3-32B TP4/GPU0–3，同源码同归档各一次 LOAD，直接引擎 Popen→Ready 9.277→8.637s（少0.640s），HTTP `/health` 9.625→8.723s（少0.902s）；HTTP首请求与四请求吞吐基本持平、显存不变，输出一致、四rank七图、零capture、35 CPU通过。保留显式入口。直接字节复制权重 staging 回退，已撤回；GPU进程清空，13:22取消13:00–14:00预约，14:00–17:00预约保留。

2026-12-10 [CUDA primary context 与 worker 导入重叠](../experiments/2026-12-10-runtime-early-cuda-context.md)：在四线程服务/八线程权重＋早期H2D流水上，worker接收配置前由独立线程保留CUDA primary context，与Python/PyTorch导入并行；主线程使用CUDA前join、关闭后release。同源码同归档直接引擎LOAD Popen→Ready 10.656→9.436s（少1.220s），HTTP `/health` 11.026→10.122s（少0.904s），候选HTTP定位复测9.924s。四rank七图、输出一致、零capture、显存/四请求吞吐持平；首次HTTP请求单次偏慢，已记录复测。保留 `EMBER_EARLY_CUDA_INIT=1` 显式入口，35 CPU回归通过。GPU进程清空，新增05:00–06:00 UTC及后续预约保留。

2026-12-10 [权重加载期/服务期 CPU 线程分离](../experiments/2026-12-10-runtime-phase-cpu-threads.md)：在既有四线程＋早期H2D流水上，仅权重阶段设8线程、Ready前恢复4线程，同源码同归档单轮Popen→直接引擎Ready 10.954→10.756s（少0.197s），rank0 host拷贝1.772→1.236s。HTTP基线首次异常、定位复测11.429s，对应候选11.133s（少0.296s）、四请求吞吐416.45→415.20 token/s；输出全同、四rank七图、零capture、显存不变，35 CPU通过。保持 `EMBER_WEIGHT_CPU_THREADS=8` 显式opt-in；8线程贯穿服务的请求吞吐下降、meta/CUDA并行构建基线异常且模型阶段无收益，均未保留。GPU进程清空，原预约保留。

2026-12-10 [LOAD 权重 H2D 与资源准备流水](../experiments/2026-12-10-runtime-weight-transfer-overlap.md)：在四线程权重管线上用独立stream单传输线程提前消费双槽，图恢复后等待事件再Ready。Qwen3-32B BF16 TP4/GPU0–3同源码同归档各一次LOAD，Popen→Ready 11.608→10.961s（−5.6%），rank0生产者等槽2.054→0.269s；首次请求/四请求吞吐及Ready显存持平，四rank七图、输出全同、零capture，35 CPU通过。Driver争用使图恢复窗口0.181→0.329s，但净收益保留为显式 `EMBER_WEIGHT_TRANSFER_OVERLAP=1`；通信后再启动H2D无收益已撤回。GPU进程清空，原预约保留。

2026-12-10 [LOAD 权重 CPU 线程控制](../experiments/2026-12-10-runtime-weight-cpu-threads.md)：Qwen3-32B BF16 TP4/GPU0–3，同源码同归档各一次直接引擎 LOAD，仅将 worker PyTorch CPU 线程从默认90限制到4，Popen→Ready 14.468→11.840s（−18.2%），rank0 host 权重拷贝3.976→1.393s；输出逐token一致、四rank七图、零capture、Ready显存不变。保留显式 `EMBER_WORKER_CPU_THREADS=4`；pageable直传和NUMA绑定无收益已撤回。GPU进程清空，原预约保留。

2026-12-10 [四组启动与请求指标](../experiments/2026-12-10-four-runtime-startup-metrics.md)：Qwen3-32B BF16 TP4/GPU0–3，同机 HTTP Popen→Ready、32-token 首次请求、4×32-token 吞吐和 Ready 四卡显存，Ember 14.854s/1.746s/428.37 token/s/70,612MiB，SG1.0.0 132.855s/21.940s/208.65/126,240MiB，vLLM0.35.0 51.736s/0.269s/420.90/127,604MiB，上游SGLang+Foundry0.1.0 LOAD 36.199s/0.336s/207.81/134,184MiB。Foundry四rank各恢复7图；同版本原生诊断启动38.512s、吞吐209.06，单次LOAD的2.313s差值未构成稳定收益。完整最新版nightly wheel因h20 glibc2.35不可安装，Foundry组用官方main源码及SG1.0.0原生扩展；数据和边界见报告。GPU进程清空，预约保留。

2026-12-10 [tokenizer与worker启动重叠](../experiments/2026-12-10-tokenizer-worker-overlap.md)：在两项InitPlan上复用同一非打包归档，GPU0–3各一次LOAD，先派发worker再加载tokenizer，Popen→Ready 18.340→13.805s（少4.535s、24.7%）；首次请求0.652→0.647s，四请求吞吐313.913→314.127 token/s、Ready及请求后显存不变。四rank七图、输出逐token一致、零capture、27 CPU通过；保持显式入口，未默认启用，预约保留、本任务GPU清空。此前[权重打包](../experiments/2026-12-10-rank-weight-packing.md)继续仅opt-in，四rank权重文件及清单已清理约61.03GiB，图归档及证据保留。

2026-12-10 [SAVE打包rank-local权重](../experiments/2026-12-10-rank-weight-packing.md)：在已验证的两项InitPlan上，GPU0–3同Qwen3-32B TP4各一次新SAVE/LOAD：Popen→Ready 18.873→18.463s（少0.410s），rank0权重就绪提前0.350s，请求后显存相同；SAVE增加约15.3s并写出约61.03GiB四rank产物。SGLang1.0.0独立启动235.873s；三组首次与四请求token ID一致，Ember零LOAD capture、23 CPU通过。保留显式实验候选，不默认启用；SGLang采样器异常后仅补跑该组，证据及比较口径见报告。本任务GPU进程清空，现有0–3预约保留。

2026-12-09 [权重预取槽数消融](../experiments/2026-12-09-weight-prefetch-slots.md)：在两项已验证InitPlan上，Qwen3-32B TP4/GPU4–7仅将64MiB host pinned槽数每rank 2→8，各一次LOAD；Popen→Ready 18.676→18.612s（少0.064s），rank0权重流水线6.577→6.754s，每rank多384MiB pinned host内存，首次及正式输出相同、零capture。无明确启动收益，已撤回增量，保留原两项优化；相关CPU通过，claim释放、GPU清空。下一步针对LOAD的约4.43s CPU权重准备，评估SAVE生成rank-local打包产物。

2026-12-09 [prefill初始化前移至SAVE](../experiments/2026-12-09-prefill-init-pipeline.md)：在已验证的非fused decode InitPlan上累积，LOAD以当前进程FlashInfer planner绑定替代小采样及预算诊断prefill前向。Qwen3-32B TP4/B64/context4096、GPU4–7同源码新SAVE/LOAD各一次：Popen→Ready 19.920→18.277s（少1.643s），首次单请求0.311→0.627s，Ready＋首请求仍少1.327s；四请求吞吐316.631→317.252 token/s仅作观测，Ready后每卡少40MiB。四组输出逐token一致、四rank七图、零capture、候选零prefill warmup forward；25 CPU通过。曾因进程内planner未绑定失败，修复后通过；保留小采样预热只少0.373s启动，已撤回并恢复成功候选SHA。新方案仍需显式环境入口及新SAVE，未推广；GPU清空、claim释放、既有预约未改，边界见报告。

2026-12-09 [非 fused Runtime 启动流水线](../experiments/2026-12-09-runtime-startup-pipeline.md)：Qwen3-32B TP4/B64/context4096，沿用原执行优化和Runtime v4；仅将SAVE初始化事件重放用于非fused LOAD，并复用提前启动的CPU权重生产者。GPU4–7同工作区两组各一次新SAVE/LOAD：Popen→Ready 21.258→20.252s（少1.006s、4.73%），rank0 decode warmup 3.364s→零前向，权重流水线5.560→7.240s；Ready后NVML每卡多38MiB。四组首次和4×32正式输出逐token一致，四rank七图、LOAD零capture通过；正式吞吐310.442→314.585 token/s仅作单轮观测。候选以实验环境变量开启，未推广；claim已释放、GPU4–7清空，原预约未改，证据与适用范围见报告。

2026-12-09 [多预算高负载矩阵完成](../experiments/2026-12-09-fixed-memory-matrix.md)：24/28/32GiB × C32/C64/C128 × Ember/vLLM0.35/SG1.0，共27正式单元、4608请求，输出/回分词、raw SSE/NVML、预算、零capture及跨组生产身份全部通过。24GiB吞吐对vLLM领先8.3–19.7%、对SG领先10.8–22.1%；28GiB C128领先5.1%/5.6%；32GiB C64落后5.5%/8.0%，32GiB C128基本持平。Ember九点完成P99均低于vLLM，但八点平均TTFT更高；显存优势是条件收益。C32/C64为128条2048/1024，C128为256条3072/1024压力档、服务端仍max_batch64。证据runs/fixed-memory-matrix-20261209及fixed-memory-stress-20261209，本地轻量证据已同步；仅实验driver/文档改动，生产实现不变。用户最新要求实验结束释放预约：GPU0–3已清理，13–14预约13:48取消、14–15预约14:35取消，14:37核实本任务无有效分配。下一步优先定位宽松预算下的mixed执行、图覆盖和接纳策略，详细边界见报告。

2026-12-09 [固定24GiB三框架结果复核](../experiments/2026-12-09-fixed-memory-comparison-results.md)：用户已完成C64/2048输入/1024输出，离线raw SSE/NVML复算通过。Ember/vLLM0.35/SG1.0吞吐1505.398/1313.549/1216.622，Ember领先14.61%/23.74%；各卡峰值均≤24GiB。最终KV6.031/5.375/4.311GiB，Ember主decode批32、无抢占，vLLM记录13次抢占及12条秒级停顿，SG主要22/20批。Ember完成P99和内容间隔P99更低，但平均TTFT17.337s仍慢于vLLM15.641s，SG典型间隔更短。192请求全文/回分词与历史前缀、身份/零capture通过；修正原结果误含请求期的startup峰值。无新GPU运行或源码改动；SG图配置与单轮归因边界见报告。

2026-12-09 [固定显存三框架对照方案](../experiments/2026-12-09-fixed-memory-comparison-plan.md)：仅文档、待用户执行。每卡实际服务期NVML上限24GiB，Qwen3-32B TP4、冷C64/2048输入/1024输出；Ember与执行当天最新稳定vLLM/SG各一次正式波次，另各一次32输出短容量校准。复用benchmark通用prepare/run、raw SSE及NVML采集，比较容量、吞吐、TTFT、完成和流式尾延迟；不把相同比例当相同显存，不强制相同KV容量。方案说明启动峰值/预算合规及现有runner限制，本轮未分配GPU、未启动服务、未改源码或环境。

2026-12-09 [显存余量转KV与吞吐](../experiments/2026-12-09-kv-capacity-throughput.md)：新增LOAD物理预算覆盖，复用融合归档与固定VA，默认0继承原预算。Qwen3-32B TP4/GPU0–3、冷C64/2048输入/1024输出，两组保留2048整批预算＋mixed，各一次LOAD，预算24→32 GiB：吞吐1398.996→1785.582（+27.63%）、平均TTFT17.924→9.763s、请求P99 46.839→36.684s，实际峰值24.498→29.746GiB/卡。容量推迟1052→0、decode主批36/28→64、prefill批151→65，同等token量无重算；流式P99 191.625→323.243ms，均值17.122→25.953ms。保留显式吞吐配置，未修改默认预算。64CPU、128请求、跨组全文/回分词ID、历史前缀、零capture和原始数据复核通过；服务器主工作区运行，claim已释放、原预约保留。此前TTFT/mixed等待方向按用户要求暂停；本轮不是外部框架对照，边界见报告。

2026-12-08 [mixed执行批次与decode等待](../experiments/2026-12-08-mixed-quantum-c16.md)：在已保留总预算2048＋mixed上，尝试仅decode就绪时把联合预算降至1024。C16各一次LOAD，内容间隔P99 263.334→143.335ms、平均TTFT704.548→679.674ms，但吞吐919.641→884.463（−3.83%），请求完成P99增加88.825ms；长间隔次数23→53，mixed批3→6。两组首批均16请求、图命中均0、显存不变。未保住吞吐，已撤回本轮增量，保留上轮整批预算＋mixed与全部实验。83 CPU、32输出、零capture、raw/NVML复核及115份恢复后源码哈希通过；GPU清理、reserve保留。停止盲目缩预算，后续关注decode与长prefill的执行依赖。

2026-12-08 [整批token预算与mixed前向](../experiments/2026-12-08-token-budget-c16.md)：保留融合和4ms接纳，新增运行期总预算2048，允许单prompt跨越chunk128，并与已有mixed前向合批；复用原归档、无新SAVE。C16各一次LOAD平均TTFT1064.747→709.082ms，吞吐902.407→917.437（+1.67%），请求完成P99减少34.667ms；但内容间隔P99 29.237→263.408ms，长间隔集中入场。两组首次均接纳15条，与历史16条/932.231波次不同；prefill批6→4、混合3批，稳定decode持平，显存不变。80 CPU、32条输出、零capture及raw/NVML复核通过，115份源码一致，GPU清理、reserve保留。保留默认关闭候选：原融合归档＋接纳4ms＋`--ember-batch-token-budget 2048 --ember-mixed-forward`；尚未达到同时保住流式尾延迟的目标。

2026-12-08 [平均TTFT与prefill小组推进](../experiments/2026-12-08-ttft-cohort-c16.md)：诊断确认prefill GPU约91%为GEMM，采样批主机提交非主要差距。保留融合＋4ms接纳，尝试优先推进4请求工作集及512 mixed预算，各一次C16 LOAD：平均TTFT1068.370→740.212ms，但吞吐923.095→881.414（−4.52%）、内容间隔P99 10.783→78.826ms，请求完成P99增加106ms。稳定段P99持平，回退集中入场；未满足联合目标，已撤回本轮增量，保留此前优化和冻结候选。81 CPU、32正式输出、零capture及原始SSE/NVML复核通过；GPU清理、reserve保留。

2026-12-08 [最新vLLM同机C16复核](../experiments/2026-12-08-current-vllm-c16.md)：GitHub/PyPI确认最新稳定版0.35.0，本机已安装，无需升级。当前Ember融合归档＋4ms接纳窗口，对vLLM同512/128 C16各一次新进程，吞吐932.231/896.124（Ember +4.03%）；平均TTFT1059.848/754.807ms，仍落后305ms。TTFT P99 1060.373/1130.933ms、请求P99 2195.140/2284.949ms；内容间隔P99 10.261/209.275ms，但全部首token后为9.929/9.841ms，长间隔差异集中入场。32条输出、零capture、raw SSE/NVML重算、源码身份通过；GPU清理、reserve保留。当前C16吞吐超过本轮vLLM，不能称所有指标或负载均已追平。

2026-12-08 [空闲接纳与prefill合批](../experiments/2026-12-08-admission-coalescing.md)：在decode通信融合上，HTTP复用一次分词结果，新增仅空闲时生效的固定截止接纳窗口；已有decode不等待。同512/128 C16、同融合归档各一次LOAD，吞吐899.380→932.622（+3.70%），prefill批10→4、图覆盖5120→6144；内容间隔P99/最大39.025/39.946→10.241/11.708ms，稳定P99持平。平均TTFT1007.886→1059.422ms，但TTFT P99 1143.986→1060.063ms；显存不变。4ms窗口实际0.904ms凑齐16请求。81 CPU、32条输出、零capture及原始计时重算通过；115份源码一致，GPU已清理、预约保留。实现保留，窗口默认0；后续沿用配置须指定 `--ember-admission-window-ms 4` 和 `decode-reduce-norm-c16-20261208/archive`，无需新SAVE。

2026-12-08 [decode通信与归一化融合](../experiments/2026-12-08-decode-reduce-norm.md)：当前vLLM轨迹确认MNNVL融合，而旧对照关闭了融合。已接入Ember原生资源/SAVE/LOAD，`decode_reduce_norm`默认关闭、需新SAVE。C16 HTTP各一次LOAD吞吐882.339→880.869（持平），decode中位间隔9.421→8.864ms；prefill批次7→14。固定16请求同批入场另各一次LOAD，4批prefill/8192token/127步decode均相同，吞吐903.206→928.075（+2.75%）；P99 10.065→10.697ms、最大13.623→18.434ms（首→第二token）。每卡增加510MiB，LOAD21.202→21.472s。57 CPU、SAVE七桶、64条输出与LOAD零capture通过；115份源码一致，GPU已清空、预约保留。保留融合候选；下一步优先请求接纳与prefill合批一致性，不以固定入场结果替代HTTP跑分或宣称已追平vLLM。

2026-12-08 [大合批图覆盖与预算复核](../experiments/2026-12-08-prefill-shape-c16.md)：诊断确认完整chunk的11/15请求缺图。补齐1–16请求图后覆盖2048→4864token，但同C16各一次LOAD吞吐865.771→860.310（−0.63%）、每卡多374MiB、LOAD引擎启动多3.266s；已撤回三个生产文件增量，候选/归档/测试保留。恢复上轮16请求归档后，mixed预算0→512另各一次LOAD，861.234→874.629（+1.56%），显存不变；最大内容间隔44.069→85.911ms集中入场，窗口内无新Triton缓存。512仅保留已有吞吐优先入口，默认0，未叠加到主线。CPU/输出/零capture及原始计时复核通过，GPU清空、预约保留；下一步优先量化decode通信/归一化融合，暂停仅扩图或加预算。

2026-12-08 [执行路径对齐与大合批](../experiments/2026-12-08-framework-parity-c16.md)：借鉴SG mixed前向和vLLM token预算机制，统一mixed修正请求期采样kernel特化后吞吐+0.59%，保留默认关闭；跨请求容量4→16、新SAVE后同512/128 C16各一次LOAD，851.325→870.548 token/s（+2.26%），整体间隔P99 39.042→29.894ms，每卡峰值17.633→17.873GiB。新归档在`experiments/runs/wide-prefill-c16-20261208/archive`，默认4兼容旧归档，两项未组合。111项CPU、完整输出与零capture通过；纯decode尾部未全面改善，下一步按批次形状定位大合批图覆盖下降。同卡新版SG1.0.0/vLLM0.35.0为798.124/882.353，Ember分别+9.07%/−1.34%；vLLM平均TTFT仍领先。LOAD引擎启动19.753→21.538s，代价已记录。新vLLM独立环境启用、旧0.34保留；所有claim释放、预约保留。

2026-12-08 [mixed prefill C16 LOAD](../experiments/2026-12-08-mixed-prefill-c16.md)：用户授权改用GPU0–3，同512/128 C16各一次LOAD，预算0→256吞吐838.687→850.515（+1.41%），平均TTFT1079.31→1039.62ms，显存均17.633GiB/卡。间隔P95/P99持平，最大46.06→53.02ms；长停顿集中在入场混合阶段。prefill批21→19、采样批9→7，但图覆盖均12次512×4/6144token，未兑现提高图命中的假设。不扩预算512，保留候选默认0及诊断，下一步优先采样prefill与decode共同等待。32条输出/流审计、零capture、原始SSE/NVML重算通过；设备参数化31CPU通过。claim已释放、预约保留，证据在服务器主目录，细节见报告。

2026-12-08 [mixed prefill 独立预算与形状诊断](../experiments/2026-12-08-mixed-prefill-cpu.md)：已在服务器主目录实现，95 项执行/调度及 30 项 benchmark CPU 检查通过。新增 runtime-only `mixed_prefill_tokens`，上限为既有 512 行容量；合成 mixed 调度中 191/176 行碎片可变为已有 256×2/512×4 图形状，decode 选择、relay、轮转及页压力输出检查通过。当前 LOAD compatibility 对各预算一致；profile 补规划耗时/形状原因，benchmark 补候选参数和 final 证据。用户暂停 GPU，未运行 GPU，候选默认 0、收益未知；下一步 GPU 可用后先 C16 基线/256 各一次 LOAD，检查吞吐与 decode 尾延迟，详见记录。

2026-12-08 [三框架C16实际显存](../experiments/2026-12-08-benchmark-memory-c16.md)：同512/128 C16、TP4各一次，Ember/SG1.0.0/vLLM0.34.0吞吐850.87/796.51/895.58 token/s。NVML整卡请求峰值四卡平均17.633/35.383/39.197 GiB，Ember分别少50.17%/55.02%；后1s/3s均保持峰值占用。48条输出一致、零capture、30项CPU与采样重算通过，生产身份未变。新增`--sample-memory`、20ms采样及精确请求窗口；GPU已清理、reserve保留。包含不同KV预算/预留策略，非同容量极限比较。

2026-12-08 [最新稳定版C16对照](../experiments/2026-12-08-benchmark-latest-c16.md)：SG1.0.0/vLLM0.34.0独立安装并保留旧基线。沿用512/128 C16、TP4；SG首次使用240.05 token/s、TTFT7.09s出现异常，原样新进程复核800.82/1.12s；vLLM885.54/0.78s。Ember沿用849.41，对SG复核+6.07%、对vLLM−4.08%；内容间隔P99为Ember39.47/SG133.29/vLLM208.66ms。新增48条输出一致、raw计时复核、29项服务器CPU检查通过。默认compare核实最新稳定版，旧版只显式复现；GPU已清理、reserve保留。首次使用记录保留，非稳态或等资源排名。

2026-12-08 [AIPerf均衡C16跑分](../experiments/2026-12-08-benchmark-balanced-c16.md)：Qwen3-32B/TP4，512输入/128输出，16请求C16，三框架各一次。Ember/正常SG/vLLM输出吞吐849.41/804.28/898.08token/s；Ember对SG+5.61%，对vLLM−5.42%。TTFT均值1058/1105/751ms，内容间隔P99为39.5/132.8/208.7ms。48条输出与历史参考逐token一致、raw计时复核通过、Ember零capture；GPU已清理，reserve保留。共用compare入口已加入；本轮只代表短批次，非稳态/等显存/启动性能排名。

2026-12-08 [benchmark真实验收](../experiments/2026-12-08-benchmark-validation.md)：26项CPU检查通过，真实AIPerf正常流通过、HTTP200空流/流内错误均拒绝；新增raw SSE独立检查DONE/finish_reason/usage/首内容TTFT。Qwen3-32B TP4，128输入/128输出C1，Ember LOAD、正常SG、vLLM0.33各一次全部通过，输出文本及token ID与历史参考一致，Ember零capture；raw TTFT与AIPerf一致。旧runner继续负责SAVE/LOAD及模型微基准，新入口仅补服务压测。GPU4–7已清理、无新claim、原reserve保留；本轮协议联调不作性能排名。

2026-12-08 [comparison-v2结果复核](../experiments/2026-12-08-comparison-v2-results.md)：52单元完成，3707次负载/预热请求及52次canary通过，正式输出跨框架逐token一致。相对正常SG，Ember同步10场景4项吞吐领先，短C1−8.00%、长C1−11.39%、mixed−13.95%，长C16近似持平；LOAD18.919秒，实际显存与出词平稳性优势保持。持续到达高档基本SLO达标259/334（SG334/334），严格最大ITL≤100ms达标259/334（SG49/334）；75条TTFT失败全部是2048输入。优先改进decode间隔约束下的长prefill推进，再查正常SG通信/融合带来的decode差距。本次仅离线分析，无新GPU实验；口径及未完成验收见报告末段。

2026-12-08 [统一 benchmark 体系](../../benchmarks/README.md)：固定 AIPerf 0.14.0，新增原生 Ember OpenAI Completions 适配与三框架共用的数据准备/计划/执行/报告；历史七场景、长 decode 和持续到达配置已冻结，36份计划未执行。CPU 单测及真实 AIPerf→原生适配→CPU 假引擎的并发/预热/到达率联调通过；保留逐请求与 raw SSE，区分 usage 吞吐、平均 ITL、chunk 间隔和 goodput。客户端独立安装到 data 盘，未改现有 ember 源码/推理环境，未运行 GPU；原生适配的 GPU 验收和三框架实际对照待当前实验结束后再做。

2026-12-08 [快照清理与环境准备](../experiments/2026-12-08-workspace-environment.md)：233 处旧源码副本已去重归档并清理，净释放约 599 MiB；结果/Runtime/图归档保留。修正实际 Python 与 BLAS 路径，44 CPU 检查及三组短请求各一次通过，128 token 一致、Ember 零 capture；之后直接从服务器主目录运行，runner 默认一轮。GPU 作业已清理，原 reserve 保留。

2026-12-08 服务器工作区整理：`/home/kanascale/Ember` 从 `5d244af` 快进到 `4944da3`，历史 dirty 源码以归档和 stash 保留；数据链接不变。后续以此工作区直接开发和运行，记录 commit/diff/哈希，不再创建隔离实验源码快照。实际已验收 Python 路径随后从历史正式配置核实，环境验证已完成；详情见[服务器工作区](server-workspace.md)。

待执行：[下一轮框架性能对照方案](../experiments/2026-12-08-comparison-v2-plan.md)。按用户要求准备供后续实验使用：保留历史三组，区分正常优化 SG 与 Foundry 兼容配置；当前累计版本重测七场景，补长输出、公共前缀热/后缀冷和持续到达 goodput，采集同请求内部/SSE 时间线。每单元一次；新增 harness/插桩待实现，现有命令仅支持历史三组复测。本次未运行 GPU、未改变生产实现。

最新结果：[有界物理KV前瞻映射](../experiments/2026-12-08-kv-lookahead.md)。保留既有优化，在预算内最多提前映射4组、预览64token需求，逻辑页/chunk/图保持，复用原归档。各一次LOAD：短请求116.412→116.579（持平），C16 1452.343→1502.977（+3.49%）；稳定P99 17.191→10.333ms、全段P99 19.452→10.554ms，显存不变。诊断确认第32token处的映射前移至入场前几步，稳定段每rank新增映射1→0；全段最大仍22.929ms，主要剩余尖峰在第1→2token。53 CPU、全部输出/零capture、EOS及trim通过；最终candidate-source/candidate，五份生产增量。两个claim已释放、reserve保留，后续优先入场阶段尾延迟；边界见报告。

历史数据补充：[C64出词时间线复核](../experiments/2026-12-08-c64-stream-review.md)。离线核对原9波次，两种SG每轮63个长间隔全部在第1→2token，约占累计等待98.3%；第二token集中到达，后续第2→32token约0.54s。全部SSE均单token增量，服务日志支持prefill阶段延后decode推进。原C64约28倍首末跨度差是服务调度现象，不能称kernel倍率；原短请求/热前缀慢6–7%属于优化前版本。生产未改、未用GPU，详见证据及边界。

最新结果：[decode页表调度与共同停顿定位](../experiments/2026-12-08-decode-gap.md)。保留准备融合/紧凑上传，新增页表形式的host/RPC元数据；同配置各一次LOAD短请求116.722→116.623（−0.08%，持平）、C16 1451.619→1469.801（+1.25%），显存不变。C16调度3.944→0.082ms、发布到客户端4.868→0.487ms；稳定P99 19.596→14.337ms，全段P99 19.928→21.471ms。诊断将约第32token共同停顿定位到KV映射更新8.56–10.50ms，尚未消除；优先拆driver调用并研究预算内物理预备，不改变逻辑页/chunk。FA2固定planner无整批收益已撤回，实验保留。57 CPU、正式/诊断输出及零capture通过；最终candidate-source/candidate复用上轮归档，GPU清空、reserve保留，细节见报告。

最新结果：[decode准备融合与紧凑上传](../experiments/2026-12-08-decode-prepare.md)。在Tensor Core＋动态split上累计，短请求/C16各一次LOAD吞吐109.728→116.411（+6.09%）、1340.862→1460.481（+8.92%），每卡少6 MiB；同机SG整批吞吐领先2.40%/23.50%，稳定decode短请求仍慢2.06%、C16均值基本追平。Q/K norm＋RoPE＋KV复用原准备kernel并持久化合同，需新SAVE；paged输入上传2 MiB→2 KiB，复用融合归档。完整输出、零LOAD capture和相关CPU验证通过；最终source-v2/candidate-packet、results/ember-archive，94份源码一致。GPU清空、reserve保留。C16约19ms共同停顿使稳定P99升至18.932ms，下一步优先定位停顿及短请求图外间隙，细节与边界见报告。

最新结果：[持久化Tensor Core decode](../experiments/2026-12-08-tensor-core-decode.md)。基于SG算子对照接入FA2与动态split-KV，沿用原执行/资源/SAVE/LOAD主线，匹配已验证执行签名时默认启用、无新开关，需要新SAVE。短单请求/C16各一次LOAD，吞吐106.159→109.470（+3.12%）、1154.761→1351.106（+17.00%）；稳定间隔9.243→8.996、12.506→10.788ms，显存不变。33 CPU、局部跨长度重放、新SAVE及LOAD完整输出/零capture通过；生产仅两份文件变化，最终归档为tensor-core-decode-20261208/results-split/ember-archive。GPU清空、reserve保留；短请求尾部、启动增量与适用边界见报告。该准备融合现已完成，见最新结果。

前轮定位：[SG/Ember decode算子对照](../experiments/2026-12-08-sglang-decode-comparison.md)。同短单请求/热前缀C16，稳定周期SG 8.29/10.07ms，对比Ember 9.23/12.49ms；C16 attention约1.56对3.10ms，是最大明确差距。GEMM内核和耗时基本相同，Q/K norm、RoPE、KV写入还差0.20–0.27ms。该attention方向已由新实验实现验证，后续优先准备链融合及图外页表/slot传输。六组SG输出一致，生产未改，GPU清空、reserve保留；测量边界及条件收益估算见报告。

前轮定位：[decode分阶段时间线](../experiments/2026-12-08-decode-timeline.md)。原短单请求/热前缀C16各一次基线和诊断LOAD：稳定周期9.23/12.49ms，GPU图占约96%；主机调度/RPC大部分已重叠，结果回收很小。C16发布到HTTP客户端约4.83ms，主要在HTTP线程取出之前。图内GEMM约65%/51%、attention约10%/27%，跨框架优先级已由新对照修正；CPU完整slot列表构建与传输作为发布延迟候选。生产未改，输出/零capture通过，GPU清空、reserve保留；插桩及归因边界见报告。

已完成：[普通 SGLang、SGLang + Foundry、Ember 三组指标对照](../experiments/2026-12-08-three-way-metrics-results.md)。Qwen3-32B TP4/H20 GPU4–7，七场景×三组×三轮；Ember 五场景吞吐领先、两场景落后，正式启动均值19.961秒（普通SG 35.026秒、SG+Foundry 33.693秒），全部正式输出逐token一致。`balanced_c16` 首轮普通SG偏低，逐轮值及边界见报告。

另已准备[三组吐词正确性计划](../experiments/2026-12-07-three-way-token-correctness-plan.md)及单进程执行、首分叉 FP32 审计脚本；尚未运行，不将跨框架自由生成的 BF16 分叉直接判错。

最新尝试：[采样prefill持久化图](../experiments/2026-12-07-sampling-prefill-graphs.md)。在首token流水上新增双请求采样图，每rank命中36次，旧图覆盖与调度保持；各一次LOAD吞吐101.420→100.800 token/s（−0.61%），decode平均/P95/P99间隔略升，每卡多6 MiB。152 CPU、新SAVE及两LOAD正确性通过，已撤回无收益增量；94份生产源码恢复首token流水合格版本，候选和证据保留。

维护日期：2026-12-08，北京时间。本页只描述当前实现与接续边界；完整数据、版本和计时定义见[核心实验索引](../experiments/README.md)。

2026-12-07按用户要求将本轮流水优化及实验记录整理纳入`main`：工作区原已位于`main`，无需额外分支合并。保留非采样prefill默认流水、decode设备token直连，以及显式入口的独立prefill/decode并发、权重加载流水、worker准备流水、prefill图/尾图、QKV准备融合、末层裁剪、跨请求合批和首token流水。94份生产源码与GPU合格包`prefill-relay-20261207/candidate-v3.tar.gz`逐文件一致；无收益候选不进入生产，实验驱动与精简结论保留。当前默认值不变，私有报告、模型、归档及原始实验数据继续留本地。

服务器存储维护（2026-12-07）：按用户授权，将12份早期实验的相同kernel镜像改为硬链接，原路径和内容保留，释放16.30 GiB；清理75,250个有对应源码的`__pycache__/*.pyc`，释放1.42 GiB。`experiments`实际占用109.34→91.62 GiB，合计减少17.72 GiB，其余565,802个文件路径/元数据核对一致。记录在本地`experiments/results/storage-cleanup-20261207/`及服务器`/home/kanascale/storage-cleanup-20261207/`；历史硬链接归档保持只读使用，后续SAVE使用新目录。

随后已迁移至管理员新建的`/data/nvme2/kanascale`：`models`、`Ember/experiments/runs`、`Ember/experiments/results`和`.cache`保持相同相对布局，四个原路径改为符号链接；`~/data`也指向该目录。全部文件checksum/元数据核对通过后才移除系统盘原副本，12份镜像仍共用一个inode；当前91份生产源码、3个Runtime/BLAS二进制哈希及模型18个分片检查通过，原Python环境CPU导入通过。系统盘可用空间实测310.19→471.74 GiB（增加161.55 GiB），nvme2新增占用184.08 GiB。迁移记录在本地`experiments/results/storage-migration-20261207/`及服务器`/home/kanascale/storage-migration-20261207/`。源码与环境仍留`/home/kanascale`；后续同步须保留上述目录链接，模型、缓存和实验新产物继续落在data盘。

## 当前决定

2026-12-07用户暂停资源管理schema方向，保留现有实现与证据；图恢复加速和跨rank模板研究也继续暂停。随后用户授权CPU/GPU流水，要求移除prefill开关并默认启用，再累计实现decode设备token直连。两项均已完成，最新结果如下；已提交基线为`70450d2`，累计改动尚未提交。

最新尝试：[请求接纳时准备KV](../experiments/2026-12-07-kv-admission-preparation.md)。在已批准预算内一次分配无共享前缀请求的KV页，保留原围栏；同配置各一次LOAD吞吐101.098→93.134 token/s（−7.88%）、整批多1.732s，decode平均间隔35.162→80.749ms、P95 51.089→590.754ms。KV更新244→4次，代表rank主机累计只少0.073s；页分配改变chunk切分，未命中图的prefill批次53→85，页尾图不再命中。160 CPU、两LOAD完整输出/28图/零capture/EOS通过，峰值KV和请求后显存相同。已撤回五份生产增量，保留冻结候选/测试/证据；94份源码仍为首token流水合格版本。GPU4–7清空、无新claim、reserve保留。后续优先保持执行形状的准备或采样prefill持久化图，不继续只按映射次数/队列深度调参；计时与归因边界见报告末段。

此前尝试：[连续prefill深度两批队列](../experiments/2026-12-07-prefill-queue.md)。在合批及首token流水上尝试将等待后移，同配置各一次LOAD吞吐100.965→99.662 token/s（−1.29%），整批多0.265s、显存不变，decode间隔平均35.121→36.722ms、P95 51.446→58.164ms。152 CPU、两LOAD完整输出/28图/零capture/EOS通过，执行量一致；实际排队96批，222次被KV映射挡住，主机同步仍472次。无收益，已撤回本次四份生产增量和入口，保留候选/证据；当前94份生产源码仍与首token流水合格包一致。GPU4–7清空、无新claim、reserve保留。暂不继续加深队列；若继续此方向，先定位KV映射和规划槽/DMA复用的实际关键路径。单轮与归因边界见报告末段。

最新累计：[采样prefill首token直连与流水](../experiments/2026-12-07-prefill-token-relay.md)。在跨请求合批上，将采样prefill接入现有token relay和一步前瞻，联合命令两类样本共用ticket不同槽行。同一源码/归档各一次LOAD，98.143→101.035 token/s（+2.95%），整批少0.597s、显存同24555 MiB/卡、启动多0.446s。token发布间隔平均44.072→35.193ms、P95 87.983→51.155ms，平均TTFT少0.292s，P50间隔略升。148 CPU、两LOAD完整输出/28图/零capture/EOS与复用通过；批次/图重放/工作量相同。保留`--prefill-token-relay`默认关闭，运行时策略可直接复用原归档。94份生产源码冻结于`prefill-relay-20261207/candidate-v3.tar.gz`，累计未提交；GPU4–7清空、无新claim、reserve保留。下一方向是明确槽位/VMM依赖后减少连续prefill主机等待，尚未实现。计时与单轮边界见报告末段。

此前累计：[跨请求合批与流水联合调度](../experiments/2026-12-07-prefill-coalescing.md)。无ready decode时token预算192→512，有decode保持192及原流水；SAVE新增较大双槽prefill图。沿用Qwen3-32B TP4/C64各一次LOAD，85.827→98.344 token/s（+14.58%），整批少3.037s，每卡多110 MiB、启动多0.642s。token发布间隔平均43.446→43.763ms，P95 79.962→87.985ms（+10.03%），P99/最大值下降；平均TTFT少3.024s。144 CPU、新SAVE/两LOAD完整输出、28图、零capture、EOS/复用通过。保留`--coalesce-prefill`默认关闭、需新SAVE；当前94份生产源码冻结于`prefill-coalescing-20261207/candidate-v2.tar.gz`，本地累计未提交。GPU4–7清空、无新claim、reserve保留。下一步优先定位P95等待对应阶段；本轮测量与归因边界见报告末段。

此前探索：[图内诊断与prefill后端选择](../experiments/2026-12-07-prefill-backend-selection.md)。Nsight正式请求区间中，代表卡GEMM占kernel累计时间约77%；cuBLASLt候选与权重顺序探针无收益。固定FA2各一次LOAD吞吐85.924→85.545（−0.44%），已撤回；随后按上下文≥1536选择192×2的额外FA2双槽图，85.869→86.258（+0.45%），整批少0.108s、每卡多26MiB、启动多0.118s。133/134 CPU、两次新SAVE及四LOAD完整输出/28图/零capture/EOS/复用通过，长上下文图实际重放147次。自适应仅保留候选与证据，不纳入主线；94份生产源码及相关测试已恢复末层裁剪合格基线。全部产物留data盘，GPU4–7清空、无新claim、18:00–20:00 reserve保留。跨请求合批随后已实现，见上方最新结果。

此前探索：[RoPE查表与单warp布局](../experiments/2026-12-07-prefill-rope-warp.md)。RoPE各一次LOAD吞吐85.813→85.923（+0.13%），已撤回。单warp随后在18:00–20:00有效预约下完成新SAVE及两LOAD：86.051→86.298 token/s（+0.29%），整批少0.068s、显存同24445 MiB/卡、启动19.361→18.817s；133 CPU、完整输出/28图/零capture/EOS/复用通过。局部graph replay 5.020→4.004 µs未转化为明确模型收益，不纳入主线；94份生产源码仍与下述末层裁剪合格包LF规范化一致。两候选源码及证据保留，单warp模型结果位于`experiments/results/prefill-warp-20261207/model-evidence/`；无新claim、GPU任务清空、reserve保留。下一步优先定位当前图内主要耗时或提交间隙，不继续仅凭局部准备kernel计时调参。

此前工作：累计[非采样prefill末层裁剪](../experiments/2026-12-07-prefill-kv-only.md)：在QKV准备融合上，整批不采样时于末层KV写入后结束，省去无消费者的attention/输出投影/MLP及最终norm；原GEMM形状与前序层保持。同配置各一次LOAD，85.150→86.046 token/s（+1.05%），整批少0.251s，每卡少2 MiB，启动多0.471s。133 CPU、局部GPU KV逐位、新SAVE及两LOAD完整输出/零capture/EOS通过；保留`--prefill-kv-only`默认关闭，需新SAVE。94份源码冻结，GPU清空、reserve保留。 验证口径与单轮边界见报告末段。

此前工作：累计[prefill QKV准备融合](../experiments/2026-12-07-prefill-qkv-fusion.md)：根据分块/段图失败与图覆盖证据，优先缩短图内串行路径，将Q/K整理、norm、RoPE和KV写从每层7个kernel合为1个。同配置各一次LOAD，82.386→85.102 token/s（+3.30%），整批少0.793s，每卡少16 MiB，启动持平。131 CPU、局部数值、新SAVE及两LOAD完整输出/零capture/EOS通过；保留`--prefill-qkv-fusion`默认关闭，需新SAVE。94份生产源码冻结，GPU清空、reserve保留。 数值与单轮边界见报告末段。

此前工作：累计[页尾prefill图](../experiments/2026-12-07-prefill-tail-graphs.md)：在整段FA3图上增加四种短查询FA2形状、共8个双槽图，沿用原执行与持久化路径。同配置各一次LOAD，81.268→82.334 token/s（+1.31%），整批少0.326s，每卡多118 MiB；119 CPU、新SAVE及两LOAD完整输出/零capture/EOS与复用通过。保留`--prefill-tail-graphs`默认关闭，需新SAVE；93份源码冻结，GPU作业清空，reserve保留。 单轮归因边界见报告末段。

此前工作：在用户要求保留的worker准备流水上累计[整段prefill持久化图](../experiments/2026-12-07-prefill-graphs.md)：128×1、192×2非采样prefill各两槽，共4图/rank，沿用原GraphManager/SAVE/LOAD及独立prefill资源。原全部优化开启，同Qwen3-32B TP4/C64各一次LOAD，78.075→81.500 token/s（+4.39%），整批少1.103s，每卡多78 MiB，启动18.118→18.429s。118 CPU、新SAVE及两LOAD完整输出/28个decode图/零capture/EOS与复用通过；每rank重放605次，覆盖115200个prefill token。保留`--prefill-graphs`默认关闭，需新SAVE；93份生产源码冻结`prefill-graphs-20261207/candidate-v2.tar.gz`，尚未提交。首版FA2资格拒绝及空归档目录启动失败另存。GPU4–7任务清空，使用已有预约、无新claim，reserve保留；单轮及归因边界见报告末段。

此前工作：完成[worker准备流水](../experiments/2026-12-07-worker-preparation.md)：下一步host包及独立prefill规划前移到GPU围栏之前，原执行/VMM完成边界保持。累计prefill/decode并发、权重加载流水，同Qwen3-32B TP4/C64各一次有效LOAD，78.013→78.880 token/s（+1.11%），整批少0.288s、每卡多2 MiB；启动18.638→18.144s。107 CPU、完整输出/28图/零capture/EOS与复用通过，保留显式入口默认关闭。92份生产源码冻结于`worker-prepare-overlap-20261207/candidate-final.tar.gz`，尚未提交；新SAVE归档提交后复用，首次JIT预热中止与诊断另存，未计入吞吐。三个claim已释放，GPU4–7及编译进程清空，reserve保留；单轮归因边界见报告末段。

此前工作：已按用户要求撤回MLP段图，回退时90份生产源码与此前合格基线一致；GEMM/TP分块也已撤回。继续完成第4项[独立prefill/decode并发](../experiments/2026-12-07-prefill-decode-overlap.md)：各一次LOAD，75.582→78.449 token/s（+3.79%），整批少0.990s，每卡多174 MiB；99 CPU及GPU正确性通过。随后在其上完成第5项[权重CPU/H2D流水](../experiments/2026-12-07-weight-load-overlap.md)：各一次LOAD启动19.278→18.834s（少0.445s，2.31%），吞吐78.382→78.396（持平），显存同24265 MiB/卡；103 CPU及GPU正确性通过。两项显式入口默认关闭，实验累计开启；当前91份生产源码对应`weight-load-overlap-20261207/candidate.tar.gz`，尚未提交。两轮均新SAVE/两LOAD完整输出、28图、零capture、EOS/缓存复用通过；GPU4–7已清空，两轮claim释放、reserve保留。五项首轮候选均已尝试，本轮停止扩测，单轮归因边界见各报告末段。

此前[SAVE预备prefill MLP执行段](../experiments/2026-12-07-prefill-segments.md)：同配置各一次LOAD吞吐77.037→76.809 token/s（−0.30%），启动多0.392s，每卡多14 MiB；108 CPU、完整输出/零capture/EOS通过。用户要求撤回实现，`prefill-segments-20261207`冻结源码和实验材料保留。

此前[GEMM/TP分块流水](../experiments/2026-12-07-tp-row-pipeline.md)：Qwen3-32B TP4/C64、同源码开关各一次LOAD，77.106→72.374 token/s（−6.14%），整批多1.737s，显存同24091 MiB/卡；98 CPU、新SAVE/两LOAD完整输出、零capture及EOS通过。已按用户要求撤回实现；`gemm-tp-pipeline-20261207`冻结源码和实验材料保留。

此前[decode设备token直连](../experiments/2026-12-07-decode-relay.md)：greedy fastpath默认采用两槽token relay与CPU一步前瞻，设备引用穿过prefill保留至槽位代次失效；无新增开关。沿用Qwen3-32B TP4/C64、64×2048→32及原累计优化，最终两个冻结版本各一次LOAD，prefill基线76.223→累计77.328 token/s（+1.45%），整批少0.384s，NVML同24091 MiB/卡；启动19.520→18.863s。正式1984 decode token/125 RPC及batch分布相同；含预热1950个设备token直连、886个围栏全部排空。95 CPU、新SAVE/两LOAD完整输出/28图/零capture、EOS及缓存复用通过。该轮90份生产源码冻结于`candidate-v2`；首版+1.91%及设备引用覆盖不足的原因另存。

此前[非采样prefill流水调度](../experiments/2026-12-07-schedule-overlap.md)：worker接收后提前回执，CPU准备后继计划；真实完成event封住下一次VMM、attention及共享存储访问。修正版保留采样结束后的即时KV释放。Qwen3-32B BF16/TP4/C64、64×2048→32、原累计优化全开，同版本开关各一次LOAD，吞吐70.904→76.150 token/s（+7.40%），整批少1.990s，NVML均24091 MiB/卡，启动19.559→19.501s。76 CPU、新SAVE及两LOAD完整输出/28图/零capture通过，执行量、前缀及接纳统计一致。该轮89份生产源码冻结于`source-v2`；随后已按用户要求移除`overlap_schedule`开关、默认启用。

2026-12-07按用户要求将累计资源优化整理纳入本地`main`：开始时工作区已在`main`，原native TP分支已合并，本次收录其后的schema、弹性/紧凑KV、前缀、算子资源、BLAS/权重布局、测试与精简实验记录。88份生产Python源码与已通过GPU及五轮LOAD对照的`weight-layout-20261206/source-v2.tar.gz`一致；功能默认值保持原样。私有报告和原始实验数据仍留本地；代码提交`70450d2`已按用户要求推送至`origin/main`。

2026-12-07按用户要求完成[当前Ember与原始SG的C64五轮LOAD](../experiments/2026-12-07-current-stock-c64-mean.md)：同Qwen3-32B BF16/TP4、64×2048→32、262144逻辑KV token；Ember累计开启最新算子/BLAS/权重布局，SG保持原始隔离版本。Ember/SG平均吞吐70.000±0.586 / 32.076±0.421 token/s（+118.23%），启动19.512±0.202 / 31.550±0.480s（短38.15%），请求后每卡少12.51–13.22 GiB，五轮显存读数一致。10次LOAD完整输入输出、恢复和原始版本前后哈希通过，两边前缀命中0；生产源码未改。GPU4–7清空、claim释放，未取消reserve；逻辑/物理容量区别及负载范围见报告末段。

2026-12-07完成[紧凑权重布局LOAD对照](../experiments/2026-12-07-weight-layout-load.md)：Qwen3-32B BF16/TP4/C64，其他累计优化一致，仅切换weight_packing，各一次LOAD。请求后24315→24091 MiB/卡（−224 MiB，四卡−896 MiB），吞吐68.601→69.794 token/s（+1.74%），进程启动20.402→20.303s。新SAVE及两LOAD完整输出、各28图、工作量/KV/CPU放置通过，LOAD零capture；88份生产源码与既有source-v2一致。保留显式入口、默认关闭。GPU4–7清空，claim释放，未取消reserve；单轮及收益归因边界见报告末段。

2026-12-06累计实现[schema紧凑权重布局](../experiments/2026-12-06-weight-layout.md)：连续根存储与固定参数视图，原loader直接填入，原计算保留。44 CPU及补充后3项复验通过；GPU5上Qwen3-32B TP4 rank0各一次加载，storage515→1，实际权重分配段少226 MiB、总reserved净少224 MiB，参数容量与抽样值一致。最终88份生产源码冻结`weight-layout-20261206/source-v2.tar.gz`。`--weight-packing`默认关闭；完整TP4 SAVE/LOAD已于2026-12-07补齐，见上方对照。GPU5作业清理、claim释放，未取消reserve；口径与待验证项见报告末段。

2026-12-06完成[cuBLAS工作区审计与静态共享](../experiments/2026-12-06-blas-workspace.md)：每rank两个32 MiB独占段，执行stream一份与原128 MiB attention共槽，默认stream保持原样。新增`--shared-blas-workspace`，要求`--operator-resources`，离线绑定库、新SAVE；原Foundry v4及热路径计算保持不变。47 CPU、修复后12项复验、GPU接口/关闭顺序、新SAVE及两LOAD正确性通过；同Qwen3-32B TP4/C64每组一次，实省32 MiB/卡，吞吐70.876→70.810（−0.09%），启动20.630→20.146s。保留实现，默认关闭；87份源码冻结`blas-workspace-20261206/source-v2.tar.gz`。GPU4–7清空，claim全部释放，未取消reserve；吞吐资格及边界见报告末段。

2026-12-06按用户要求完成[较大资源池跨资源共享方案](../strategy/2026-12-06-cross-resource-sharing.md)，仅分析，未改生产/未运行GPU。首选审计保持容量的cuBLAS计算workspace与现有128 MiB attention workspace静态共槽；第二顺位为按节点生命周期消除图临时区独占分配。当前两组图归档记录分配均26 MiB/卡，不能套用历史64 MiB。原动态借图池和浮点定容的失败证据保留；先证明实际backing可减少，再进入实现与LOAD对照，收益及边界见方案末段。

2026-12-06完成[算子资源规划开关LOAD对照](../experiments/2026-12-06-operator-resource-load.md)：同一当前源码，仅切换`operator_resources`，Qwen3-32B TP4/C64、同240物理KV组，每组一次。关闭→开启：请求后24351→24347 MiB/卡（少4 MiB），吞吐70.541→70.797 token/s（+0.36%），进程至Ready19.735→19.541s。完整输出、28图、逐调用执行序列及KV驻留一致，LOAD零capture；生产未改，保留默认关闭。GPU4–7清空，claim已释放，未取消reserve；小幅趋势与适用范围见报告末段。

2026-12-06用户暂停继续调优prefill通信免复制并保留现状，转向[核心算子调用方资源接入](../experiments/2026-12-06-operator-resources.md)。第一阶段已在原arena/schema主线上实现：公开out接入投影、SiLU、首层input norm、Q/K norm及paged attention；workspace/页表沿用原规划并关联算子参数，原计算实现保留。入口`--operator-resources`默认关闭，开启需新SAVE。58项CPU通过，补充元数据后21项复验通过；Qwen3-32B TP4/C64一次新SAVE/LOAD各28图、NaN污染及完整64×32输出通过，LOAD零capture。每rank385逻辑输出复用3槽、7.125 MiB。当前86份生产源码对应`operator-resources-20261206/source-v2.tar.gz`，SHA256 `2924c149a12904490de7709f39c558cfc8c813896c9884be6fe584176b6c8d8b`。GPU4–7清空，claim已释放，未取消reserve；性能及覆盖边界见报告末段。

2026-12-06在ADR-058上累计保留[prefill通信结果免复制](../experiments/2026-12-06-prefill-borrow.md)：prefill作用域借用行投影归约buffer，embedding残差独立保活，退出恢复decode策略；新增`prefill_row_output`合同版本1，需要新SAVE。Qwen3-32B TP4/C64两组LOAD各一次，吞吐69.373→69.643 token/s（+0.39%），prefill25.003→24.939s，NVML均24351 MiB/卡。32 CPU、rank错位GPU检查、新SAVE/两LOAD各28图与完整输出通过。当前86份生产源码对应`prefill-borrow-20261206/source-v1.tar.gz`，SHA256 `3c919fc6ab4ba55e42dcf26b0bd285cbcf36d78022fada395cc71844f28a6eeb`；仅3份生产文件增量。GPU4–7清空，20–22预约保留；单轮及长尾边界见报告末段。

2026-12-06在 greedy 融合修复上累计保留[物理核放置与 norm 预绑定](../experiments/2026-12-06-prefill-host.md)：定位 rank 间 SMT 争用和每次 prefill 257 次后端查询，Ready 时按 GPU NUMA/cpuset 绑定不同物理核，norm 选择前移准备阶段并进入 schema。Qwen3-32B TP4/C64 三组 LOAD 各一次，基线/仅绑核/累计版吞吐65.617/64.968/66.750 token/s，累计版+1.73%、prefill少0.689s、显存不变；同192 token形状P99为65.67/57.43/36.72ms。42 CPU通过、1跳过，GPU norm、新SAVE与三LOAD各28图及全部输出通过。当前86份生产源码对应`prefill-host-20261206/source-v2.tar.gz`，SHA256 `15f7fe57e75f46cc144a0a5ae65d441908eeef327a97e9100d17a577a61bfa91`，fastpath身份`dense-decoder-v5-prepared-norm`。GPU4–7已清空，20–22预约保留。剩余80 token长尾在补充诊断未复现，边界见报告末段。

2026-12-06保留[greedy融合修复](../experiments/2026-12-06-greedy-fused.md)：确认B1原候选输出27.07µs慢于完整logits17.47µs，融合局部归约与选择后12.06µs。三版Qwen3同配置LOAD各一次，完整logits/原greedy/融合版吞吐66.394/65.767/67.015 token/s，融合版相对接入前实际少100 MiB/卡，decode1.880/1.934/1.852s；输出与执行序列相同。25 CPU、GPU边界、新SAVE及三个LOAD正确性通过。当前冻结`greedy-fused-20261206/source-v1.tar.gz`（SHA256 `695a8fc62676c14130e0cc3e60096a13c62cadf56c2d7831dac1b941b10024a4`），84份生产文件一致；输出合同版本2、fastpath身份`dense-decoder-v4-fused-vocab-greedy`。GPU已清理，20–22预约保留。反向阶段诊断显示原greedy整批差异变号，后续归因以新报告为准。

2026-12-06按用户要求完成[greedy前后统一口径LOAD](../experiments/2026-12-06-vocab-greedy-matched.md)：相同单请求预热、清缓存、诊断后置，各测一次；吞吐65.680→63.107 token/s（−3.92%），prefill26.473→27.546s、decode1.894→1.956s，实际显存少98 MiB/卡。执行序列与全部输出一致，两组各28图通过、LOAD零capture。整批多1.271s，其中1.044s来自跳过词表投影的prefill；后续定位需同时考虑整体执行环境/布局。生产源码未改动，GPU4–7已清空，20–22预约保留。单轮尚不能区分稳定回退与波动，greedy尚未取得吞吐无回退结论。

2026-12-06累计接入词表并行greedy：局部最大值与token ID汇集替代生成路径的完整logits汇集，schema记录输出合同，C64/TP4通信buffer为4 KiB。按用户要求，仅一次Qwen3-32B LOAD性能运行：64请求2048→32，吞吐60.753 token/s，请求后24353 MiB/卡，进程启动18.775s；无对照，不判定提速。56 CPU、新SAVE/LOAD各28图及完整输出通过。当前源码为`vocab-greedy-20261206/source-v1.tar.gz`，fastpath身份`dense-decoder-v3-vocab-greedy`，需新SAVE。见[实现与单次记录](../experiments/2026-12-06-vocab-greedy.md)。

2026-12-06用户明确优化重心为即时LOAD，SAVE可预处理。后续以LOAD启动、请求期实际显存和稳态吞吐验收；分析与规划尽量前移SAVE并持久化结果，SAVE成本单列，不因SAVE较慢单独否定LOAD有收益的方案。性能统一LOAD对LOAD；详见[项目执行原则](../../AGENTS.md#项目执行原则2026-12-05-用户确定)。下述prefill借用撤回依据同为LOAD的对照。

2026-12-06进一步尝试prefill借用decode图临时存储，三版实现均通过对应新SAVE/LOAD及输出检查，但最终实际仅少2 MiB/卡，冷批/再次访问吞吐低0.92%/3.03%；全部撤回。82份生产源码与下述图池共享冻结版逐字节一致，原114 MiB/卡收益与更早累计优化保留。见[实现、定位与撤回](../experiments/2026-12-06-prefill-graph-memory.md)；不把64 MiB借用量当作实际显存节省。

2026-12-06在KV初始化精简基础上保留共享图池与借用logits：schema声明串行完成域及输出内容生命周期，原Runtime恢复共享地址。Qwen3-32B TP4/C64、同240组KV，实际显存两次均少114 MiB/卡（四卡456 MiB）；基线冷批/再次访问62.651/191.116 token/s，图池版首次67.642/208.035、复核64.402/199.357，执行量与输出相同。90 CPU、新SAVE/LOAD及28图logits通过。后续浮点工作区定容虽再省118 MiB，但复核冷批低3.43%，已撤回；当前源码为`graph-memory-20261206/source-v1.tar.gz`。见[实现、复核与撤回记录](../experiments/2026-12-06-graph-memory.md)。

2026-12-06在用户指定的预算接纳回退版本上，累计保留KV初始化精简：schema版本4声明模型/COW先写后读，仅group0清零，动态提交不再重复清零。Qwen3-32B TP4/C64新SAVE/LOAD及245组NaN污染完整输出通过，86 CPU通过；旧/新LOAD累计清零7840→32 MiB/卡，冷批吞吐63.537→63.775 token/s，显存和执行量相同。再次访问无新增映射，其3.66%计时提升不归因本改动；未改变调度、回收或Runtime。当前源码在下述回退基线上有三份生产文件增量，新合同需新SAVE。见[实现与单轮验证](../experiments/2026-12-06-kv-initialization.md)。

2026-12-06用户指定回到截图对应的“物理预算接纳＋首版物理组回收”版本。已恢复`memory-budget-20261206/source-v3.tar.gz`，81份生产源码逐字节一致；撤回后续增量/跨组回收及混合decode接入，相关实验和测试归档保留。服务器105 CPU及原冻结版/回退版各一次LOAD通过；同Qwen3-32B C64，冷批62.987→62.508（−0.76%）、再次访问192.779→193.214 token/s（+0.23%），输出、执行量与显存一致。见[回退记录](../experiments/2026-12-06-budget-rollback.md)。后续不可把已撤回实验当作当前能力。

2026-12-06继续在去重主线上累计实现设备预算接纳与物理组前缀回收：Qwen3-32B TP4/C64单轮LOAD冷批吞吐55.454→61.052（+10.10%）、再次访问117.217→187.180 token/s（+59.69%），抢占104/24→0/0；实际KV5024→7680 MiB/卡，目标回收释放6656 MiB/卡。105 CPU、新旧SAVE/LOAD及全部64×32输出一致、零LOAD capture。预算入口默认0；按组回收正确性通过，但相对LRU的内容保留收益不稳定、CPU更慢，尚不计作稳定收益。见[数据与边界](../experiments/2026-12-06-memory-budget.md)。

2026-12-06在途前缀计算去重已累计实现并保留：同Qwen3-32B TP4/context4096/C4/2048→32，新旧各一次SAVE/LOAD，prefill3075→2051 token、吞吐128.226→142.653 token/s（+11.25%），99%的整批时间节省来自prefill RPC；显存保持17043 MiB/卡。85 CPU及跨版本完整输出通过、LOAD零capture。生产仅改scheduler，原schema/弹性KV/紧凑分配等保留；见[最新实现与单轮趋势](../experiments/2026-12-06-prefix-dedup.md)。

2026-12-06按用户要求完成五轮独立LOAD均值复测：配置沿用Qwen3-32B TP4/context4096/C4/2048→32、79872可用KV。Ember/原SG平均吞吐128.194±4.158 / 92.469±0.691 token/s（+38.64%），进程启动18.501±0.157 / 31.141±0.245s（短40.59%）；显存各轮一致，Ember少8.25–8.96 GiB/卡。10次LOAD及两次SAVE完整输出一致，原SG隔离核验通过；生产未改。见[五轮均值与波动](../experiments/2026-12-06-current-stock-mean-comparison.md)。

2026-12-06紧凑分配后再次完成同配置跨框架复测：Qwen3-32B TP4/context4096/C4/2048→32、79872可用KV。Ember/原SG吞吐118.834/92.777 token/s（+28.09%），进程启动18.602/31.030s（短40.05%）；请求后17043对25494–26214 MiB/卡，少8.25–8.96 GiB。四组及跨引擎完整输出一致、SG原始源码/wheel隔离核验通过；无生产改动。见[最新跨框架结果](../experiments/2026-12-06-current-stock-packing-comparison.md)。

2026-12-06新增schema驱动的KV物理组紧凑分配，累计在既有弹性KV/前缀复用主线上保留。Qwen3-32B TP4、16波C4长前缀保留，同2080缓存页，物理KV3328→2112 MiB/卡，NVML20211→18995 MiB/卡（四卡共少4.75 GiB）；单次吞吐118.734→122.383 token/s。123 CPU及两组新SAVE/LOAD通过，全部输出一致、LOAD零capture；合同版本3，弹性路径自动启用。见[最新实现与结果](../experiments/2026-12-06-kv-packing.md)。

2026-12-06前缀复用修复后跨框架复测完成：同Qwen3-32B TP4/context4096/C4/2048→32、79872可用KV，两边各新SAVE/LOAD一次。当前Ember/原SG吞吐130.328/91.444 token/s（+42.52%），进程启动18.064/31.613s（短42.86%）；Ember请求后少8.16–8.86 GiB/卡。各组及跨引擎全部4×32输出一致，原SG源码/wheel核验通过；本轮无生产改动。见[最新复测](../experiments/2026-12-06-current-stock-refresh-comparison.md)。

2026-12-06已定位并修复长相同prompt吞吐瓶颈：原入场后不重新匹配prefix，造成8192个prefill token重复计算。新增在途prefill复用已完成KV，在原弹性KV主线上默认保留；同配置吞吐62.239→122.094 token/s（+96.17%），实际prefill 8192→3075，RPC45→17，请求后显存再少192 MiB/卡。120 CPU及两组新SAVE/LOAD通过，跨版本和上一轮SGLang全部4×32输出一致，LOAD零capture。见[修复与边界](../experiments/2026-12-06-prefix-refresh.md)。

2026-12-06当前Ember与原始SGLang+Foundry长上下文对比完成：Qwen3-32B TP4/context4096/C4、2048→32、同79872可用KV；Ember请求后少7.97–8.67 GiB/卡，进程启动31.476→18.483s（−41.28%），吞吐89.129→62.264 token/s（−30.14%）。两组各一次新SAVE/LOAD，跨引擎4×32完整输出一致；原SG源码/wheel前后哈希一致。SG同批前缀复用是吞吐差距的重要检查方向。见[结果与边界](../experiments/2026-12-06-current-stock-long-comparison.md)。

2026-12-06物理KV开销优化已保留：在原弹性KV上改用32 MiB连续slab，等容量提交/回收约快13倍。Qwen3-32B TP4/context4096/C4本轮常驻/旧弹性/新弹性吞吐62.195/59.910/62.067 token/s，相对常驻的差距−3.67%→−0.21%；新布局请求后每卡17371 MiB（较常驻少4.44 GiB），trim后16955 MiB（少4.85 GiB）。117 CPU、远端页stride、原地址重放/COW及三组新SAVE/LOAD通过，所有受控输出逐位一致。沿用`elastic_kv`显式选项和原优化主线；见[最新结果与边界](../experiments/2026-12-06-kv-mapping-cost.md)，[首版结果](../experiments/2026-12-06-elastic-kv.md)保留。

2026-12-06扩大优化探索已完成：128处通信/残差/norm融合使Qwen3-32B C16吞吐下降6.36%；固定attention规划与单次输入包DMA为−0.63%，显存不变。两条路线均通过对应正确性但无模型收益，已撤回生产接入，原型及失败证据保留；撤回时78份生产Python源码与上一轮定容合格快照逐文件一致。见[融合记录](../experiments/2026-12-06-reduce-norm.md)和[固定规划记录](../experiments/2026-12-06-invariant-decode-plan.md)。

2026-12-06继续累计优化：合格Qwen3 decode整数工作区按后端实际需求定容，七个bucket从56 MiB缩至31.384 KiB。78 CPU检查及新SAVE/LOAD通过，实测每卡显存17239→17179 MiB；保留为匹配资格配置的默认行为，原workspace/自动KV/fastpath与统一归档路径不变。见[定容结果与时间指标边界](../experiments/2026-12-06-compact-attention-workspace.md)。

用户要求在已有优化上累积扩展，不建立独立优化分支。2026-12-06已在预约GPU4–7完成累计arena的Qwen3-32B TP4新SAVE/LOAD对照：正确性通过，但显存+18 MiB/卡、吞吐仅+0.282%、启动慢0.288s，没有新增收益；`activation_arena`保留默认False。原workspace/自动KV优化保留；权重host缓冲回收和其他fused组合仍只具CPU资格。见[本轮结果](../experiments/2026-12-06-cumulative-schema-gpu.md)。

图恢复加速和在线跨 rank 模板重建继续暂停；此前 `codex/native-tp-engine` 已整理合并到本地 `main`（本轮基线 `c3b2d94`）。用户随后授权按[统一资源生命周期方案](../strategy/unified-resource-lifecycle-plan.md)实施，并明确本轮使用已预约 GPU0–3。该阶段累计改动已于2026-12-07提交并推送至main（`70450d2`）；不以本次资源规划恢复图启动加速研究。

恢复主线固定为：合格后端 InitPlan → CPU 权重流水线与提前 module/exec 预热 → 按 SAVE 分配顺序逐图交接 → 权重、prefill、通信及所有 rank 就绪后 Ready。prepared/retained/source-graph 等实验分支已退役，不恢复旧开关。

## 已实现与资格

| 能力 | 当前状态与边界 |
| --- | --- |
| 原生 TP 引擎 | coordinator/worker、当前通信资源、每 rank 完整 SAVE/LOAD、全组 Ready；LOAD 禁止 capture 回退 |
| 三层架构与初始化合同 | ModelAdapter、ExecutionPlan、GraphManager 分离；InitContract/BoundInitPlan 声明并绑定后端资源 |
| 统一资源生命周期 | attention workspace 规划；权重/buffer、KV、通信、图输入/staging/int workspace 接入统一绑定、别名、就绪、图租约与 SAVE/LOAD 合同；TinyLlama TP4 新 SAVE/LOAD 已验 |
| workspace 共享与自动 KV | 已审计 FlashInfer 的固定 TinyLlama/Qwen3 TP4 形状共槽；`auto_kv_capacity` 将节省预算投入 KV，Qwen3 40→257 blocks，allocated 净减679 MiB/rank |
| KV物理按需提交/回收 | 固定VA、32 MiB连续slab、prefix/COW保活与trim；Qwen3-32B TP4/context4096新SAVE/LOAD通过，请求后少4.44 GiB/卡、同期吞吐−0.21%，显式开启 |
| KV物理组紧凑分配 | schema组边界驱动空闲页选择，优先填活组空洞；Qwen3连续16波同缓存内容少1216 MiB/卡、单次吞吐+3.07%，123 CPU及新SAVE/LOAD通过 |
| decode整数工作区定容 | 合格Qwen3形状初始化查询实际需求，每bucket独占4591 B；新SAVE/LOAD通过，实际显存再减60 MiB/rank |
| 模型激活生命周期与 arena | Qwen3-32B TP4非fused路径与step资源累计GPU正确性/SAVE/LOAD通过；无新增收益，保留默认False |
| 算子调用方资源统一绑定 | `operator_resources`扩展原arena和合同；Qwen3-32B TP4的公开out、workspace和元数据接入，CPU/新SAVE/LOAD通过；默认关闭，性能资格见专项记录 |
| 每步 staging 与加载缓冲 | step资源与激活arena累计GPU通过、无收益；权重host双缓冲在加载/取消/失败后释放，累计76 CPU通过，该host路径GPU待验 |
| 在途前缀计算去重 | 同一待算窗口仅一个生产者，完成后沿用prefix刷新共享；Qwen3 C4实际prefill2051 token，单轮吞吐+11.25%，85 CPU及新SAVE/LOAD通过 |
| 物理预算与请求接纳 | 准备后共同slab额度、固定VA扩容、共享页需求接纳；Qwen3 C64冷批/再次访问吞吐+10.10%/+59.69%、零抢占；默认预算0 |
| 物理组前缀回收 | 恢复ADR-049首版组引用/pin/树依赖资格与目标trim；后续跨组依赖回收和混合decode均已撤回 |
| 动态 KV 与调度 | 固定 storage、按需增长、压力回收重算、prefix cache/COW、批量 prefill；Qwen3/TinyLlama 多请求已验证 |
| Qwen3 decode 优化 | packed projection、融合小算子及显式 fastpath/fusion；fused 路径限 BF16 短上下文，不能外推其他配置 |
| Llama 适配与精度 | TinyLlama-1.1B TP4 fastpath 已通过真实权重独立 FP32 与 SAVE/LOAD 验收；FP32 残差修复累积舍入，llama3 RoPE/大模型/长上下文未有 GPU 资格 |
| 跨 rank 共享模板 | 历史技术与验证保留；成本未胜过完整 rank 归档 LOAD，已暂停，不是当前恢复路径 |

当前归档身份为 `ember-tp-v2`，执行布局 `batched-prefill-v1`，普通路径模型执行 `dense-decoder-v2-fp32-llama-residual`、词表fastpath执行 `dense-decoder-v5-prepared-norm`；具有 InitPlan 的后端使用 `backend-init-plan-v3-batch-prefill`。资源身份为 `resource_schema=execution-resources-v2`，归档包含 workspace plan 和 execution contract（含 norm_dispatch）及 digest，必须新 SAVE。Runtime 使用合格 v4，完整 SHA 与重建入口见[Runtime 文档](../../runtime/native_restore/README.md)。

## 最后合格结果

- **在途前缀计算去重（最新）**：同累计优化仅改变当轮生产者选择，prefill3075→2051 token，耗时0.998235→0.897283s，吞吐128.226→142.653 token/s（+11.25%）；NVML仍17043 MiB/卡，启动18.040→18.258s。85 CPU、新旧SAVE/LOAD及跨版本/此前SG完整输出一致；GPU4–7清空，15–18预约保留、未新增claim。冻结于`prefix-dedup-20261206`，[详细结果](../experiments/2026-12-06-prefix-dedup.md)。

- **KV碎片优化（最新）**：在前缀复用基线上仅改变空闲页分配，物理组104→66，保留同2080缓存页、81872前缀命中token，无驱逐/重算；NVML少1216 MiB/卡、吞吐118.734→122.383 token/s，进程启动18.379→18.613s。123 CPU、四组SAVE/LOAD输出及缓存回访一致。冻结于`kv-packing-20261206`，GPU4–7清空、claim已释放、14–18/20–22预约保留；[证据与范围](../experiments/2026-12-06-kv-packing.md)。

- **在途前缀复用（最新）**：Qwen3-32B TP4/context4096/C4/2048→32，旧/新Ember各一次SAVE/LOAD。吞吐62.239→122.094 token/s，耗时2.057→1.048s；跳过5117个prefill token，prefill RPC耗时少0.904s；请求后NVML17331→17139 MiB/卡，trim后仍16915。120 CPU及完整输出通过，GPU4–7清空、预约保留。冻结于`prefix-refresh-20261206`，[完整结果](../experiments/2026-12-06-prefix-refresh.md)。

- **物理KV映射成本（最新）**：C4/2048输入/32输出、4993逻辑blocks；旧弹性→新弹性吞吐59.910→62.067 token/s（+3.60%），同期常驻62.195。请求后NVML17947→17371 MiB/卡，trim后17179→16955；新KV驻留峰值576、请求后448、trim后32 MiB。117 CPU、远端页attention、全模型新SAVE/LOAD通过，LOAD零capture。冻结于`kv-mapping-model-20261206`，生产仅更新`kv_residency.py`/`kv_vmm.py`，布局合同版本2；GPU4–7已清理、预约保留；[详细结果](../experiments/2026-12-06-kv-mapping-cost.md)。

- **本轮扩大探索**：融合v2与固定attention规划均完成新SAVE/LOAD、四rank七bucket、跨组完整输出验收，未获模型收益；退回原生产实现，保留两组冻结证据。融合v3/v4和one-shot仅局部验证，停止推进。GPU4–7已清理，无claim；2026-12-06北京时间10:00–13:00 reserve保留。

- **整数工作区定容（最新）**：Qwen3-32B BF16 TP4/C16，同配置新旧源码各一次SAVE/LOAD；allocated少55.969 MiB/卡、NVML少60 MiB/卡，四卡合计240 MiB。四rank七bucket、teacher/chunk logits、16请求完整输出逐位一致，LOAD零capture。CPU78项通过；原自动KV仍257页。运行与证据入口`compact-workspace-20261206`，GPU4–7已清理、预约保留；[完整数据与边界](../experiments/2026-12-06-compact-attention-workspace.md)。

- **累计arena GPU验收（最新）**：同版本保留workspace/自动KV/fastpath，arena关→开；四rank七bucket、污染、teacher/chunk logits及16条输出一致，LOAD零capture。吞吐1140.389→1143.602 token/s，显存17239→17257 MiB/卡，进程启动18.726→19.014s。新增7.03 MiB固定arena未换来原池相应缩减，不默认化、不重测挑优。GPU4–7已清理，10:00–13:00 reserve保留。见[实验与边界](../experiments/2026-12-06-cumulative-schema-gpu.md)。

- **最新累计CPU建设**：每步输入、CPU attention元数据、权重host缓冲纳入schema，76/76检查通过。B64/C64共享device输入包34,816 B，替代原bucket合计69,088 B；加载双缓冲关闭后自有live bytes=0。继承激活arena与原workspace/自动KV，GPU统一待验。见[实现与成本边界](../experiments/2026-12-05-step-resources.md)。

- **最新CPU建设**：生命周期偏序规划、模型激活arena、物理storage账目，64/64相关检查通过，含真实CPU TP2和Qwen/Llama前向、KV、批量prefill及污染。Qwen3-32B TP4静态192个激活声明规划为两个槽位7.03125 MiB/rank；无新GPU收益数据。入口、源码身份与待验范围见[建设记录](../experiments/2026-12-05-activation-arena.md)。

- **原始基线对比（最新跨框架，去重前五轮）**：SG92.469±0.691→Ember128.194±4.158 token/s（+38.64%），进程→Ready31.141±0.245→18.501±0.157s（短40.59%）；每卡显存五轮均少8.25–8.96 GiB。SG/Ember顺序交替，每轮新进程LOAD、预热清缓存后测一次；全部输出一致，SG原始隔离核验通过。GPU4–7清空、claim已释放、原预约保留；[完整数据](../experiments/2026-12-06-current-stock-mean-comparison.md)。

- **紧凑分配后原始基线对比（此前单轮）**：紧凑分配后两边各一次新SAVE/LOAD，同Qwen3-32B TP4/C4/context4096/79872可用KV。SG92.777→Ember118.834 token/s，进程→Ready31.030→18.602s；请求后少8.25–8.96 GiB/卡。Ember KV160 MiB、trim32 MiB；四组及跨引擎输出一致，原SG未加载Ember优化；GPU4–7清空、claim已释放、预约保留。见[本轮结果与跨轮变化](../experiments/2026-12-06-current-stock-packing-comparison.md)。

- **前缀复用后原始基线对比（历史）**：前缀复用修复后，同Qwen3-32B TP4/C4/context4096/79872可用KV，SG91.444→Ember130.328 token/s；进程→Ready 31.613→18.064s，Ember请求后每GPU少8.16–8.86 GiB。两边重复性及跨引擎4×32输出全部一致，原SG未加载Ember优化，SG恢复七图/rank、Ember零capture；GPU4–7清空，预约保留。见[最新复测](../experiments/2026-12-06-current-stock-refresh-comparison.md)，[修复前对照](../experiments/2026-12-06-current-stock-long-comparison.md)及[C16短上下文旧记录](../experiments/2026-12-05-current-stock-comparison.md)保留。

- **自动 KV（最新）**：Qwen3-32B TP4、非 fused FlashInfer、batch/context64、C16/32输出；两组各一次 SAVE/LOAD。schema 回收896 MiB/rank workspace，自动投入217 MiB扩大 KV；LOAD 重算21→0，单次吞吐679.79→1131.12 token/s（+66.39%），allocated 净减679 MiB/rank。CPU65项通过，固定 logits 与各组 SAVE/LOAD 精确一致、LOAD零capture；跨容量3条请求的BF16分叉经定点审计重现并符合原数值门槛。源码 `auto-kv-20261205/source`，新预算合同要求新SAVE；见[结果与适用边界](../experiments/2026-12-05-auto-kv-capacity.md)。

- **执行资源扩展（最新）**：每 rank 239 个命名资源、203 个 storage 接入合同；CPU 42 项通过。TinyLlama TP4 基线 LOAD、候选 SAVE/LOAD 各一次，logits/token 逐位一致、LOAD 零 capture。LOAD allocated/reserved/device used 与基线完全相同；API 启动 12.0174→11.9148s、C8 冷吞吐 2662.09→2795.34 token/s。源码冻结于 `execution-resources-20261205/source`，GPU0–3 已清空、原预约保留。见[轻量记录与边界](../experiments/2026-12-05-execution-resources.md)。

- **资源规划（本轮）**：同 KV 的五轮交错 A/B/C 消融表明 schema 独占接入开销低于 0.31%，共享后吞吐基本持平，float workspace 从 1024 降为 128 MiB/rank，allocated/reserved/device used 均减少 896 MiB/rank。固定共享策略把 KV 从 40 增至 257 blocks 后，C16 冷吞吐 3275.69→5267.39 token/s，重算 21→0；这是固定预算/负载容量实验，不是 H20 整卡 OOM 或自动 KV 扩容能力。最终代码 TinyLlama 与 Qwen3-32B fused 的 native/SAVE/LOAD 均通过，LOAD 零 capture；Qwen3 不宣称新增性能收益。相关 CPU 回归 80 项通过。见[完整实施与失败记录](../experiments/2026-12-05-resource-schema.md)。

- **TinyLlama TP4 / 25→32 / C1**：Ember API 启动 11.756603s、571.47 token/s；原始 SGLang + Foundry 15.804526s、423.71 token/s。Ember 为同日上一轮数据，非同期交错 A/B；启动排除构造器外部 import，不能与 HTTP Popen→health 比较。两组 32 token 相同。见[旧基线对照](../experiments/2026-12-05-stock-tinyllama.md)。
- **TinyLlama 精度**：原门槛 NRMSE≤2%、max_abs≤1.0 不变，最终 C16 压力 max_abs 1.296919→0.328081；22 个实际请求/608 位置独立 FP32 审计通过。冷/热近分数 greedy 可分叉，同配置 SAVE/LOAD 仍逐位一致；不能声称普遍序列等价。见[精度修正](../experiments/2026-12-05-bf16-residual.md)。
- **恢复计时**：TinyLlama 最慢原生 graph_build 21.610ms，完整 materialize 1.135687s（含 warmup/重叠）；Qwen3 统一路径历史最慢 graph_build 85.411ms、Popen→health 18.064508s。不同模型/版本/范围不可混比，历史约 44ms/52ms 不是当前保证。
- **多请求收益**：Qwen3 C8 冷/热单轮 743.595/825.937 token/s，对应旧实现 474.487/471.712；同时启动 17.963→23.373s 回退，原因未隔离。TinyLlama C8 冷/热为 3334.24/4038.21，无旧版合格吞吐基线。见[批量执行](../experiments/2026-12-05-prefix-batched-prefill.md)。

这些实验分别对应各自冻结源码，不能将所有历史最优数字拼成当前版本性能。执行资源合同扩展验证了 TinyLlama TP4；最新自动 KV 优化验证了 Qwen3-32B TP4 非 fused FlashInfer 路径。

## 后续边界

资源管理schema与图恢复研究均暂停。默认prefill流水及decode设备直连已完成并保留；随后GEMM/TP两块流水通过正确性但无收益，已按用户要求撤回；SAVE预备prefill MLP段也已按用户要求撤回；剩余候选正在试验。最新证据以上方记录为准；以下资源方向未完成候选保留为历史记录，不作为当前待办。

长上下文KV连续slab、在途prefill复用、物理组紧凑分配及当轮前缀生产者去重已累计保留。最新紧凑分配让同缓存内容的组内闲置容量1248→32 MiB/卡，继续沿用固定VA、引用与图租约；下一步选择需能减少剩余实际资源开销，避免仅扩大资源声明。当前正式负载为连续保留16组前缀，与此前单批跨框架实验分别记录。

统一资源计划已完成attention共享、四类执行资源、workspace预算转KV及decode整数工作区定容的GPU验收。最新定容取得显存收益；随后通信融合与固定attention规划均无收益，已撤回；激活/step arena通过Qwen3非fused路径GPU正确性，但无新增收益，继续显式开启。权重host回收GPU待验。单项归因使用对应冻结版本，不拆成独立实现。编译状态、其他图内激活与admission尚未接入，新增elastic_kv已实现运行中物理映射增减；权重复用尚未实现。

不自动继续图恢复优化。后续由用户选择完善模型/后端资格、长上下文与不同负载、调度与 prefix 规模化，或补同版本质量/性能对照。保留原生持久化合同，不复制模型专属图生命周期、不堆积恢复策略开关。

原始证据保留在 h20 `/home/kanascale/Ember/experiments/runs/` 与本地 `experiments/results/`；具体目录、hash、失败记录由核心报告索引。`docs/reports/` 私有，不纳入提交。最后 GPU 作业已清理并保留 reserve；未来实验必须重新取得有效分配，历史 GPU0–3 授权不自动延续。

前一轮文档集成检查（非本轮资源实现）：364 份 Python 源码 AST 与 pyproject TOML 解析通过，798 处本地文档链接无缺失，20 份文档归档逐文件 SHA256/CRC 通过。与当时 h20 合格 `source-final` 的 166 份源码按 LF 归一后 SHA256 全同；隐藏 GPU 的 CPU 回归共 83 项，79 通过、4 跳过。该轮日志保留在 `experiments/runs/doc-integration-20261205/`。当前资源实现的验证与版本见上方实施报告，不能沿用这些旧测试数字。

整理前完整状态、接口与入口快照和 15 份阶段记录见[文档归档](../experiments/native-engine-history.md)。跨 rank 技术合同见[历史绑定契约](legacy-binding-contracts.md)，架构取舍保留在[决策记录](decisions.md)。
