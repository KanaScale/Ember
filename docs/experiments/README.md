# 核心实验与证据索引

启动实验前先核对[启动复现清单](startup-checklist.md)，统一缓存准备和计时边界。

- [2026-12-29 · 原生 vLLM 与 Ember 复用同版算子](2026-12-29-vllm-throughput.md)。TP4 C64，核对稳态、全批吞吐和请求更替期间的差异。

- [2026-12-29 · TP4 两套算子的启动拆解](2026-12-29-vllm-operators-tp4.md)。融合通信依赖、权重等待点、稳态吞吐和同前缀选词差异。

- [2026-12-29 · 两套算子下的权重等待对照](2026-12-29-vllm-operators.md)。Qwen3-32B TP2，直接绑定 vLLM 0.36.0 的六个算子入口，核对启动、吞吐与输出。

- [2026-12-29 · vLLM TP4 的 PyNCCL 用途](2026-12-29-pynccl.md)。逐卡区分通信预热与请求期 logits 汇总。

- [2026-12-26 · TP2 单槽 1–64 MiB 性能曲线](2026-12-26-weight-slot-sweep.md)。Qwen3-32B TP2 独立传输，步长 1 MiB，20 MiB 首测最快，18–22 MiB 在复核异常点后相差不足 1%。

- [2026-12-26 · TP2 锁页缓冲区大小对照](2026-12-26-weight-slots.md)。Qwen3-32B TP2 独立传输每槽 16 MiB 最快，较 64 MiB 首轮缩短 19.6%，反序缩短 12.6%。完整 GPU 权重一致，未改生产默认值。

- [2026-12-26 · 传输计划为何填槽更慢](2026-12-26-weight-fill.md)。固定 TP4 分片拆分写入位置、槽复用和 H2D 提交时机。

- [2026-12-26 · TP2 滑动窗口注册文件页](2026-12-26-weight-mmap.md)。Qwen3-32B TP2，GPU 2–3。独立传输双槽 1.326 秒，直接注册文件页单窗口 4.257 秒、双窗口 3.708 秒。完整权重一致，注册开销超过基线，默认关闭。

- [2026-12-26 · TP 多 rank 协同读取权重](2026-12-26-weight-coop.md)。Qwen3-32B TP2，GPU 2–3，同进程搬运 1,256 → 1,336 ms。完整 LOAD 首轮 Ready 晚 142 ms，反序早 253 ms，反序提前 257 ms 开始读取。未见稳定加速，默认关闭。

- [2026-12-26 · TP2 写合并与独立提交](2026-12-26-weight-overlap.md)。独立提交两轮 Ready 提前 20 和 67 ms，纯传输有填槽长尾。两项默认关闭。

- [2026-12-26 · 关闭 Native LOAD 的 TP4 权重传输对照](2026-12-26-weight-only.md)记录每卡填槽、提交和等待时间，单列 Rank 2 长尾。

- [2026-12-26 · Qwen3 TP4 层数与执行镜像](2026-12-26-image-depth.md) · [CPU 耗时曲线](../figures/2026-12-26-image-depth.svg)。分开测量模型构造、镜像恢复、共享校验和激活区准备。
- [2026-12-24 · 三框架启动复测](2026-12-24-startup-timeline.md) · [同轴时间线](../../figures/timeline/comparison-en.png)。统一预热后，Ember、SGLang、vLLM 分别在 4.814、44.183、45.741 秒就绪。
- [2026-12-23 · LOAD 初始化副作用分析](2026-12-23-init-effects.md) · [CPU 原型](../research/init_effects/effects.py)。复算六次启动，区分重复写入、必要绑定与跨卡等待。
- [2026-12-23 · 启动时间与主机缓存](2026-12-23-startup-cache.md)。区分依赖文件缓存、权重预读和再次访问对新进程启动的影响。
- [2026-12-21 · Ember、vLLM 与 SGLang 吐词正确性](2026-12-21-token-correctness.md)。92 条受控请求、4 条开放生成及同前缀逐位置复核。
- [2026-12-18 · 包结构调整](2026-12-18-package-layout.md)。TP4、EP4、DP4 的输出、LOAD 启动、稳态吞吐与显存对照。
- [2026-12-18 · 启动归因](2026-12-18-import-attribution.md) · [导入时间线](../figures/2026-12-18-import-attribution.svg)。并行拉起、移植、注册与可选依赖的六组对照。
- [2026-12-18 · P73 后的五组引擎对照](2026-12-18-cross-engine.md) · [交互曲线](../figures/2026-12-18-cross-engine.html)。同卡比较 Ember、vLLM、SGLang 及两种 Foundry 集成的启动、C64 稳态和实际显存。
- [2026-12-18 · P72–P73](2026-12-18-capability-service.md)。专家别名 SAVE / LOAD、HTTP 终态与缓存隔离、C64 启动复核。
- [2026-12-18 · P71 重复率补测](2026-12-18-mixed-traffic.md)。八种请求组合、短输出复核、前瞻消融与验证图诊断。
- [2026-12-18 · P71](2026-12-18-mixed-tail.md)。混合投机尾段定位、验证图、普通请求前瞻及默认回归。
- [2026-12-18 · P69–P70](2026-12-18-precision-mixed.md)。EP2 与 EP4 数值对齐、混合投机调度、整批耗时拆解与 C64 回归。
- [2026-12-18 · P64–P68](2026-12-18-layout.md)。等价注册、KV 整头复制、上下文短桶、混合副本、TP2/EP4 与 C64 回归。
- [2026-12-18 · P60–P63](2026-12-18-composition.md)。图文 TP2、EP2 路由、版本恢复、持久层预取和 C64 复测。
- [2026-12-18 · P55–P59](2026-12-18-inheritance.md)。混合启动、请求控制、普通采样、分布式 MTP、视觉合批及同卡 C64 复测。
- [2026-12-18 · P51–P54](2026-12-18-scale.md)。混合 TP2、双图预算、版本切换、持久前缀与默认 C64 回归。
- [2026-12-18 · P46–P50](2026-12-18-continuous.md)。MTP 连续调度与批量图、量化质量对照、EP2 重排负结果和 TP4 回归。
- [2026-12-18 · P42–P45](2026-12-18-extensions.md)。混合 SSE、INT8 专家、LoRA 换槽、MTP 验证图与 C64 回归。
- [2026-12-17 · P36、P38 与 P41](2026-12-17-hybrid-vision.md)。同窗 GPU 反序复测、混合批量图、动态双图验证。
- [2026-12-17 · P38–P40 混合文本、向量与重排](2026-12-17-text-tasks.md)。真实权重、单卡图恢复、HTTP 和 TP4 C64 回归。
- [2026-12-17 · P36–P38 滑窗物理映射与混合状态](2026-12-17-window-state.md)。CPU 回放、Qwen3.5 真实单层与小型混合骨干。
- [2026-12-17 · P34 批量交接与解码分流](2026-12-17-handoff.md)。请求页生命周期、混合执行与 TP4 复测。
- [2026-12-17 · P34 分离部署吞吐定位](2026-12-17-split-serving.md)。按块回收、复用共享内存和整批尾部分析。
- [2026-12-17 · P31–P35 KV 与多副本服务](2026-12-17-kv-service.md)。共享内存、主机缓存准入、双副本对照、分离部署代价与故障恢复。
- [2026-12-17 · P29–P30 弹性 MLA 与物理 KV 上限](2026-12-17-elastic-mla.md)。双平面映射、按需回收与扩容、固定归档和 Qwen3 回归。
- [2026-12-17 · P26–P28 启动能力继承](2026-12-17-portable-startup.md)。MiniCPM3 TP4 的归一化、原生权重绑定、预填充图与反序对照。
- [2026-12-17 · P23–P25 MiniCPM3 整模型恢复与预填充优化](2026-12-17-mla.md)。真实 BF16 权重、FlashInfer 分页 MLA、融合写入、SAVE 预编译和长上下文检索。

- [2026-12-17 · P20–P22 原生低精度执行、分层注意力与 MLA](2026-12-17-precision-plan.md)。FP8 和 INT8 的 C64 实测、KV 压缩、滑窗边界、MLA 图重放及旧 BF16 归档复验。

- [2026-12-17 · P17–P19 混合采样、结构化输出和批量投机](2026-12-17-scored-decode.md)。分数图复用、紧凑回传、GPU 合法 token 筛选、重复序列批量验证及逐阶段 C64。

- [2026-12-17 · P16 全层 LoRA 和运行时换槽](2026-12-17-lora-scale.md)。两套 64 层 rank-16 适配器的 C8 混批吞吐达到图外的 3.72 倍，另核对纯文本 C64 和旧归档兼容。

- [2026-12-17 · P15 多 LoRA 解码图](2026-12-17-lora-graph.md)。C8 混批提高 76.9%，纯文本 C64 另作同版归档对照。

- [2026-12-17 · GPU 采样、请求限额与多 LoRA 混批](2026-12-17-service-extensions.md)。P12 混合采样吞吐提高 11.3%，P14 验证冷、热前缀的适配器隔离和实际开销。

- [2026-12-17 · P10–P11 请求回收与混合采样](2026-12-17-request-control.md)。TP4 并发取消、HTTP 断连与超时，7 条贪心加 1 条采样的混批对照，常规 C64 回归。

- [2026-12-17 · P5–P9 累计功能验收](2026-12-17-service-stages.md)。每阶段单独验证实际功能和原生关闭路径。TP4 反序对照每卡显存相同，最终首条 5.102 秒、C64 1893.5 token/s。

- [2026-12-17 · 多格式量化与真实图文并发](2026-12-17-precision-llava.md)。Qwen3-32B TP4 图恢复、C64 与固定答案检查，LLaVA-1.5-7B TP4 图文四路并发和 CPU 编码线程对照。

- [2026-12-15 · Native LOAD N0–N3](2026-12-15-native-bootstrap.md)。TP4 同档启动，新进程首条提前 71 / 140 ms，通用常驻首次提前 337 ms，保留图重载提前 53 ms，含首版回退和调整依据。

- [2026-12-15 · 按 rank 持久化连续权重（已撤回）](2026-12-15-weight-image.md)。Qwen3-32B TP2 预恢复激活，首条快 21.7 ms / 慢 79.8 ms，镜像额外占用 61.03 GiB 磁盘，未观察到稳定加速。

2026-12-15 [无权重镜像预恢复与工作区回收](2026-12-15-prepared-image.md)。TP2 直接预恢复每卡 32 张图，首次激活完成 32 token 提前 374 ms，空闲显存增加 1257 MiB/卡。

2026-12-15 [Resident Runtime](2026-12-15-resident-runtime.md)。Qwen3-32B TP4 常驻首次加载首条 2.15–2.17 秒，保留图重载 1.41–1.45 秒。单列进程准备、卸载和空闲显存。

2026-12-15 [通信与图外内核前移 SAVE](2026-12-15-image-startup.md)。Qwen3-32B TP4 完整组首条提前 185 / 81 ms，仅通信方向不一，稳态低 0.65% / 0.06%。

2026-12-15 [可恢复执行镜像](2026-12-15-execution-image.md)。Qwen3-32B TP4 消除 LOAD 模型与参数对象构造，修正首次通信分配的延迟导入。首条晚 23 ms 或早 84 ms，稳态变化方向不一。

2026-12-15 [P0-4 通信就绪、prefill 规划与图交接](2026-12-15-graph-handover.md)。提前构图未获启动收益，实验补丁保留。LOAD 复用 SAVE 布局减少 44 次规划，首条结果方向不一致。

2026-12-15 [Native LOAD 的权重恢复和启动收益](2026-12-15-native-load.md)。Qwen3-32B TP4 四组同归档消融及反序复测，主机准备前移省 49 / 72 ms。解除权重传输对参数对象的依赖已验证，端到端增量未稳定。

2026-12-15 [SAVE 权重传输计划](2026-12-15-weight-transfer-plan.md)。TP4 每卡拷贝 717 → 245 次，权重流水线缩短 197 / 86 毫秒。包含图交接、首条结果和 C64 稳态反序对照。

2026-12-14 [资源绑定和归档直绑](2026-12-14-resource-bind.md)。TP4 同归档三组对照及 16 份 rank 计划等价检查。绑定阶段缩短，端到端加速待验证。

2026-12-14 [LOAD 关键路径与启动下限](2026-12-14-startup-floor.md)。同机四卡校准上下文和 717 块传输，分离权重、图交接和进程初始化，列出适合前移到 SAVE 的工作。

2026-12-14 [图外算子准备的五组对照](2026-12-14-startup-prime.md)。串行改并行首条完成提前 93.9 毫秒。独立异步内存池与共享工作区均能在构图时准备，含反序、异常复测和独立 prefill 图验证。

2026-12-14 [将 Ember 启动优化移植到 SGLang + Foundry](2026-12-14-sglang-port.md)。进程并行、索引加载、提前 CUDA 和延后等待累计缩短 37.79%。含同步对照、反序复核和同轮 Ember 参考。

2026-12-14 [免预热需要逐事件恢复吗](2026-12-14-startup-counterfactual.md) 同归档保留 AOT 和异步加载，InitPlan 较完整、精简预热缩短 27.34%、9.35%。连续区间预留达到相近水平。

2026-12-14 [启动优势来自哪里](2026-12-14-startup-fairness.md)。同归档等待消融，TP4、TP2 分别缩短 45.8%、42.4%。附四框架直接引擎对照、调用方分词和 SGLang 图范围消融。

2026-12-14 [十桶配置固定 KV 的显存节省](2026-12-14-memory-ten.md)。保留激活复用，四项优化将请求峰值从 26.75 降到 24.79 GiB/卡，TP4 合计节省 7.85 GiB。

2026-12-14 [局部上限 64 时默认十桶](2026-12-14-default-buckets.md)。旧七桶与新十桶均省略 LOAD 图桶参数，37 行从 B64 转到 B40，稳态 1477.52→1598.74 token/s，整批 +6.94%。

2026-12-14 [额外显存用于 KV 的收益](2026-12-14-kv-ceiling.md)。同一十桶归档，额外 896 MiB/卡达到 42 行，等量吞吐 −1.23%。额外 2 GiB 达到 48 行，等量 +3.55%，整批 +5.23%。

2026-12-14 [同等工作量下的生命周期接纳](2026-12-14-matched-work.md)。离线配对 64 次请求更替，输入和输出 token 数相同，保护组吞吐提高 2.10%。原固定窗口与整批数据并列保留。

2026-12-14 [混合执行成本分解](2026-12-14-mixed-cost.md)。错峰 TP4 保护组窗口内多处理 7 条新请求，净步数变化解释约 72% 的增时。整批用时减少 0.858 秒。

2026-12-14 [生命周期接纳与 Decode 成本](2026-12-14-lifetime-service.md)。错峰 TP4 两阶段 LOAD 对照。相对原规则，保护组平均 TTFT 降低 10.78%，整批吞吐提高 1.31%，稳态下降 2.41%。

2026-12-14 [生命周期感知 KV 接纳](2026-12-14-lifetime-admission.md)。CPU 回放中，同时入场的 Decode 峰值仍为 37，错开入场可达 47，均未超过 225 组 KV，零抢占。

2026-12-14 [平均 TTFT 约束下的整批吞吐规划](2026-12-14-ttft-drain.md)。304 个方案中 8 个可行，选 225 组、9 桶。实测平均 TTFT 降低 14.73%，排空快 1.32 秒，整批吞吐下降 0.28%。

2026-12-14 [KV 容量与 Decode 图桶联合规划](2026-12-14-joint-decode.md)。193 组、8 桶对比 225 组、9 桶，实测稳态 +0.63%，整批 −0.47%，平均 TTFT +2.76 秒。

2026-12-14 [SAVE 预测 LOAD 非 KV](2026-12-14-non-kv-prediction.md)。每卡误差降至 +0.422 MiB，预测与自动绑定均为 225 组。主批增加一行，稳态吞吐下降 0.69%。

2026-12-14 [首次部署预测选桶](2026-12-14-decode-forecast.md)。TP4 222 组 KV 无历史预测选出 B24、B40，主批步数准确，尾批差 1 步。与历史方案稳态持平。

2026-12-14 [SAVE 直接探测 GEMM](2026-12-14-gemm-probe.md)。七桶负载记录加临时单层图选出九桶。旧稠密归档 72 组与新归档 36 组重复投影签名全部匹配，TP4 稳态持平。

2026-12-14 [根据 GEMM 和配对实测选桶](2026-12-14-decode-gemm.md)。TP4 25 GiB/卡，18 桶→9 桶，稳态持平，每卡请求峰值少 22 MiB，归档小 19.59%。

2026-12-14 [仅为有效行规划分段](2026-12-14-decode-live-kv.md)。TP4 同一 B40 归档，39 行单步快 7.33%，C64 稳态提高 3.49%，请求峰值持平。

2026-12-14 [Decode 跳变的算子归因](2026-12-14-decode-nodes.md)。B40 受 KV 分段和 RMSNorm 影响，B41、B49 主要来自 MLP 与 QKV 投影内核切换。

2026-12-14 [上下文长度与图桶收益](2026-12-14-decode-context.md) · [四条曲线](../figures/2026-12-14-decode-context.png) · [CSV](../figures/2026-12-14-decode-context.csv)。TP4 四档长度均在 B40→41、B48→49 跳升，B39→40 对长度敏感。

2026-12-13 [B1–B64 解码成本曲线](2026-12-13-decode-curve.md) · [图](../figures/2026-12-13-decode-curve.png) · [CSV](../figures/2026-12-13-decode-curve.csv)。TP4 固定 2560 token，64 个满桶和 6 个补齐点。B39–B41、B48–B49 有明显耗时跳升。

2026-12-13 [按负载和显存预算选择解码图桶](2026-12-13-decode-auto.md)。Qwen3-32B TP4、28 GiB，自动增补 B56 和 B24 后填充少 74.22%，稳态持平，整批提高 0.91%。

2026-12-13 [每四行一档的 Decode 图桶](2026-12-13-decode-step4.md)。八桶 → 18 桶，填充 12042 → 50 行，B20 尾批排空快 0.499 秒，稳态持平，每卡多 26 MiB。

2026-12-13 [增加 B36 解码图](2026-12-13-decode-b36.md)。Qwen3-32B TP4 固定 217 组 KV，B36 单步 GPU 中位耗时 15.192 → 12.146 ms，C64 稳态吞吐 +12.52%，请求峰值 +2 MiB/卡。

2026-12-13 [显存复用、KV 容量与吞吐](2026-12-13-memory-attribution.md) · [论文图](../figures/2026-12-13-memory-attribution.pdf)。Qwen3-32B TP4 固定 KV 时，attention 共槽实省 896 MiB/卡。固定 24 GiB/卡时，省下的空间增加 28 组 KV，主批量 27 → 32，C64 稳态吞吐提高 3.71%，整批提高 13.35%。

2026-12-13 [高到达率下的 Ember、SGLang 与 vLLM](2026-12-13-external-rate.md) · [积压曲线](../figures/2026-12-13-external-rate.pdf)。4.44、5.92、7.40 请求/秒时，Ember 默认策略严格达标 271、25、0 条，SGLang 与 vLLM 三档均为 0 条，每组 444 条。

论文和实验报告使用的关键图片、交互 HTML、SVG 和 PDF 统一放在 [docs/figures](../figures/)，正文用相对路径引用。

2026-12-13 [积压恢复期间穿插解码步](2026-12-13-backlog.md) · [到达时段热图](../figures/2026-12-13-backlog.pdf)。固定 4.44 请求/秒，积压后穿插纯解码步使两轮严格达标从 267 / 272 增至 308 / 309 条（每组 444 条），第 30 秒后到达的 295 条均达标。C64 稳态 1875.10 → 1875.43 token/s。5.92 请求/秒时仅多达标 3 / 7 条，基本达标减少，全程输出吞吐低约 1.3%。

2026-12-13 [固定动态 prefill 参数的到达率对照](2026-12-13-arrival-rate.md) · [论文图](../figures/2026-12-13-arrival-rate.pdf)。Qwen3-32B TP4 固定参数，动态组在 1.48、2.96 请求/秒时全程严格达标率为 97.3%、93.7%。3.70 请求/秒时每秒完成 2.83 条严格达标请求，为实测最高值。5.92 请求/秒时仅 5.6% 达标，7.40 起两组均为零。

2026-12-13 [Ember 动态 prefill 与历史基线对比](2026-12-13-p03-dynamic-prefill.md) · [交互图表](../figures/2026-12-13-p03-dynamic-prefill.html) · [论文 PDF](../figures/2026-12-13-p03-dynamic-prefill.pdf)。分列启动以来的基本与严格达标数、出词延迟、积压、显存及独立 C64 稳态对照。

2026-12-13 [动态 prefill 默认启用](2026-12-13-default-prefill.md) · [统一放行对照图](../figures/2026-12-13-default-prefill.pdf)。同归档 Qwen3-32B TP4，444 条持续到达请求严格达标 37 → 416 条。C64 稳态均值 1884.27 → 1877.47 token/s（-0.36%）。

2026-12-13 [按首 token 截止时间调整 prefill](2026-12-13-deadline-prefill.md) · [同一时刻放行的对照图](../figures/2026-12-13-deadline-prefill.pdf)。Qwen3-32B TP4，从固定 512 改成动态限额，就绪后清空同一批 21 条请求由 8.03 秒缩短至 6.34 秒，排空后严格达标 410 → 416 / 444。

2026-12-13 [持续到达出词停顿与混合批限额](2026-12-13-streaming-prefill.md) · [论文图](../figures/2026-12-13-streaming-prefill.pdf)。同一份 TP4 LOAD 归档下，444 条持续到达请求的严格达标数从 36 提高到 410（8.1% → 92.3%）。C64 稳态 1874.36 → 1879.85 token/s，未观察到回退。

2026-12-13 [P0-3 从启动到达标服务](2026-12-13-p03-service.md) · [交互曲线](../figures/2026-12-13-p03-service.html) · [论文图](../figures/2026-12-13-p03-service.pdf)。Qwen3-32B TP4，444 条请求从进程启动起按计划到达。150 秒内 Ember、SGLang + Foundry、SGLang、vLLM 基本达标 411 / 231 / 171 / 173 条，严格达标 32 / 28 / 17 / 14 条。

2026-12-12 [TP4 正式路径与反序对照](2026-12-12-tp-production.md)。Qwen3-32B TP4、C64、每卡 32 GiB，Ember 两轮稳态 1879.4 / 1881.3 token/s，较 SGLang 高 3.09% / 3.30%，较 vLLM 高 4.39% / 5.54%。

2026-12-12 [TP4 C64 吞吐差距定位](2026-12-12-tp-turnover.md)。请求更替段拆分、混合注意力 CUDA event 与 KV 回收消融。同归档 LOAD 诊断 1704.7 → 1887.6 token/s。

2026-12-12 [P0-2 外部启动基线](2026-12-12-p02-external.md) · [图与权重冷热时序](../figures/2026-12-12-p02-timing.svg)。同一上游 SGLang 的在线捕获／Foundry × 串行／TP4 预取研究扩展，对照稳定版 SGLang、vLLM、常驻权重及完整 Ember LOAD。

2026-12-12 [CUDA 初始化期间提前构建 TP 模型](2026-12-12-early-meta.md)。Qwen3-32B TP4 最晚开始读权重提前 117 / 104 ms，Ready 均值缩短 128 ms，反序时晚 16 ms。C64 稳态均值 +0.15%。含撤回的通信提前绑定与 Foundry 线程归属验证。

2026-12-12 [原生权重传输 C64 稳态吞吐](2026-12-12-steady-transfer.md)。Qwen3-32B TP4，预热后 128 条长请求，稳态 1674.17 → 1677.64 token/s（+0.21%），整批 +0.07%，逐 token 一致，未观察到回退。

2026-12-12 [原生双缓冲权重传输](2026-12-12-native-transfer.md)。同一 Qwen3-32B TP4 归档两次配对 LOAD，Ready 提前 691 / 272 ms，首个正确请求提前 721 / 264 ms。含反序复测、权重关键路径、GPU 逐位探针及离线证据。

2026-12-12 [合并 TP 通信缓冲区与精简资源规划](2026-12-12-packed-tp.md)。Qwen3-32B TP4，Ready 7.855 → 7.408 秒（−5.69%），首个正确请求 8.311 → 7.886 秒（−5.12%）。含两项消融、无收益的提前规划实验和离线复算。

2026-12-12 [图外 prefill 离线编译与权重提前传输](2026-12-12-first-use.md)。Qwen3-32B TP4 同归档 LOAD，Ready 8.242 → 7.891 秒，首段等待 1413 → 237 ms，首个正确请求 9.899 → 8.378 秒（−15.4%）。首批调用定位到 CuTe 编译、Triton 缓存键和 FlashInfer 加载，含两阶段消融及逐卡证据。

2026-12-12 [InitPlan 与等待位置消融](2026-12-12-load-init-pair.md)。固定通用并行、提前 H2D 和图集，Qwen3-32B TP4 的常规恢复 → InitPlan → 延后等待，HTTP Ready 11.684 → 8.540 → 7.993 秒，首个正确 32 token 请求完成 11.958 → 10.162 → 9.670 秒（−19.1%）。反序复测延后等待仍净省 0.600 秒。[时间分解](../figures/2026-12-12-load-init-pair.svg)

2026-12-12 [同归档启动流水消融](2026-12-12-load-stage-pair.md)。Qwen3-32B TP4，阶段串行 → 完整流水，HTTP Ready 15.134 → 8.466 秒（−44.1%），首个 32 token 请求提前 6.603 秒完成。[四 rank 时间轴](../figures/2026-12-12-load-timeline.html)

2026-12-12 [固定 cohort 单图消融](2026-12-12-cohort-replay.md)。同归档、193 组 KV，关闭 `2048×16` 重放后吞吐 1569.85→1571.75 token/s，仍高于同期原调度 6.68%。主要收益来自调度，首条内容仍晚约 7.7 秒。

2026-12-12 [FA3 修复与主动图调度](2026-12-12-fa3-graph-scheduling.md)。相同输入上的重复比较不再出现差异。对齐小混合图使回放率达到 92.14%，吞吐下降。轮转长请求复用 116 次纯 prefill 图，吞吐相对仅修 FA3 提高 4.54%。

2026-12-12 [Mixed Forward 实测选桶](2026-12-12-mixed-tuned.md)。SAVE 持久化 30 种行数的分派结果，LOAD 显存峰值少 24 MiB/卡，冷 C64 吞吐下降 0.45%。含普通 FA3 重复执行差异的隔离结果。

2026-12-12 [Mixed Forward 性能分解](2026-12-12-mixed-profile.md)。同输入配对、正常服务时间线和 26 步受控复核。小批次贡献主要收益，FA3 有 3 个隐藏状态差异。

2026-12-12 [Mixed Forward 单形状](2026-12-12-mixed-backbone.md) 与[有界填充分桶](2026-12-12-mixed-buckets.md)。Qwen3-32B TP4，冷 C64 单形状对分桶，混合批次覆盖 3.56%→85.54%，受控 26 步总耗时下降 5.92%，整批吞吐提高 0.32%。

2026-12-12：[固定 KV 容量消融](2026-12-12-kv-fixed-ablation.md)。Qwen3-32B TP4、C64，193→168 组，吞吐下降 13.14%，主批 32→27。两组零抢占，差距集中在最后 20 条请求。

2026-12-12：[历史诊断材料归档](../../archives/experiment-diagnostics-2026-12-12.md)。13份已被现行结论替代的文档和46个独立诊断脚本移入双端校验压缩包；当前EP、Runtime与固定显存预算的复现入口留在原路径。

2026-12-12：[Ember EP 验证报告](../Ember_EP_验证报告.md)。汇总三框架并发、十六常驻请求最终复测、SGLang + Foundry C4 三张表，并概括 LOAD、EP 执行和并发接纳优化。

2026-12-12：[EP C4 Ember 与 SGLang + Foundry](2026-12-12-ep-c4-ember-foundry.md)。GPU4–7 同机、四常驻请求且各 rank 预热后，Ember 完整累计 LOAD Ready10.528s/C4 686.195 token/s，SGLang+Foundry LOAD 37.372s/C4 495.045；Foundry四rank各恢复并使用1个decode图。首轮单rank预热导致Foundry C4仅212.224，正式表使用两组一致预热条件。

2026-12-12：[EP C4 回退与 C16 接纳优化](2026-12-12-ep-c4-c16-followup.md)。十六槽 C4 从530恢复到约647，最终四槽/十六槽同机配对639/629；HTTP backlog与大突发5→10ms接纳让C16由967增至最终1806，同时段SGLang1802，基本追平。完整16批形输出可复现；原生16行专家及CuTe调参无收益。

2026-12-12：[EP 十六常驻请求验收](2026-12-12-ep-max-requests16.md)。完整累计配置 `--max-batch 16` 新SAVE/LOAD，C16吞吐676.323→967.080 token/s（+43.0%），21条输出逐token一致、零LOAD capture；C4回退18.2%，十六行专家仍可优化。

2026-12-12：[EP并发三框架补测](2026-12-12-ep-concurrency-three-frameworks.md)。GPU0–3 C1/C4/C16：Ember完整累计LOAD Ready10.731s、吞吐181/648/676；SGLang四槽229s、186/623/551；vLLM每副本四槽62s、168/533/1085。SGLang十六槽C16达1874，vLLM总四槽C16为508，说明高并发排名受常驻容量主导；Ember当前EP attention DP上限四槽。

2026-12-11：[EP 设备 token 接力与通信缓冲区试验](2026-12-11-ep-relay-throughput.md)。完整 fused + attention DP 同归档两组配对 relay 吞吐+1.84%/+3.64%，输出一致、显存不变；通信缓冲区借用收益未稳定，已撤回。下一重点为每层专家归约与 GEMM。

2026-12-11：[EP 吞吐机制复测](2026-12-11-ep-throughput-followup.md)。融合 prefill 下旧 EP/attention DP 同配置吞吐328.001→353.413 token/s（+7.75%），输出一致、LOAD Ready持平；相比此前启动优先的 eager prefill，新 EP 吞吐约273.7→352.8 token/s，但 LOAD Ready 增约1.8s。

2026-12-11：[EP attention DP 与图内贪心输出](2026-12-11-ep-attention-dp.md)。Qwen3-30B-A3B 纯 EP4 四并发各128 token，同配置吞吐261.792→273.726 token/s（+4.56%）、请求峰值每卡少286MiB，输出逐 token 一致、LOAD 零 capture；BF16 ReduceScatter 因数值分叉撤回。

2026-12-11：[EP 数值、启动与长输出验收](2026-12-11-ep-three-gaps.md)。真实 Qwen3-30B-A3B 纯 EP4 的默认/完整 fused/混合模式，四并发各128-token吞吐80.877/335.152/255.430 token/s，请求期峰值显存20,375/20,065/20,337MiB/卡；混合模式复用 fused 归档，将 Ready10.329→8.525s，固定上下文 logits 与旧 EP 完全一致。缓存与后台预编译无启动收益。

2026-12-11：[EP 本地专家 fused MoE](2026-12-11-ep-fused-local-experts.md)。真实 Qwen3-30B-A3B 纯 EP4 四并发16-token墙钟1.061→0.303s、五条输出一致、零capture；LOAD Ready8.125→9.924s，保留吞吐优先 opt-in。

2026-12-11：[EP4 权重流水与 InitPlan 启动优化](2026-12-11-ep-initplan-startup.md)。真实 Qwen3-30B-A3B 纯 EP4 LOAD Ready10.519→8.125s、零 capture、五条输出与旧 EP 全同；额外 prefill 前移试验把成本转移到首次请求，已撤回。

2026-12-11：[原生 Qwen3 MoE EP 与实模型验收](2026-12-10-native-ep.md)。小模型纯/混合 EP 四卡 SAVE/LOAD 通过；真实 Qwen3-30B-A3B 纯 EP4 LOAD Ready10.519s、零 capture，HF 贪心序列存在 BF16 分叉，严格数值等价待定位。

已完成：[快照清理与环境准备](2026-12-08-workspace-environment.md)。233 处旧展开源码去重归档，净释放约 599 MiB；主目录 44 CPU 检查及普通 SG/SG+Foundry/Ember 各一次短请求通过，128 token 完全一致、Ember 四 rank 零 capture。配置已修正，默认一轮；GPU 清空、reserve 保留。

待执行：[下一轮框架性能对照方案](2026-12-08-comparison-v2-plan.md)。增加正常优化的原生 SG 与持久化兼容配置配对，更新七场景，并按优先级补长输出、仅公共前缀热缓存和持续到达/SLO；统一客户端与服务端时间线，区分调度、执行和发布。每单元一次；新增 harness 能力待实现，本次只准备方案、未用 GPU。

最新结果：[有界物理KV前瞻映射](2026-12-08-kv-lookahead.md)。保留既有优化，在预算内最多提前映射4组、预览64token需求，逻辑页/chunk/图保持，复用原归档。各一次LOAD：短请求116.412→116.579（持平），C16 1452.343→1502.977（+3.49%）；稳定P99 17.191→10.333ms、全段P99 19.452→10.554ms，显存不变。诊断确认第32token处的映射前移至入场前几步，稳定段每rank新增映射1→0；全段最大仍22.929ms，主要剩余尖峰在第1→2token。53 CPU、全部输出/零capture、EOS及trim通过；最终candidate-source/candidate，五份生产增量。两个claim已释放、reserve保留，后续优先入场阶段尾延迟；边界见报告。

历史数据补充：[C64出词时间线复核](2026-12-08-c64-stream-review.md)。离线核对原9波次，两种SG每轮63个长间隔全部在第1→2token，约占累计等待98.3%；第二token集中到达，后续第2→32token约0.54s。全部SSE均单token增量，服务日志支持prefill阶段延后decode推进。原C64约28倍首末跨度差是服务调度现象，不能称kernel倍率；原短请求/热前缀慢6–7%属于优化前版本。生产未改、未用GPU，详见证据及边界。

最新结果：[decode页表调度与共同停顿定位](2026-12-08-decode-gap.md)。保留准备融合/紧凑上传，新增页表形式的host/RPC元数据；同配置各一次LOAD短请求116.722→116.623（−0.08%，持平）、C16 1451.619→1469.801（+1.25%），显存不变。C16调度3.944→0.082ms、发布到客户端4.868→0.487ms；稳定P99 19.596→14.337ms，全段P99 19.928→21.471ms。诊断将约第32token共同停顿定位到KV映射更新8.56–10.50ms，尚未消除；优先拆driver调用并研究预算内物理预备，不改变逻辑页/chunk。FA2固定planner无整批收益已撤回，实验保留。57 CPU、正式/诊断输出及零capture通过；最终candidate-source/candidate复用上轮归档，GPU清空、reserve保留，细节见报告。

最新结果：[decode准备融合与紧凑上传](2026-12-08-decode-prepare.md)。在Tensor Core＋动态split上累计，短请求/C16各一次LOAD吞吐109.728→116.411（+6.09%）、1340.862→1460.481（+8.92%），每卡少6 MiB；同机SG整批吞吐领先2.40%/23.50%，稳定decode短请求仍慢2.06%、C16均值基本追平。Q/K norm＋RoPE＋KV复用原准备kernel并持久化合同，需新SAVE；paged输入上传2 MiB→2 KiB，复用融合归档。完整输出、零LOAD capture和相关CPU验证通过；最终source-v2/candidate-packet、results/ember-archive，94份源码一致。GPU清空、reserve保留。C16约19ms共同停顿使稳定P99升至18.932ms，下一步优先定位停顿及短请求图外间隙，细节与边界见报告。

最新结果：[持久化Tensor Core decode](2026-12-08-tensor-core-decode.md)。基于SG算子对照接入FA2与动态split-KV，沿用原执行/资源/SAVE/LOAD主线，匹配已验证执行签名时默认启用、无新开关，需要新SAVE。短单请求/C16各一次LOAD，吞吐106.159→109.470（+3.12%）、1154.761→1351.106（+17.00%）；稳定间隔9.243→8.996、12.506→10.788ms，显存不变。33 CPU、局部跨长度重放、新SAVE及LOAD完整输出/零capture通过；生产仅两份文件变化，最终归档为tensor-core-decode-20261208/results-split/ember-archive。GPU清空、reserve保留；短请求尾部、启动增量与适用边界见报告。该准备融合现已完成，见最新结果。

前轮定位：[SG/Ember decode算子对照](2026-12-08-sglang-decode-comparison.md)。同短单请求/热前缀C16，稳定周期SG 8.29/10.07ms，对比Ember 9.23/12.49ms；C16 attention约1.56对3.10ms，是最大明确差距。GEMM内核和耗时基本相同，Q/K norm、RoPE、KV写入还差0.20–0.27ms。该attention方向已由新实验实现验证，后续优先准备链融合及图外页表/slot传输。六组SG输出一致，生产未改，GPU清空、reserve保留；测量边界及条件收益估算见报告。

已完成：[三组指标对照结果](2026-12-08-three-way-metrics-results.md)与[计划](2026-12-07-three-way-metrics-plan.md)。Qwen3-32B TP4/H20 GPU4–7，七场景×三组×三轮；Ember 五场景吞吐领先、两场景落后，21次正式启动均值19.961秒（普通SG 35.026秒、SG+Foundry 33.693秒），全部正式波次完整token一致。

待执行：[三组吐词正确性计划](2026-12-07-three-way-token-correctness-plan.md)。独立进程检验 native 重启、SAVE/LOAD 和跨框架 token ID，首分叉以同前缀独立 FP32 抽查；脚本已准备，尚无新输出结果。

维护日期：2026-12-08。图恢复加速暂时停止。表中数据属于不同冻结版本，单轮结果不能视为稳定排名；每份报告保留配置、原始证据位置、身份与失败记录。

## 核心数据

前轮定位：[decode分阶段时间线](2026-12-08-decode-timeline.md)。原短单请求/热前缀C16各一次基线和诊断LOAD：稳定周期9.23/12.49ms，GPU图占约96%；主机调度/RPC大部分已重叠，结果回收很小。C16发布到HTTP客户端约4.83ms，主要在HTTP线程取出之前。图内GEMM约65%/51%、attention约10%/27%，跨框架优先级已由新对照修正；CPU完整slot列表构建与传输作为发布延迟候选。生产未改，输出/零capture通过，GPU清空、reserve保留；插桩及归因边界见报告。

最新尝试：[采样prefill持久化图](2026-12-07-sampling-prefill-graphs.md)。在首token流水上新增双请求采样图，每rank命中36次，旧图覆盖与调度保持；各一次LOAD吞吐101.420→100.800 token/s（−0.61%），decode平均/P95/P99间隔略升，每卡多6 MiB。152 CPU、新SAVE及两LOAD正确性通过，已撤回无收益增量；94份生产源码恢复首token流水合格版本，候选和证据保留。

最新尝试：[请求接纳时准备KV](2026-12-07-kv-admission-preparation.md)。各一次LOAD吞吐101.098→93.134 token/s（−7.88%），decode P95 51.089→590.754ms，显存相同。160 CPU及两LOAD正确性通过；KV更新244→4，但未命中图的prefill批次53→85。已撤回，候选和证据保留。

最新尝试：[连续prefill深度两批队列](2026-12-07-prefill-queue.md)。各一次LOAD吞吐100.965→99.662 token/s（−1.29%）、显存相同；decode平均间隔+1.601ms、P95 +6.718ms。152 CPU及两LOAD正确性通过；96次排队、222次KV边界阻挡、同步仍472次。已撤回实现，保留首token流水基线与实验记录。

最新累计：[采样prefill首token直连与流水](2026-12-07-prefill-token-relay.md)。在合批基线上各一次LOAD吞吐98.143→101.035 token/s（+2.95%），整批少0.597s、显存不变、启动多0.446s；token间隔平均44.072→35.193ms、P95 87.983→51.155ms，P50略升。148 CPU及两LOAD正确性通过，保留实现、复用原归档。

最新累计：[跨请求合批与流水联合调度](2026-12-07-prefill-coalescing.md)。各一次LOAD吞吐85.827→98.344 token/s（+14.58%），整批少3.037s、每卡多110 MiB、启动多0.642s；token间隔平均+0.317ms，P95 +8.023ms，P99/最大值下降。144 CPU、新SAVE及两LOAD正确性通过，保留实现。

最新探索：[图内诊断与prefill后端选择](2026-12-07-prefill-backend-selection.md)。GEMM局部算法/布局无收益；固定FA2模型−0.44%，自适应上下文图+0.45%、每卡多26MiB、启动多0.118s。两次新SAVE及四LOAD正确性通过，两候选不纳入主线，冻结源码与证据保留。

最新探索：[RoPE查表与单warp布局](2026-12-07-prefill-rope-warp.md)。同配置各一次LOAD，RoPE仅+0.13%；单warp局部图快20.24%，完整模型86.051→86.298 token/s（+0.29%），显存不变。133 CPU、新SAVE及两LOAD完整输出/零capture/EOS通过；两候选均未显示明确模型吞吐收益，生产保持末层裁剪合格基线，实验记录保留。

累计[非采样prefill末层裁剪](2026-12-07-prefill-kv-only.md)：在QKV准备融合上，整批不采样时于末层KV写入后结束，省去无消费者的attention/输出投影/MLP及最终norm；原GEMM形状与前序层保持。同配置各一次LOAD，85.150→86.046 token/s（+1.05%），整批少0.251s，每卡少2 MiB，启动多0.471s。133 CPU、局部GPU KV逐位、新SAVE及两LOAD完整输出/零capture/EOS通过；保留`--prefill-kv-only`默认关闭，需新SAVE。94份源码冻结，GPU清空、reserve保留。

累计[prefill QKV准备融合](2026-12-07-prefill-qkv-fusion.md)：根据分块/段图失败与图覆盖证据，优先缩短图内串行路径，将Q/K整理、norm、RoPE和KV写从每层7个kernel合为1个。同配置各一次LOAD，82.386→85.102 token/s（+3.30%），整批少0.793s，每卡少16 MiB，启动持平。131 CPU、局部数值、新SAVE及两LOAD完整输出/零capture/EOS通过；保留`--prefill-qkv-fusion`默认关闭，需新SAVE。94份生产源码冻结，GPU清空、reserve保留。

累计[页尾prefill图](2026-12-07-prefill-tail-graphs.md)：在整段FA3图上增加四种短查询FA2形状、共8个双槽图，沿用原执行与持久化路径。同配置各一次LOAD，81.268→82.334 token/s（+1.31%），整批少0.326s，每卡多118 MiB；119 CPU、新SAVE及两LOAD完整输出/零capture/EOS与复用通过。保留`--prefill-tail-graphs`默认关闭，需新SAVE；93份源码冻结，GPU作业清空，reserve保留。

最新执行优化：[整段prefill持久化图](2026-12-07-prefill-graphs.md)。保留worker准备流水与全部累计能力，各一次LOAD，78.075→81.500 token/s（+4.39%），整批少1.103s，每卡多78 MiB、启动多0.311s。4图/rank、605次重放；118 CPU、新SAVE及两LOAD完整输出/零capture/EOS通过。保留显式入口默认关闭，需要新SAVE。

最新执行优化：[worker准备流水](2026-12-07-worker-preparation.md)。在已有prefill/decode并发与权重流水上，下一步host包及prefill规划提前准备；各一次有效LOAD，78.013→78.880 token/s（+1.11%），整批少0.288s，每卡多2 MiB。107 CPU、完整输出/28图/零capture/EOS通过；保留显式入口默认关闭，JIT预热诊断单独记录。

最新启动优化：[非fused权重加载流水](2026-12-07-weight-load-overlap.md)。在prefill/decode并发上累计CPU双缓冲/H2D流水，各一次LOAD，启动19.278→18.834s（少0.445s，2.31%），吞吐78.382→78.396（持平）、显存同24265 MiB/卡。103 CPU、新SAVE/两LOAD输出/28图/零capture及EOS/复用通过；保留显式入口，默认关闭。

最新执行优化：[独立prefill/decode并发](2026-12-07-prefill-decode-overlap.md)。撤回MLP段图，保留前两项默认流水；Qwen3-32B TP4/C64各一次LOAD，75.582→78.449 token/s（+3.79%），整批少0.990s、每卡多174 MiB。99 CPU、新SAVE/两LOAD输出/28图/零capture、EOS/复用通过；保留显式入口，后续实验累计开启。

最新实验：[SAVE预备prefill MLP执行段](2026-12-07-prefill-segments.md)。先撤回前轮无收益的GEMM/TP分块流水；新增128个MLP段图与原decode共用SAVE/LOAD。Qwen3-32B TP4/C64同源码开关各一次LOAD，吞吐77.037→76.809 token/s（−0.30%，暂无明确收益），启动18.969→19.362s，显存每卡增加14 MiB。108 CPU、新SAVE/两LOAD完整输出/零capture及EOS/复用通过；每rank41920次段重放。随后按用户要求撤回MLP段图实现并保留实验材料，已有两项流水继续开启。

最新实验：[GEMM/TP分块流水](2026-12-07-tp-row-pipeline.md)。在已有CPU/GPU流水与decode直连上，prefill行投影两块GEMM与通信重叠；同Qwen3-32B TP4/C64、同源码开关各一次LOAD，吞吐77.106→72.374 token/s（−6.14%），整批多1.737s，显存同24091 MiB/卡。98 CPU、GPU分块、新SAVE/两LOAD完整输出/零capture、EOS/复用通过；局部时间线确认重叠，但局部及模型均无收益。随后按用户要求撤回实现，保留冻结源码与证据。

最新累计执行优化：[decode设备token直连](2026-12-07-decode-relay.md)。prefill流水已移除开关并默认开启，greedy fastpath累计设备token relay与CPU一步前瞻。Qwen3-32B TP4/C64两个冻结版本各一次LOAD，吞吐76.223→77.328 token/s（+1.45%），整批少0.384s，显存同24091 MiB/卡；输出、执行量和batch分布相同。95 CPU、新SAVE/两LOAD、EOS及缓存复用通过；正式1920个后续decode输入使用设备值，无新增开关。

此前执行优化：[CPU/GPU流水调度](2026-12-07-schedule-overlap.md)。沿用Qwen3-32B TP4/C64及全部累计优化，仅切换非采样prefill异步回执，各一次LOAD：吞吐70.904→76.150 token/s（+7.40%），整批少1.990s，显存同24091 MiB/卡，启动19.559→19.501s。76 CPU、新SAVE/两LOAD及完整输出通过，执行量不变；随后用户要求移除开关、默认开启。首版与完成边界修正均保留。

最新跨框架均值：[当前Ember与原始SG，C64五轮LOAD](2026-12-07-current-stock-c64-mean.md)。Qwen3-32B TP4，Ember/SG吞吐70.000±0.586 / 32.076±0.421 token/s（+118.23%），启动19.512±0.202 / 31.550±0.480s（短38.15%），请求后每卡少12.51–13.22 GiB。每轮输入输出精确一致，原SG/Foundry隔离核验通过；相同逻辑KV容量，物理分配策略及历史C4口径区别见报告末段。

最新对照：[紧凑权重布局LOAD](2026-12-07-weight-layout-load.md)。Qwen3-32B TP4/C64仅切换weight_packing，各一次LOAD：请求后每卡少224 MiB（四卡896 MiB），吞吐68.601→69.794 token/s（+1.74%），启动20.402→20.303s。新SAVE与两LOAD输出、工作量及KV一致；生产源码未改，入口默认关闭。

最新实现与分配审计：[schema紧凑权重布局](2026-12-06-weight-layout.md)。Qwen3-32B TP4 rank0各一次加载，515个storage合为1个，实际权重分配段少226 MiB、总reserved净少224 MiB，参数容量不变。44 CPU及3项复验通过；最终冻结`weight-layout-20261206/source-v2.tar.gz`。完整TP4 LOAD已于2026-12-07补齐，入口默认关闭；口径及边界见报告末段。

最新审计与对照：[cuBLAS/attention工作区共享](2026-12-06-blas-workspace.md)。同Qwen3-32B TP4/C64，均开启算子资源规划，只切换执行stream scratch共槽；LOAD各一次实际24347→24315 MiB/卡，吞吐70.876→70.810 token/s（−0.09%），启动20.630→20.146s。CPU/GPU及新SAVE/LOAD输出通过；显式入口默认关闭，当前冻结`blas-workspace-20261206/source-v2.tar.gz`。

最新对照：[算子资源规划开关LOAD](2026-12-06-operator-resource-load.md)。相同当前源码，仅切换`operator_resources`，Qwen3-32B TP4/C64每组一次：实际显存24351→24347 MiB/卡，吞吐70.541→70.797 token/s（+0.36%），启动19.735→19.541s。输出、图结果、执行量及KV相同；生产未改，默认关闭，收益范围见报告末段。

最新实现：[核心算子调用方资源接入](2026-12-06-operator-resources.md)。保留原计算实现，扩展原arena/schema以绑定公开out及关联workspace/元数据；Qwen3-32B TP4/C64每rank385输出复用3槽、7.125 MiB。58 CPU及补充后21项复验、新SAVE/LOAD与全部输出通过。入口默认关闭，当前冻结`operator-resources-20261206/source-v2.tar.gz`；本轮为资源基础建设，性能边界见报告末段。

最新保留：[prefill通信结果免复制](2026-12-06-prefill-borrow.md)。在主机优化上累计借用行投影归约结果，schema记录生命周期并核对新SAVE/LOAD；Qwen3-32B TP4/C64各一次LOAD，吞吐69.373→69.643 token/s（+0.39%），prefill少64.4ms，实际显存均24351 MiB/卡。32 CPU、GPU错位及完整模型检查通过；当前冻结`prefill-borrow-20261206/source-v1.tar.gz`。

最新保留：[prefill主机长尾与norm预绑定](2026-12-06-prefill-host.md)。在greedy融合上累计加入Ready时物理核放置与准备期norm分派；Qwen3-32B TP4/C64三组LOAD各一次，基线/仅绑核/累计版65.617/64.968/66.750 token/s，累计+1.73%，prefill少0.689s，显存相同。42 CPU通过、1跳过，新SAVE与三LOAD正确性通过；当前冻结`prefill-host-20261206/source-v2.tar.gz`，身份`dense-decoder-v5-prepared-norm`。长尾定位和剩余波动见报告。

最新保留：[greedy归约融合修复](2026-12-06-greedy-fused.md)。B1输出阶段完整logits/原greedy/融合版17.47/27.07/12.06µs；Qwen3-32B TP4/C64三版LOAD各一次吞吐66.394/65.767/67.015 token/s，融合版相对接入前少100 MiB/卡，decode1.880/1.934/1.852s。25 CPU、GPU边界及新SAVE/LOAD通过；当前冻结`greedy-fused-20261206/source-v1.tar.gz`，身份`dense-decoder-v4-fused-vocab-greedy`。

最新对照：[greedy前后统一口径LOAD](2026-12-06-vocab-greedy-matched.md)，相同预热、清缓存及诊断后置，各一次。吞吐65.680→63.107 token/s（−3.92%）；prefill26.473→27.546s、decode1.894→1.956s，NVML少98 MiB/卡。执行序列与输出一致；82.1%的新增耗时位于不执行词表投影的prefill，继续保留实现和原始证据，尚未判定下降根因。

最新接入：[词表并行greedy](2026-12-06-vocab-greedy.md)，在当前主线上累计缩小生成输出与通信合同。按用户要求仅一次Qwen3-32B TP4/C64 LOAD：吞吐60.753 token/s、请求后24353 MiB/卡、进程启动18.775s；56 CPU、新SAVE/LOAD与完整输出通过。无性能对照，收益待确认；当前冻结源码为`vocab-greedy-20261206/source-v1.tar.gz`。

最新撤回：[prefill借用decode图临时存储](2026-12-06-prefill-graph-memory.md)。三版新SAVE/LOAD正确性通过；最终同Qwen3-32B TP4/C64、240组KV，实际仅少2 MiB/卡，冷批/再次访问吞吐低0.92%/3.03%。恢复下述图池共享主线，82份生产源码逐字节一致。

此前保留：[共享图临时存储](2026-12-06-graph-memory.md)，在上轮KV初始化精简基础上，同Qwen3-32B TP4/C64、240组KV实际少114 MiB/卡；首次及复核吞吐均高于本轮基线，90 CPU、新SAVE/LOAD及28图logits通过。浮点定容虽再省118 MiB，但冷批回退，已撤回；该轮冻结源码为`graph-memory-20261206/source-v1.tar.gz`。

当前版本在用户指定的[预算接纳回退基线](2026-12-06-budget-rollback.md)上累计保留[KV初始化精简](2026-12-06-kv-initialization.md)：三份生产源码增量，清零7840→32 MiB/卡，单轮冷批63.537→63.775 token/s，显存和执行量相同；86 CPU、新SAVE/LOAD及NaN污染输出通过。原物理预算接纳与首版按组回收保留。

历史实验（已撤回）：[同轮小批decode合入prefill](2026-12-06-mixed-decode.md)，Qwen3-32B TP4/C64独立decode RPC146→73，命中9168、逻辑prefill121904及物理KV峰值均不变；单轮LOAD吞吐+1.69%、SAVE−0.57%。115 CPU及新旧SAVE/LOAD完整输出通过；调用减少已验证，模型收益仅小幅趋势。

历史实验（已撤回）：[增量索引与跨组依赖回收](2026-12-06-prefix-reclaim.md)，Qwen3当前缓存CPU旧组策略660.2→35.5 ms；同1 GiB KV较LRU命中4896→9168 token（+87.25%），两种历史状态也更多。111 CPU与新SAVE/LOAD通过；LOAD吞吐较LRU−5.22%，decode RPC增多，回收收益与模型吞吐分开记录。

最新累计实现：[物理预算接纳与按组回收](2026-12-06-memory-budget.md)，Qwen3-32B TP4/C64单轮LOAD冷批/再次访问吞吐+10.10%/+59.69%，抢占104/24→0/0；允许物理KV5024→7680 MiB/卡，目标回收释放6656 MiB/卡。105 CPU、新旧SAVE/LOAD完整输出通过；组回收内容保留收益不稳定，CPU更慢，默认预算入口0。

最新累计优化：[在途前缀计算去重](2026-12-06-prefix-dedup.md)，同Qwen3-32B TP4/C4/2048→32，新旧单轮prefill3075→2051 token、吞吐128.226→142.653 token/s（+11.25%），显存不变；85 CPU及新SAVE/LOAD完整输出通过。以下五轮跨框架数据对应此次去重前的冻结版本。

最新跨框架复测：[当前Ember与原始SGLang+Foundry五轮均值](2026-12-06-current-stock-mean-comparison.md)，同Qwen3-32B TP4/context4096/C4/79872可用KV。SG92.469±0.691→Ember128.194±4.158 token/s（+38.64%），平均进程启动短40.59%，显存五轮均少8.25–8.96 GiB/卡；全部输出一致、原SG隔离核验通过。

此前单轮复测：[紧凑分配后当前Ember与原始SGLang+Foundry](2026-12-06-current-stock-packing-comparison.md)，同Qwen3-32B TP4/context4096/C4/79872可用KV；SG92.777→Ember118.834 token/s（+28.09%），进程启动短40.05%，请求后每卡少8.25–8.96 GiB。四组及跨引擎输出一致，原SG源码/wheel与加载路径隔离核验通过。

最新累计优化：[schema驱动的KV物理组紧凑分配](2026-12-06-kv-packing.md)，同2080缓存页，物理KV3328→2112 MiB/卡，实际显存少1216 MiB/卡、四卡合计4.75 GiB；连续16波C4单次吞吐118.734→122.383 token/s。123 CPU与两组新SAVE/LOAD通过。

此前跨框架复测：[修复后当前Ember与原始SGLang+Foundry](2026-12-06-current-stock-refresh-comparison.md)，同Qwen3-32B TP4/context4096/C4/79872可用KV；SG91.444→Ember130.328 token/s（+42.52%），进程启动短42.86%，请求后每卡少8.16–8.86 GiB。两边各一次新SAVE/LOAD，跨引擎完整输出一致。

最新修复：[在途前缀复用](2026-12-06-prefix-refresh.md)，在当前弹性KV上避免同批长prompt重复prefill；实际token8192→3075，吞吐62.239→122.094 token/s（+96.17%），请求后每卡再少192 MiB。120 CPU及新SAVE/LOAD通过，跨版本与上一轮SG完整输出一致。

最新跨框架对比：[长上下文当前Ember与原始SGLang+Foundry](2026-12-06-current-stock-long-comparison.md)，Qwen3-32B TP4/context4096/C4、同79872可用KV；Ember请求后少7.97–8.67 GiB/卡、启动短41.28%，吞吐低30.14%。两边SAVE/LOAD及跨引擎4×32输出全部一致，原SG基线未加载Ember优化。

最新收益：[物理KV映射/回收优化](2026-12-06-kv-mapping-cost.md)，旧弹性→新弹性吞吐59.910→62.067 token/s（+3.60%），同期常驻62.195；请求后再少576 MiB/卡、trim后再少224 MiB/卡。较常驻少4.44/4.85 GiB，117 CPU及三组新SAVE/LOAD通过，保留显式选项。[首版按需KV](2026-12-06-elastic-kv.md)结果保留。

最新扩大探索：[通信与norm融合](2026-12-06-reduce-norm.md)吞吐−6.36%；[固定attention规划与统一输入包](2026-12-06-invariant-decode-plan.md)吞吐−0.63%、显存不变。两条均通过对应正确性，已撤回生产接入，原实现与证据完整保留。

此前收益：[decode整数工作区定容](2026-12-06-compact-attention-workspace.md)，保留原workspace/自动KV/fastpath；七个工作区56 MiB→31.384 KiB，实际显存再减60 MiB/卡，新SAVE/LOAD正确性通过。此前[累计arena GPU对照](2026-12-06-cumulative-schema-gpu.md)正确性通过但无新增收益，保持默认关闭。权重host回收仍待GPU验收。

| 实验 | 对照 → Ember / 新实现 | 启动计时与限制 |
| --- | --- | --- |
| [当前 Ember 对原始 SGLang + Foundry：长上下文](2026-12-06-current-stock-long-comparison.md)，Qwen3 TP4/C4 | 同79872可用KV：89.129→62.264 token/s；Ember请求后每卡少7.97–8.67 GiB | 进程→Ready 31.476→18.483s；各一次，四条相同长prompt，完整输出一致 |
| [当前 Ember 对原始 SGLang + Foundry](2026-12-05-current-stock-comparison.md)，Qwen3 TP4/C16 | 同4096可用KV：929.82→1155.53 token/s；Ember每GPU少3.39–4.09 GiB | 进程→ready 32.2332→18.7612s；各一次，SG重复输出分叉及原生logprob诊断保留 |
| [schema 预算自动转 KV](2026-12-05-auto-kv-capacity.md)，Qwen3-32B TP4 | KV 40→257 blocks，重算21→0，allocated净减679 MiB/rank；C16冷679.79→1131.12 token/s | 每组一次；LOAD启动18.6792→18.7625s，跨容量BF16分叉已定点审计 |
| [执行资源 schema 扩展](2026-12-05-execution-resources.md)，TinyLlama TP4 | 239 个命名资源/203 个 storage 接入；SAVE/LOAD logits 与 token 逐位一致；显存不变 | 单次 LOAD 12.0174→11.9148s，C8 冷 2662.09→2795.34 token/s；不宣称稳定提速 |
| [统一资源合同与 workspace 共享](2026-12-05-resource-schema.md)，TinyLlama TP4 | 每 rank 节省 896 MiB，同 KV 吞吐基本持平；固定共享策略扩 KV 后 C16 冷吞吐 3275.69→5267.39 | 五轮交错消融/容量实验；非整卡 OOM，未自动扩 KV；最终 TinyLlama/Qwen3 native/SAVE/LOAD 另验 |
| [TinyLlama 原始 SGLang 对照](2026-12-05-stock-tinyllama.md)，TP4、25→32、C1 | 423.71 → 571.47 token/s；两组 32 token 相同 | API 构造 15.804526 → 11.756603s，排除外部 import；Ember 引用上一轮，非同期 A/B |
| [TinyLlama 最终精度及性能](2026-12-05-bf16-residual.md) | C1 571.47；C8 冷/热 3334.24/4038.21 token/s | API 11.756603s；native build 最大 21.610ms；完整 materialize 1.135687s，不能相加 |
| [Qwen3 原始 SGLang 对照](2026-12-04-load-engine-comparison.md)，32B TP4、25→32、C1 | 102.782 → 124.465 token/s | HTTP Popen→health 34.613 → 19.372s；历史版本，与 TinyLlama API 口径不同 |
| [Qwen3 统一恢复回归](2026-12-04-restore-unified.md) | 126.467 token/s；TPOT 7.113ms | HTTP 启动 18.064508s；各 rank native build 39.966/85.411/41.956/79.141ms；无同期 A/B |
| [Qwen3 prefix/batched prefill](2026-12-05-prefix-batched-prefill.md)，C8 | 冷 474.487→743.595；热 471.712→825.937 token/s | 启动 17.963→23.373s 回退；单轮吞吐改善不能解释为启动改善 |

输出吞吐是输出 token 数除以请求完成时间，含 prefill/调度及相应 API 或 HTTP 开销，不是纯 decode kernel 吞吐。图恢复以并行墙钟及最慢 rank 观察，不对四 rank 求和。JIT/磁盘缓存、warmup、外部 import、SAVE 准备与 LOAD 均按各报告定义区分。

旧版 SGLang 基线固定 `b8eab207d843333be3a5a6739678dd59fe47e89a` 与原始 Foundry wheel：Custom AllReduce 关闭，Torch symmetric-memory AllReduce 开启。此前含我们新适配的对照不能称为原始基线；[Qwen3 对照报告](2026-12-04-load-engine-comparison.md)同时记录了两者，应读其中原始基线部分。

## 正确性与架构

- [TinyLlama BF16 修正](2026-12-05-bf16-residual.md)：最终 FP32 残差 kernel、独立 FP32 gate、多请求、SAVE/LOAD 和冷/热近分数边界。
- [TinyLlama 首轮失败](2026-12-05-tinyllama-gpu.md)：保留 max_abs 超门槛与停止吞吐的原始结论，不以之后修复覆盖失败。
- [第二模型 CPU 适配](2026-12-05-second-model-cpu.md)：共享 dense 模型、Llama/Qwen 差异、scaled RoPE、多 EOS；CPU 证据不外推 GPU。
- [Qwen3 decode 精度审计](2026-12-04-decode-accuracy-audit.md)：数值预算、BF16 并列 argmax 与质量边界。
- [Qwen3 decode 瓶颈与优化](2026-12-04-decode-bottlenecks.md)：阶段归因、实际吞吐及历史恢复计时；恢复接口现以统一路径为准。
- [三层架构与动态 KV](2026-12-04-native-engine-boundaries.md)：初始化合同、模型适配/执行计划/图生命周期分离。
- [prefix/COW 与 batched prefill](2026-12-05-prefix-batched-prefill.md)：页引用、压力调度、批量数值验收与吞吐代价。

## 恢复策略的最终选择

合格 Qwen3 TP4 fused 后端统一采用 InitPlan、CPU 权重双缓冲、提前 module/exec 预热、逐图交接；其他后端通用 warmup。详细回归见[统一恢复](2026-12-04-restore-unified.md)。这些机制已经进入实现，但不同负载下的独立净收益仍需分别证明。

中间策略没有保留为当前开关：完整 exec 重绑定遇 CUDA INVALID_VALUE；prepared 交接未获整体启动收益；完整 CUgraph 复用正确性通过，但单轮 rank 改善不一致。提前预热消融最慢 build 92.158→51.690ms，同时启动 18.298→18.460s；不能只引用局部改善。原文与其他中间记录见[阶段归档](native-engine-history.md)。

## 原始证据与历史

原始日志、logits、模型归档和冻结源码保留在各报告指定的服务器 `experiments/runs/` 与本地 `experiments/results/`，不自动随 Git 发布。文档 ZIP 只包含公开项目记录与整理前快照，逐文件 SHA256 已核对；私有 `docs/reports/` 保持原位。

- [原生引擎阶段文档归档](native-engine-history.md)：15 份中间记录及 5 份文档快照。
- [早期实验归档](history.md)：单卡及早期集成记录。
- [跨 rank 全图绑定](2026-12-02-batch-current-binding.md)、[LOAD 与重建对照](2026-12-03-load-vs-rebuild-recovery.md)：已暂停研究的核心证据，不能归给当前原生 TP 路径。
