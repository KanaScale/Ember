# Ember 单会话接手入口

2026-12-18 [包结构与导入迁移](interfaces.md#分布式执行入口)已完成。源码从[目录职责](project.md#源码导航)进入，验证见[三组 LOAD 对照](../experiments/2026-12-18-package-layout.md)。

2026-12-18 [P71 后架构复核](../strategy/2026-12-18-architecture-after-p71.md)。用户已暂停混合投机优化，保留原实现、默认关闭和历史证据。[P72–P73](../experiments/2026-12-18-capability-service.md)已补齐专家声明继承与跨入口计量。[同卡横评](../experiments/2026-12-18-cross-engine.md)已完成，见启动、吞吐和显存实测。

2026-12-18 [P71 低重复与混合流量验证](../experiments/2026-12-18-mixed-traffic.md)。保留验证图和前瞻，使用前先看输出差异与负载边界。

2026-12-18 [P71 混合投机尾段](../experiments/2026-12-18-mixed-tail.md)。逐请求时间线、验证图与贪心前瞻，启用条件见[接口](interfaces.md#专家归并与混合投机)。

2026-12-18 [P69–P70](../experiments/2026-12-18-precision-mixed.md) 已修复 TP2/EP4 INT8 舍入差异，混合投机按需启用。见[归档与调度接口](interfaces.md#专家归并与混合投机)。

2026-12-18 [P64–P68](../experiments/2026-12-18-layout.md) 已完成首轮实现与验收。新增算子声明、KV 整头复制、混合短桶与副本池、TP2/EP4。见[接口](interfaces.md#算子继承与并行布局)。

2026-12-18 [P63 后的架构对照与 P64–P68 建议](../strategy/2026-12-18-architecture-after-p63.md)。先看优化继承、KV 头映射和混合任务按有效长度取数的 CPU 复核。

2026-12-18 [P60–P63](../experiments/2026-12-18-composition.md) 已验图文 TP2、专家通信诊断、灰度与真实 Worker 退出回退、持久缓存成本决策。见[当前状态](status.md)与[接口](interfaces.md#图文并行与服务管理)。

2026-12-18 [P55–P59](../experiments/2026-12-18-inheritance.md) 完成首轮建设。遵循[模型声明、框架继承](project.md#功能扩展与启动成本)和[接口契约](interfaces.md#模型能力继承与混合任务控制)，继续建设前核对[当前状态](status.md)。

2026-12-18 [P54 后架构对照与 P55 起建设建议](../strategy/2026-12-18-architecture-after-p54.md)。已核对 vLLM 0.35.0 与 SGLang 1.0.0。建议优先让混合模型继承启动计划、请求控制和独立采样，再扩展 TP2 MTP 与视觉合批。

2026-12-18 [P51–P54](../experiments/2026-12-18-scale.md) 完成混合模型 TP2、图文预算、常驻代次切换与跨进程前缀。默认 C64 稳态 1893.8 token/s。见[接口](interfaces.md#混合并行与按需服务)和[当前状态](status.md)。

2026-12-18 [P46–P50](../experiments/2026-12-18-continuous.md) 已验证混合任务入口、逐步调度、批量验证图、量化质量和 EP2 负载。专家重排未获性能收益。参见[当前状态](status.md)与[原建设计划](../strategy/2026-12-18-architecture-after-p45.md)。

2026-12-18 [P42–P45 验证与证据](../experiments/2026-12-18-extensions.md)覆盖流式前端、量化专家、多副本 LoRA 和投机解码。见[新接口](interfaces.md#流式响应量化专家与版本切换)和[MTP 用法](interfaces.md#投机解码)。P34 仍暂停。

2026-12-17 **P34 暂停优化**，保持现有功能和数据。按[架构差距与 P36 起建设计划](../strategy/2026-12-17-architecture-gaps.md)推进。[P36–P38](../experiments/2026-12-17-window-state.md) 已有滑窗回收、递归状态和混合骨干 CPU 证据。[P38–P40 实测](../experiments/2026-12-17-text-tasks.md) 已通过三种真实模型的单卡图恢复与 [HTTP 服务验证](interfaces.md#混合文本生成向量与重排)。[P36、P38、P41 新结果](../experiments/2026-12-17-hybrid-vision.md)覆盖滑窗回收、混合批解码、预填充图与动态图文。

2026-12-17 [P31–P35](../experiments/2026-12-17-kv-service.md) 通过本机 KV 交换、主机缓存、缓存路由、分离部署与副本恢复验证。见[服务接口](interfaces.md#本机-kv-与多副本服务)。

2026-12-17 [P29–P30](../experiments/2026-12-17-elastic-mla.md) 接通 MLA 弹性 KV 和空闲缩扩容。见[预算与接入](interfaces.md#弹性-mla-与物理-kv-上限)。

2026-12-17 [P26–P28](../experiments/2026-12-17-portable-startup.md) 将归一化、执行镜像、原生读取和串行预填充图接入启动计划。新增模型先看[能力声明与兼容性](interfaces.md#按能力继承启动优化)。

2026-12-17 [P23–P25](../experiments/2026-12-17-mla.md) 接通 MiniCPM3-4B 的分页 MLA 与 Foundry 整模型恢复。见[转换、部署和验收范围](interfaces.md#minicpm3-与分页-mla)。

2026-12-17 [P20–P22](../experiments/2026-12-17-precision-plan.md) 验证 TP4 原生低精度投影、FP8 KV、全局与滑窗混合层，另验 MLA 分页算子和换页重放。见[配置与范围](interfaces.md#低精度执行与分层注意力)。

2026-12-17 [P17–P19](../experiments/2026-12-17-scored-decode.md)完成 TP4 验证。分数图、GPU 约束选择和批量投机见[采样接口](interfaces.md#文本采样与约束)。

2026-12-17 [P16 全层 LoRA 和在线换槽](../experiments/2026-12-17-lora-scale.md)完成 TP4 验证，部署方法见[按请求选择 LoRA](interfaces.md#按请求选择-lora)。

2026-12-17 [P15 多 LoRA 解码图](../experiments/2026-12-17-lora-graph.md)完成 TP4 验证，混批吞吐提高 76.9%。[按请求部署](interfaces.md#按请求选择-lora)。

2026-12-17 [P12–P14](../experiments/2026-12-17-service-extensions.md)完成。设备采样、请求优先级、过载和多适配器混批见[服务接口](interfaces.md#请求优先级与过载控制)。

2026-12-17 [P10–P11 请求控制与混合采样](../experiments/2026-12-17-request-control.md)已验证。新增[取消和时限接口](interfaces.md#请求取消与超时)，真实混批、常规 C64 分开计量。

2026-12-17 [P5–P9 功能与启动验证](../experiments/2026-12-17-service-stages.md)已完成。原生 TP4 最终版首条 5.102 秒，C64 1893.5 token/s。采样、约束、投机、注册和 HTTP 入口见[文本服务接口](interfaces.md#文本采样与约束)。

[Ember 论文规划](../Ember_论文规划.md)统一记录论文主张、候选创新点和证据缺口。新结果改变主张或验证状态时，同步更新对应条目并链接原始实验。

[Ember 未来探索方向](../Ember_未来探索方向.md)记录暂未排入论文主线的研究设想、重启条件和验证方法。

服务器已更新到包含 `4944da3` 的主线，之后直接以 `/home/kanascale/Ember` 为实验源码；历史改动已归档，禁止再用隔离 source/candidate 运行新实验。目录、版本记录及环境状态见[服务器工作区](server-workspace.md)。

最新结果：[有界物理KV前瞻映射](../experiments/2026-12-08-kv-lookahead.md)。保留既有优化，在预算内最多提前映射4组、预览64token需求，逻辑页/chunk/图保持，复用原归档。各一次LOAD：短请求116.412→116.579（持平），C16 1452.343→1502.977（+3.49%）；稳定P99 17.191→10.333ms、全段P99 19.452→10.554ms，显存不变。诊断确认第32token处的映射前移至入场前几步，稳定段每rank新增映射1→0；全段最大仍22.929ms，主要剩余尖峰在第1→2token。53 CPU、全部输出/零capture、EOS及trim通过；最终candidate-source/candidate，五份生产增量。两个claim已释放、reserve保留，后续优先入场阶段尾延迟；边界见报告。

最新结果：[decode页表调度与共同停顿定位](../experiments/2026-12-08-decode-gap.md)。保留准备融合/紧凑上传，新增页表形式的host/RPC元数据；同配置各一次LOAD短请求116.722→116.623（−0.08%，持平）、C16 1451.619→1469.801（+1.25%），显存不变。C16调度3.944→0.082ms、发布到客户端4.868→0.487ms；稳定P99 19.596→14.337ms，全段P99 19.928→21.471ms。诊断将约第32token共同停顿定位到KV映射更新8.56–10.50ms，尚未消除；优先拆driver调用并研究预算内物理预备，不改变逻辑页/chunk。FA2固定planner无整批收益已撤回，实验保留。57 CPU、正式/诊断输出及零capture通过；最终candidate-source/candidate复用上轮归档，GPU清空、reserve保留，细节见报告。

最新结果：[decode准备融合与紧凑上传](../experiments/2026-12-08-decode-prepare.md)。在Tensor Core＋动态split上累计，短请求/C16各一次LOAD吞吐109.728→116.411（+6.09%）、1340.862→1460.481（+8.92%），每卡少6 MiB；同机SG整批吞吐领先2.40%/23.50%，稳定decode短请求仍慢2.06%、C16均值基本追平。Q/K norm＋RoPE＋KV复用原准备kernel并持久化合同，需新SAVE；paged输入上传2 MiB→2 KiB，复用融合归档。完整输出、零LOAD capture和相关CPU验证通过；最终source-v2/candidate-packet、results/ember-archive，94份源码一致。GPU清空、reserve保留。C16约19ms共同停顿使稳定P99升至18.932ms，下一步优先定位停顿及短请求图外间隙，细节与边界见报告。

最新结果：[持久化Tensor Core decode](../experiments/2026-12-08-tensor-core-decode.md)。基于SG算子对照接入FA2与动态split-KV，沿用原执行/资源/SAVE/LOAD主线，匹配已验证执行签名时默认启用、无新开关，需要新SAVE。短单请求/C16各一次LOAD，吞吐106.159→109.470（+3.12%）、1154.761→1351.106（+17.00%）；稳定间隔9.243→8.996、12.506→10.788ms，显存不变。33 CPU、局部跨长度重放、新SAVE及LOAD完整输出/零capture通过；生产仅两份文件变化，最终归档为tensor-core-decode-20261208/results-split/ember-archive。GPU清空、reserve保留；短请求尾部、启动增量与适用边界见报告。该准备融合现已完成，见最新结果。

前轮定位：[SG/Ember decode算子对照](../experiments/2026-12-08-sglang-decode-comparison.md)。同短单请求/热前缀C16，稳定周期SG 8.29/10.07ms，对比Ember 9.23/12.49ms；C16 attention约1.56对3.10ms，是最大明确差距。GEMM内核和耗时基本相同，Q/K norm、RoPE、KV写入还差0.20–0.27ms。该attention方向已由新实验实现验证，后续优先准备链融合及图外页表/slot传输。六组SG输出一致，生产未改，GPU清空、reserve保留；测量边界及条件收益估算见报告。

前轮定位：[decode分阶段时间线](../experiments/2026-12-08-decode-timeline.md)。原短单请求/热前缀C16各一次基线和诊断LOAD：稳定周期9.23/12.49ms，GPU图占约96%；主机调度/RPC大部分已重叠，结果回收很小。C16发布到HTTP客户端约4.83ms，主要在HTTP线程取出之前。图内GEMM约65%/51%、attention约10%/27%，跨框架优先级已由新对照修正；CPU完整slot列表构建与传输作为发布延迟候选。生产未改，输出/零capture通过，GPU清空、reserve保留；插桩及归因边界见报告。

最新尝试：[采样prefill持久化图](../experiments/2026-12-07-sampling-prefill-graphs.md)。在首token流水上新增双请求采样图，每rank命中36次，旧图覆盖与调度保持；各一次LOAD吞吐101.420→100.800 token/s（−0.61%），decode平均/P95/P99间隔略升，每卡多6 MiB。152 CPU、新SAVE及两LOAD正确性通过，已撤回无收益增量；94份生产源码恢复首token流水合格版本，候选和证据保留。

最新尝试：[请求接纳时准备KV](../experiments/2026-12-07-kv-admission-preparation.md)。更新次数244→4，但实际chunk与图覆盖改变，单轮吞吐−7.88%、decode尾部明显回退；已撤回，保留证据。当前仍为合批和首token流水合格版本。

此前尝试：[连续prefill深度两批队列](../experiments/2026-12-07-prefill-queue.md)。单轮吞吐−1.29%、decode P95增加6.718ms，正确性通过但无收益，已撤回；候选与证据保留。当前生产保持下述首token流水合格版本。

最新结果：[采样prefill首token直连与流水](../experiments/2026-12-07-prefill-token-relay.md)。在合批基线上各一次LOAD吞吐再+2.95%、显存不变，decode间隔平均44.072→35.193ms、P95 87.983→51.155ms。已验证并保留，默认关闭、直接复用原归档；状态与证据见[当前状态](status.md)。

新会话先读 [AGENTS.md](../../AGENTS.md)、[项目与架构](project.md)、[当前状态](status.md)，检查实际 git 状态。涉及实现时按需读[接口契约](interfaces.md)、[架构决策](decisions.md)和相关源码。原始实验与历史[任务索引](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/README.md)供追溯，不要求通读。

当前采用单会话接续，不使用多 Agent。原 Custom Agent 配置、协作流程及模板已归档到本地 `archives/multi-agent-team-2026-11-30.zip`；历史技术报告、实验记录、代码和未提交成果继续保留。工作进展由当前会话更新状态和契约；新会话从项目文档接手。

本地旧运行目录与一次性备份已按[归档清单](../../archives/README.md)打包；仍在使用的源码、测试依赖、实验原始证据和复现入口留在原路径。
早期增量实验文档另见[历史实验索引](../experiments/history.md)和 `archives/history_experiments.zip`；当前核心证据与在研记录仍在 `docs/experiments/`。

当前核心数据先读[实验索引](../experiments/README.md)。资源管理schema方向与图恢复加速均已暂停；用户随后授权的CPU/GPU流水已默认启用，并累计完成[decode设备token直连](../experiments/2026-12-07-decode-relay.md)及C64单轮LOAD验证。原生 TP 以[当前契约](interfaces.md)为准，历史绑定契约和阶段文档单独索引，不要求接手时通读。

最新[GEMM/TP分块流水](../experiments/2026-12-07-tp-row-pipeline.md)已通过正确性，但单轮吞吐回退6.14%，随后按用户要求撤回实现并保留记录；已启用的两项流水保留。

随后完成[SAVE预备prefill MLP段](../experiments/2026-12-07-prefill-segments.md)，LOAD恢复与输出通过，单轮吞吐−0.30%、每卡多14 MiB，暂无明确收益，随后按用户要求撤回实现并保留证据。

继续尝试[独立prefill/decode并发](../experiments/2026-12-07-prefill-decode-overlap.md)，同配置单轮吞吐75.582→78.449 token/s（+3.79%）、每卡多174 MiB；99 CPU及新SAVE/两LOAD完整输出、零capture、EOS/复用通过。保留显式入口，后续实验在此基础上累计。

累计[非fused权重加载流水](../experiments/2026-12-07-weight-load-overlap.md)：LOAD启动19.278→18.834s（少0.445s，2.31%），吞吐/显存持平，103 CPU及GPU正确性通过。两项新入口默认关闭，该轮91份生产源码已冻结。

最新累计[worker准备流水](../experiments/2026-12-07-worker-preparation.md)：下一步host包与prefill规划前移到GPU完成之前；同配置各一次有效LOAD，78.013→78.880 token/s（+1.11%），整批少0.288s、每卡多2 MiB。107 CPU及两LOAD完整输出/零capture/EOS通过，显式入口默认关闭，该轮92份生产源码已冻结。JIT预热诊断单独记录，GPU及编译进程清空、claim释放，reserve保留。

最新累计[整段prefill持久化图](../experiments/2026-12-07-prefill-graphs.md)：保持worker准备流水，完整非采样prefill一次重放；同配置单轮LOAD吞吐+4.39%、每卡多78 MiB、启动多0.311s。118 CPU、新SAVE及两LOAD正确性通过，显式入口默认关闭，当前93份生产源码已冻结。GPU作业清空、reserve保留。

累计[页尾prefill图](../experiments/2026-12-07-prefill-tail-graphs.md)：在整段FA3图上增加四种短查询FA2形状、共8个双槽图，沿用原执行与持久化路径。同配置各一次LOAD，81.268→82.334 token/s（+1.31%），整批少0.326s，每卡多118 MiB；119 CPU、新SAVE及两LOAD完整输出/零capture/EOS与复用通过。保留`--prefill-tail-graphs`默认关闭，需新SAVE；93份源码冻结，GPU作业清空，reserve保留。

累计[prefill QKV准备融合](../experiments/2026-12-07-prefill-qkv-fusion.md)：根据分块/段图失败与图覆盖证据，优先缩短图内串行路径，将Q/K整理、norm、RoPE和KV写从每层7个kernel合为1个。同配置各一次LOAD，82.386→85.102 token/s（+3.30%），整批少0.793s，每卡少16 MiB，启动持平。131 CPU、局部数值、新SAVE及两LOAD完整输出/零capture/EOS通过；保留`--prefill-qkv-fusion`默认关闭，需新SAVE。94份生产源码冻结，GPU清空、reserve保留。

累计[非采样prefill末层裁剪](../experiments/2026-12-07-prefill-kv-only.md)：在QKV准备融合上，整批不采样时于末层KV写入后结束，省去无消费者的attention/输出投影/MLP及最终norm；原GEMM形状与前序层保持。同配置各一次LOAD，85.150→86.046 token/s（+1.05%），整批少0.251s，每卡少2 MiB，启动多0.471s。133 CPU、局部GPU KV逐位、新SAVE及两LOAD完整输出/零capture/EOS通过；保留`--prefill-kv-only`默认关闭，需新SAVE。94份源码冻结，GPU清空、reserve保留。

服务器数据已于2026-12-07迁至`/data/nvme2/kanascale`：模型、实验runs/results、缓存均通过原路径符号链接访问，`~/data`同步指向新目录。工作区源码和Python环境仍在`/home/kanascale`。后续同步不要覆盖这些链接；完整路径映射、校验与空间记录见[当前状态](status.md)。
