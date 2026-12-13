# Ember 单会话接手入口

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

新会话先读 [AGENTS.md](../../AGENTS.md)、[项目与架构](project.md)、[当前状态](status.md)，检查实际 git 状态。涉及实现时按需读[接口契约](interfaces.md)、[架构决策](decisions.md)和相关源码。原始实验与历史[任务索引](tasks/README.md)供追溯，不要求通读。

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
