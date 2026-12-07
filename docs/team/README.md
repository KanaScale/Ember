# Ember 单会话接手入口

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
