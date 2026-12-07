# 当前状态与接续点

维护日期：2026-12-07，北京时间。本页只描述当前实现与接续边界；完整数据、版本和计时定义见[核心实验索引](../experiments/README.md)。

## 当前决定

2026-12-07按用户要求将累计资源优化整理纳入本地`main`：开始时工作区已在`main`，原native TP分支已合并，本次收录其后的schema、弹性/紧凑KV、前缀、算子资源、BLAS/权重布局、测试与精简实验记录。88份生产Python源码与已通过GPU及五轮LOAD对照的`weight-layout-20261206/source-v2.tar.gz`一致；功能默认值保持原样。私有报告和原始实验数据仍留本地，未推送远端。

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

图恢复加速和在线跨 rank 模板重建继续暂停；此前 `codex/native-tp-engine` 已整理合并到本地 `main`（本轮基线 `c3b2d94`）。用户随后授权按[统一资源生命周期方案](../strategy/unified-resource-lifecycle-plan.md)实施，并明确本轮使用已预约 GPU0–3。该阶段累计改动已于2026-12-07整理提交到本地main，未推送；不以本次资源规划恢复图启动加速研究。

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

长上下文KV连续slab、在途prefill复用、物理组紧凑分配及当轮前缀生产者去重已累计保留。最新紧凑分配让同缓存内容的组内闲置容量1248→32 MiB/卡，继续沿用固定VA、引用与图租约；下一步选择需能减少剩余实际资源开销，避免仅扩大资源声明。当前正式负载为连续保留16组前缀，与此前单批跨框架实验分别记录。

统一资源计划已完成attention共享、四类执行资源、workspace预算转KV及decode整数工作区定容的GPU验收。最新定容取得显存收益；随后通信融合与固定attention规划均无收益，已撤回；激活/step arena通过Qwen3非fused路径GPU正确性，但无新增收益，继续显式开启。权重host回收GPU待验。单项归因使用对应冻结版本，不拆成独立实现。编译状态、其他图内激活与admission尚未接入，新增elastic_kv已实现运行中物理映射增减；权重复用尚未实现。

不自动继续图恢复优化。后续由用户选择完善模型/后端资格、长上下文与不同负载、调度与 prefix 规模化，或补同版本质量/性能对照。保留原生持久化合同，不复制模型专属图生命周期、不堆积恢复策略开关。

原始证据保留在 h20 `/home/kanascale/Ember/experiments/runs/` 与本地 `experiments/results/`；具体目录、hash、失败记录由核心报告索引。`docs/reports/` 私有，不纳入提交。最后 GPU 作业已清理并保留 reserve；未来实验必须重新取得有效分配，历史 GPU0–3 授权不自动延续。

前一轮文档集成检查（非本轮资源实现）：364 份 Python 源码 AST 与 pyproject TOML 解析通过，798 处本地文档链接无缺失，20 份文档归档逐文件 SHA256/CRC 通过。与当时 h20 合格 `source-final` 的 166 份源码按 LF 归一后 SHA256 全同；隐藏 GPU 的 CPU 回归共 83 项，79 通过、4 跳过。该轮日志保留在 `experiments/runs/doc-integration-20261205/`。当前资源实现的验证与版本见上方实施报告，不能沿用这些旧测试数字。

整理前完整状态、接口与入口快照和 15 份阶段记录见[文档归档](../experiments/native-engine-history.md)。跨 rank 技术合同见[历史绑定契约](legacy-binding-contracts.md)，架构取舍保留在[决策记录](decisions.md)。
