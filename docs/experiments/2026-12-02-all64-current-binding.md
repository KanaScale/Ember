# 全64图当前绑定推进

## 有界计划与第一项实验

先将代表rank调用采集从已闭合的4张边界图扩展为全部64张；复用已经合格的SAVE/受控输出脚本、固定版本及采集器，只改变选中的图索引。假设64张图都能得到完整调用来源，且受控输出仍与同版本参考一致。新来源先核结构是否与旧同通信64图一致；任何未归属种类单列，不凭邻图猜参数。

版本沿用 SGLang b8eab207、已合格 direct-source manifest 和现有 trace_selected_calls_20261201.py。记录实际文件哈希/dirty overlay。正常SAVE作为代表模板来源（这不构成目标rank免capture证据）。正确性要求受控6case/308请求/18,100token与既有参考一致。服务器单调时钟只记录采集诊断范围；600s预算，失败/超时停作业释放claim；结构或调用映射失败先分析证据，不盲目重复SAVE。

随后实现同一rank共享权重/VMM/注册表/公共通信资源，各shape独立plan、参数和生命周期；先多图同时持有与切换输出，后全64图端到端模型验收；最后以同通信、同入口、同64图覆盖比较并行启动墙钟和稳态。单图诊断启动时间不作为收益。当前四图边界工作仍须以各自GPU记录为准。

## 共享两图验收计划

沿用分别通过的batch64与batch39来源，唯一主要变量为同一个启动中构建并保留两图。每rank只做一次layout/bootstrap/arena/first-plan，复用catalog/registry/communication；pull注册追加两个129行区间，各owner只依赖自己的区间。以64→39→64→39顺序重新准备当前attention元数据并replay，逐次NaN哨兵与同rank eager logits allclose(.05,.005)，完整capture=0；预期总258行pull。不同shape仍各自准备plan与参数。420s超时；失败保留证据。候选已通过语法检查，尚未GPU验证。

## 全64图来源结果

服务器主目录旧runner没有`--indices`，首次命令在参数解析阶段退出，未运行GPU；claim已释放。随后使用与12月1日成功版本同SHA `c54968d6…` 的隔离runner，claim `c_171335d899ec4b32a5a2f8dd1a377443` 完成 `all64-call-trace-20261202-1634`。受控6case、308请求、18,100token、26 EOS与参考一致，64个调用trace齐全；claim释放。原始来源包/摘要/释放回执已取回 `experiments/results/h20-2026-12-02-all64-call-trace/`。严格CPU映射64图全部通过，共72,131节点，结构与既有同通信64图逐图一致；`all64-mapping-summary.json` 为派生结果。

## 共享两图定位

首轮两张图的首次replay均通过，切换阶段worker SIGSEGV，原因未定。定位轮 `run-20261202-1642-diagnostic` 用独立fatal日志替代交错的90s周期traceback，取得新证据：四rank均完成切回64的native replay，但与eager对照最大误差16.953125。源码表明 `init_forward_metadata_out_graph(in_capture=False)` 更新目标plan，却不选择eager的forward_metadata；后者仍是batch39。`_prepare_cuda_graph_metadata` 只在in_capture=True时选择cached wrapper。修正验收脚本在eager前显式选对应wrapper，并增加与首次已验证logits比较；这不是完整模型capture。下一轮检验该解释，若仍不一致按新的原始输出进一步定位，不扩大64图。

## 共享两图通过与混合路径验收

`run-20261202-1645-switch-reference` 四rank通过64→39→64→39四次切换：每次同时与同shape eager及首次已验证输出逐元素相等（最大误差0），完整capture=0、共258行pull。139.303s为含检查的诊断启动，claim释放。首次SIGSEGV未复现，原因未定；不能由后续成功反推其根因。

下一实验使用当前64图manifest选index0/25/56/62/63（batch64/39/8/2/1），在一个共享rank上下文依次构建，切换64→39→8→2→1→64；主要变量是加入push/memset并消费新采集的合格来源。使用支持memset的804bff74 ops（二进制先前batch8已验）；本次其他shape在此二进制下仍需新验收。push只消费当前push workspace，允许独立pull表存在；这不把pull行当push资源。phase/owner仍持有。成功后扩全64图，当前实现未GPU验证。相关20项CPU测试通过。

全64图来源已完成CPU生成：410个来源文件哈希匹配manifest；64图的算子节点覆盖和attention/merge层配对均通过。`current_graph_sources.py` opt-in固定manifest SHA，每次读取具体来源仍核文件哈希；旧单图入口保持各自限定来源。共享通用入口可选择图索引，初始计划仍只运行5张边界图。新的pull区间CPU测试确认后续追加注册保持旧图有效，而缩短表/替换owner会拒绝。

五图运行使用claim `c_94c48dcbac754125982664fc05e5a514` GPU0–3，启动预算360s并预留120s清理（本小时结束17:00）；隔离目录`shared-all64-current-20261202`，输出`run-20261202-1651-boundaries`。先完成混合路径验收，再申请足够长窗口运行全部64图，禁止用单图证据替代混合结果。

五图首轮 `run-20261202-1651-boundaries` 四rank均完成batch64/39/8/2的首次native输出（最大误差0）；batch1准备时 qualification变量q被query tensor覆盖，布尔判断抛错，未进入batch1 native build或混合切换。已将来源变量改名，19项相关CPU测试通过；claim释放，原始rank部分成果与失败回执已保存。下一轮在用户已有17:00–18:00 GPU4–7预约 `r_9997b0f246e9489d8f9dad60ab004ff6` 中复验，runner新增显式keep-reservation只停作业，遵照用户要求不取消预约。

## 全64图验收门槛（五图复验通过后执行）

固定同一通用候选、manifest与804bff74 Runtime，唯一主要变量是图索引从5张边界图扩为0..63。每rank只初始化一次权重/VMM/first-plan/公共注册表与通信，64张图依次生成各自参数/函数、native build、NaN哨兵replay并与同shape eager比较；全部图及其owner保留。要求四rank均64张、总72,131节点、3,354行pull，完整capture计数0；最后重复64→39→8→2→1→64检查所有图构建后的边界切换。

单次启动预算2,700秒，预留120秒清理，必须在有效预约内有足够剩余时间。失败保留已完成图的progress回执并停，不把部分通过称全64图。该运行包含64次eager/多层检查，仅用于模型正确性；不能拿启动墙钟直接比较标准capture性能。后续性能实验须相同serving入口/通信/图覆盖及计时边界，移除诊断工作后再比较。

## 五图复验通过，全64图在运行

`run-20261202-1700-boundaries` 四rank的64/39/8/2/1首次native输出及六次混合切换均通过，最大误差0，完整capture=0，258行pull。此次使用用户GPU4–7预约，退出后作业已停止，预约保留。原始回执位于 `experiments/results/h20-2026-12-02-shared-all64-current/`。注意旧回执 `shared_catalog=true` 只表示共享output catalog存在；实际push图还各自创建资源视图，不能宣称全部catalog同一对象。

17:07开始同一预约内的 `run-20261202-1707-all64`，参数仅将图索引扩为0..63、预算2700s。完整GPU结果待收取；所有图构建后再切换边界图。诊断计时含逐图eager、hash/owner验证，不作为启动优化收益。

## 后续真实请求与计时准备

新增opt-in多图serving bridge：沿用SGLang static.load_batch准备输入/KV/attention，只按exact batch选择已绑定native图；固定独占worker禁动态模型更新，Runtime保留owners，输出读取对应行。受控tp4-boundary套件复用6case/308请求，完整token、结束原因和逐请求执行shape与既有参考一致才通过，并要求四rank真实native重放覆盖38/39/64，完整capture=0。来源和参考文件记录hash，客户端在h20运行；套件和逐step回执只验正确性。

先用图0/25/26（64/39/38）验证新serving入口，再部署全64图。脚本在所有图首次logits及切换检查通过后才发布服务。此代码当前仅CPU测试通过，未GPU验收。可选 `EMBER_GRAPH63_SKIP_SECTION_LIVE_CHECKS=1` 沿用12月1日独占计时模式，跳过反复Python section存活扫描，保留结构生产/native解析/输出对照，单独标注，不能混归本轮全检查结果。各图记录operators、plan+communication、剩余lowering/build/output三个诊断阶段耗时。当前17:07作业使用旧快照全检查版本，不受本地修改影响。

17:19并行服务验证使用新claim `c_57b1b8c79c4347a89dec1b737b852707`、GPU0–3、port31886；目录 `shared-serving-current-20261202` 内复制合格SGLang快照，避免影响GPU4–7正在运行的全图作业。选图0/25/26，开启serving与跳过重复section检查；仍做首次logits和64/39/38/64切换对照。tp_worker原始SHA973ffa5f…，仅该独立副本添加既有shape观测钩子，结束还原。首次启动因Windows末尾CR污染reference参数在GPU启动前退出，claim c_382a…释放；重试修正shell行尾，未重复未知GPU失败。

三图服务首次GPU尝试完成全部首次输出及切换，但发布时发现804bff74没有旧服务二进制的set_replay_guard/replay_fast。修正为桥接层owner检查加已验证native.replay，不重编Runtime。API修正轮完成发布，但warmup请求暴露独立包漏带sglang_batch_diagnostic；补齐该模块和analyze_sglang_controlled_suite，并在服务器先验全部新增模块导入，启动 `run-20261202-1725-serving-deps`。这两项是不同且已定位的集成问题，不作为输出正确性或性能结果；对应claim均由runner释放，原始失败回执保留。

## 三图正常模型服务通过

`run-20261202-1725-serving-deps` 完成6case/308请求/18,100token/26 EOS，完整token、结束原因及逐请求执行shape与同通信参考无差异。四rank真实native重放计数均为38:124、39:126、64:128，完整capture=0。首次logits及四次切换也均最大误差0。claim c_43f1…已释放。原始成功和集成失败证据保存于 `experiments/results/h20-2026-12-02-multigraph-serving/results/`。92.286s含三图诊断且与另一GPU实验并发，不能当启动性能对照。

17:28在新claim `c_68314b6106e24e96bcf4706d754bbce5`、GPU0–3运行 `run-20261202-1728-all64-serving`：仅把同一候选图索引扩为全部64，先验每图logits及六次边界切换，再执行同一受控请求套件。启动预算1500s、套件180s、清理120s，均在18:00前。GPU4–7的全检查64图作业仍独立运行；此轮跳过重复section扫描，记录各阶段耗时，依然只用于正确性与成本诊断。

## 待验公共二进制身份复用

源码发现同一module二进制跨图反复执行纯Python逐bit CRC64，operator lowering、注册和section生产均重新识别。改为CRC-64/XZ等价256项查表，并按不可变bytes内容缓存32项结果；只缓存checksum，不缓存/延长CUDA函数或owner活期，调用方仍验证SHA和期望CRC。21项相关CPU测试通过，标准向量和8种长度随机内容与旧算法一致，修改内容不会命中错误结果。1MiB本地合成输入旧1.161s、首次查表0.105s、同内容缓存0.00085s；原始CPU回执 `experiments/results/h20-2026-12-02-multigraph-serving/local-crc-equivalence.json`。这是待GPU验证候选，未修改当前两个运行快照。

下一实验固定同一64图来源/Runtime/服务入口/请求集，唯一主要变量为该Python身份计算实现；完整输出/shape一致、capture=0才通过。先验正确性并记录启动阶段；性能比较须等其他本任务GPU作业结束，且不能把含逐图eager/诊断套件的时间与正常capture裸启动直接作收益结论。

## 全64图独立构建和正常模型服务通过（17:47）

`run-20261202-1728-all64-serving` 最终status为four-rank-current-multigraph-serving-validated。四rank各64图、72,131节点、3,354行pull；64次首次NaN哨兵replay与同shape eager最大误差均0，全部图保留后六次64→39→8→2→1→64切换同时与eager及首次输出最大误差0，完整模型capture=0。随后6case/308请求/18,100token/26 EOS与同通信参考的token、finish和执行shape完全一致。使用代表rank0公共模板/相对布局，各rank从当前Framework资源生产函数/参数，不读取自己的完整节点归档。真实请求覆盖38/39/64，其他shape已验固定输入单步logits及所选边界切换。

该轮跳过重复Python section扫描，保留结构/native校验及模型验收；1080.407s是64次eager和诊断准备的启动耗时，且与另一作业并行，不是净冷启动收益。claim c_68314…已释放，原始证据 `experiments/results/h20-2026-12-02-multigraph-serving/results/run-20261202-1728-all64-serving/`。全检查版在GPU4–7仍运行末尾，不将本结果归给不同检查模式。

17:47新claim `c_44ba17557bc04364957cc34f435ec4c4` GPU0–3启动 `shared-serving-crc-20261202/results/run-20261202-1747-all64-crc`，仅替换已CPU等价验证的CRC实现。420s启动+180s套件+120s清理预算，18:00前退出并释放。暂无此候选GPU结论。

全检查版 `run-20261202-1707-all64` 也已完成：四rank64图/72,131节点/3,354pull行，首次输出和最后六次边界切换最大误差0，完整capture=0。2487.188s含全部重复Python检查和eager，仅诊断；原始结果取回shared-all64-current目录，job_stopped=true，用户预约保留。由此全图正确性并非仅在关闭重复检查时通过。

CRC候选17:51已完成28图，输出误差0；算子阶段约0.8s/图（旧6.4），其余阶段仍5–6s/图。norm/attention/tail各自lowering约0.6s，剩余需进一步分离provider检查、生产与native构建成本。根据观察，最初420s启动预算可能不足；若超时只记部分结果并按更长有效窗口续验，不称完整成功，也不将诊断墙钟直接当端到端收益。

CRC首轮最终在420s启动预算处超时：四rank完成55/64图，误差0，claim c_44ba…已释放；不记完整成功。根据逐图实测约6–7s，改为600s启动预算，下一轮在用户18–20 GPU4–7预约内进行。用户最新明确后续使用GPU4–7，不再申请0–3。独立快照 `shared-serving-crc-profile-20261202` 增加rank0仅graph25的cProfile（不改绑定语义），另留180s请求套件和120s清理。此profile用于定位CPU成本，不将其墙钟当正式性能对照。

## CRC候选完整通过与准备阶段成本定位

`run-20261202-1800-all64-crc-profile` 已通过全64图、六次最终切换和308请求（18,100token、26 EOS）；四rank64图/3,354pull行/capture=0，controlled_differences为空。500.365s为含单图profile和逐图eager的诊断启动。进程已停，GPU4–7 reserve保留。原始结果含graph-25-rank-0.pstats已取回multigraph-serving/results目录。

profile记录graph25共2,411万次调用/14.303s（含profile扰动）：attention current-call require_live调用24,896次、累积8.408s；7次gc.collect自耗4.112s。源码核对allocation_region_suspended在恢复VMM前先GC和empty_cache，因此不能直接删GC。下一候选显式合并Framework准备阶段：同一同步、无模型更新阶段内，共享capture owner验证按(owner、scope、validator)去重，逐节点参数记录检查仍执行；所有lowering暂留VMM区外，最后保留一次GC+empty_cache，再恢复VMM并native建图。阶段退出清除缓存，下一图/下一阶段重新校验，默认路径仍逐次检查。

先选index0/25/26/56/62/63（64/39/38/8/2/1），验首次输出、六次切换和原308请求；通过后再扩64图。唯一主要变量是新的准备阶段分组（公共owner验证和分配区域生命周期共同受该阶段约束）。固定CRC候选其余源码、804bff74 Runtime和92a1a3af manifest；600s启动+180s套件+120s清理，GPU4–7现有预约，保留reserve。26项相关CPU测试通过，尚无该候选GPU结果。任何输出或cursor/owner不一致立即停并保留证据。

准备阶段分组的六图候选 `run-20261202-1813-preparation-boundaries` 已通过四rank首次输出/六次切换/308请求，controlled_differences为空。42.024s为六图诊断启动；普通图operators约0.20–0.25s，plan/comm约0.00–0.04s，其余lowering/build/output约0.63–0.74s（此前约5–6s）。job已停，reserve保留。原始证据在multigraph-serving/results下。随后只将索引扩为0..63、保持同一分组候选及请求集，验全部64图，不提前归纳净冷启动收益。

分图准备阶段合并的 `run-20261202-1816-preparation-all64` 已通过四rank全部64图、六次最终切换及308请求，完整capture=0，controlled_differences为空，reserve保留。110.066s仍包含逐图eager等诊断；图准备耗时随保留对象增多从约0.94s增长到约1.38s，原始成功证据已取回。

下一候选只将区外分配阶段从“一图一次”扩为“所有选定图一次”：各图owner校验缓存仍逐图清空；所有providers、native图及验收中间张量均在区外阶段中持有，完成所有图后保留一次GC+empty_cache并恢复VMM，再进行最终边界切换和发布服务。源码核对native current builder检查TLS cursor/context和pool，但不切换allocation region；GPU仍需验证此边界。先跑相同六图/308请求，再扩64图；固定其他候选/版本。成功后另开无逐图eager验收的生产计时路径与同二进制完整capture比较，不能将目前110s直接当性能收益。

## 统一分配阶段通过与正式性能对照计划（18:34）

跨图统一分配阶段六边界 `run-20261202-1824-allocation-boundaries`（40.023s）及全64图 `run-20261202-1828-allocation-all64`（74.084s）均通过首次logits、六次最终切换和308请求/18,100token/26 EOS；四rank完整capture=0，controlled_differences为空。两者作业均停止，用户reserve保留。计时仍包含逐图eager，不是净收益。

下一实验假设：统一准备后的全64图当前绑定可在无逐图eager验收的正常启动中减少端到端成本，稳态GPU执行应与同通信完整capture接近。唯一主要变量为图生产方式：current显式准备/构图与capture/SAVE；同GPU4–7、Qwen3-32B BF16 TP4、64 buckets、Custom AllReduce、804bff74 Runtime、同一独立SGLang快照和同一batch1服务桥。snapshot model_runner SHA d8d9a04b…仅在bcfa5d06版本增加capture服务桥发布钩子，两臂使用同一文件。

current显式设置defer output validation：保留当前provider/参数/native构建，取消逐图NaN replay/eager及最终固定输入切换，验收移到HTTP请求；不把该路径记录为逐图logits已验证。全64图均持有，但稳态工作负载仅batch1，不能外推其他batch。GPU/CPU replay沿用共同Graph63SharedPathBridge、每rank140次事件记录，h20本机warmup+5轮64token请求。先capture A取得相同prompt参考，再current B，必要时capture A2；输出token一致后才比较性能。启动边界为服务器Popen前单调时钟至health就绪，排除模型文件下载和既有编译缓存创建；capture包含SAVE归档，不能称LOAD对照。启动600s、请求180s、清理120s，失败立即保留证据并停本作业；不取消用户reserve。8项相关CPU测试及新增脚本语法检查通过。

正式性能首轮1834目录在capture前因隔离包漏带foundry_tp4_pull_probe失败，无有效计时。已补齐观测器及其两个trace依赖，并使用真实启动PYTHONPATH完成导入检查后重跑；基线和current共享同一修正后的包。该目录名为标识，不代表服务器实际启动时刻，以server.log和scheduler回执为准。

正式A/B/A已完成，三轮输出一致。A为48.064s启动/125.168 token/s；B为70.035s/125.037 token/s；A2吞吐125.346 token/s。B相比A启动约+21.97s，稳态无收益。B的rank0阶段总计operators 19.017s、plan/comm 1.100s、其余lowering/build 14.714s；不能把这些rank内分项或四rank求和当端到端成本。后续只做一次graph25 profile区分参数生产和native建图的剩余成本，作为下一阶段架构判断；含profile启动不纳入性能对照。代码仅新增profile CLI选项及来源哈希记录，不改变绑定或执行语义。

## 同入口A/B/A结论与成本归因

| 路径 | 启动墙钟(s) | batch1吞吐(token/s) | rank0 GPU replay中位数(ms) |
| --- | ---: | ---: | ---: |
| capture/SAVE A | 48.064 | 125.168 | 7.3084 |
| current B | 70.035 | 125.037 | 7.3005 |
| capture/SAVE A2 | 48.230 | 125.346 | 7.3083 |

每臂warmup后5轮64token，current与A、A2的完整token序列一致。事件统计排除首63次warmup decode，使用随后77次事件；CPU replay enqueue包含相同桥接层的event创建和提交边界，rank0 A/B/A2为93.049/76.815/88.718微秒。每个rank独立记录，不把四rank相加。相同二进制、入口、通信、GPU4–7与64图配置下，current启动仍慢21.81–21.97s（约45%），稳态差异不足以说明收益。基线为capture/SAVE，不是LOAD；模型、编译缓存与文件缓存已存在，不能泛称完全冷缓存启动。

补充单图profile `run-20261202-1835-current-profile` 也通过输出；70.134s包含profile扰动，不列入正式表格。Graph25计3,045,306次调用/1.105s，5次register_current_capture_records累计0.299s、produce累计0.262s、require_hash 21,882次累计0.250s；这些是重叠的profile累计值，不可相加。native build只约0.016s。说明当前主要热点位于CPU绑定准备，尚不能把整段22s差距逐项精确分摊。下一阶段应整理不可变调用描述/ABI与当前rank动态参数的边界，避免逐节点重复解析与注册；不以零碎检查耗时改善代替净模型收益。本轮不再无依据重复同一性能假设。

补充profile入口最初在GPU启动前发现来源清单仍写了已不用的旧graph56 packet库，未创建结果目录/未启动GPU；删除这一无效来源项后运行。实际多图attention参数由当前wrapper.run局部lowering提供，不能把旧packet库写成本轮依赖。

证据包 `experiments/results/h20-2026-12-02-all64-performance/performance-evidence-20261202.tar.gz` 包含各臂summary、完整日志、请求结果、每rank事件和cProfile、共同服务入口补丁及runner；原始SAVE二进制仍保留服务器实验目录，未混入本地证据包。全部作业已停止，用户reserve保留，无额外claim。
