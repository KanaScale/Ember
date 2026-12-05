# Decode 差距定位与针对性优化

后续用户要求的[精度审计](2026-12-04-decode-accuracy-audit.md)已定位第26token分歧为BF16舍入/并列argmax；未发现算子数学或恢复错误，新算子同输入FP64误差总体更小。但65个不同decode前缀中新组top1一致率及平均KL略差于旧组，不能把本文的单点预算通过表述为通用质量无损。生产执行代码未变，本文性能数据未重测。

## 有界计划与预注册

上一轮 Ember fastpath LOAD TPOT 9.062ms，SGLang LOAD 7.298ms，差1.765ms/token。假设：剩余差距主要来自图内小算子/通信及图外每步规划，不是 checkpoint 加载。先用同一25token prompt、既有输出前8token进行独立诊断：CUDA events区分图时间，Nsight逐节点统计，CPU单调时钟拆分fill/plan/launch/sampling。诊断不是吞吐复测，profiler结果不作正式吞吐。

唯一主要实验变量为根据诊断选出的整组decode优化；固定Qwen3-32B BF16 TP4、context64、KV512、七bucket、25输入/32输出、并发1。比较上一轮合格Ember快照、新Ember和原SGLang Foundry LOAD，每臂一次预热、一次正式测量，不扫参。不升级依赖。源码、dirty快照、Runtime及归档来源分别记录。

先验正确性：新native/SAVE/独立LOAD逐rank七bucket图/eager logits精确一致；teacher/chunk/split对独立FP32参考NRMSE≤2%、maxabs≤1；各模式完整32token一致，LOAD capture=0。正式计时用h20本机HTTP SSE单调时钟，启动从Popen到health Ready，TPOT为后31token间隔；不累计rank启动时间。若正确性失败不测候选性能；相同失败无新信息最多两次。GPU使用当前有效0–3预约，结束清理本任务进程、保留reserve。

## 诊断与实施

同机Nsight采样：Ember8步teacher continuation，SGLang一次诊断请求（含prefill及31decode，不计正式性能）。主要GEMM的四类kernel中位约39.9/20.7/9.6/8.4μs，两边几乎相同，故本轮不重写GEMM。Ember one-shot all-reduce中位7.968μs，对应SGLang push为3.040μs；128次/step约0.63ms潜在差额，不能直接视为端到端收益。Ember另有每层两次Q/K norm、一次RoPE、两次KV index_copy，且每步规划约0.17–0.26ms。Nsight有开销，首次采样含启动/跨rank等待，不能用聚合均值直接归因。

本轮整体候选`decode_fusion=True`（须`decode_fastpath=True`、BF16、context≤256）：

- Q/K RMSNorm、RoPE、KV写入融合为一个Triton kernel，保留norm→RoPE的BF16边界。
- 短上下文decode直接读取框架slot表，单kernel进行attention；不分split-KV/merge，不再每步调用FlashInfer plan，prefill仍使用原FlashInfer路径。
- ≤64KiB通信使用SGLang b8eab207衍生的Lamport push算法，输出保持独立buffer；大消息保留已有实现。只依赖独立kernel/JIT包，不使用SGLang引擎、ModelRunner或通信全局状态。
- 原算法内嵌peer地址改为Ember固定device表；current peer映射和epoch绑定在prepare重建，SAVE/LOAD都在图物化前完成。图中保存表地址，LOAD重新填内容；表、counter、workspace纳入资源归属/地址检查，退出先销毁graph再释放通信。

CPU初次失败为测试mock缺少新增push字段及快照漏装HTTP客户端，原日志保留；修正fixture/快照后51项中49通过、2跳过（CUDA、Node）。GPU融合kernel数值测试（context64/256、batch1/3/8/64、乱序slot与1/15/16/17/63/64/255/256长度）及真实TP4 push eager/12次graph replay通过。SGLang第一次profiler请求因未设置管理员认证返回403，保留失败；仅本任务临时诊断服务配置认证后采样成功，正式基线配置不变。

## 全模型验收与单轮结果

2026-12-04 14:32–14:36，北京时间；H20 GPU0–3，复用reserve `r_453021ddedb84889be08be82fa435cb3`（14–15点）。没有创建claim；后续诊断结束确认GPU为空，reserve保留。

| 指标 | 上轮合格Ember fastpath LOAD | 新Ember fusion LOAD | SGLang + Foundry LOAD |
| --- | ---: | ---: | ---: |
| 启动到Ready，秒 | 17.973 | 18.676 | 34.457 |
| 请求输出吞吐，token/s | 105.876 | **123.605** | 117.027 |
| TTFT，ms | 32.386 | 35.684 | 46.873 |
| TPOT，ms | 8.703 | **7.199** | 7.307 |
| decode速率（1/TPOT），token/s | 114.899 | **138.910** | 136.846 |

新组请求吞吐比同期旧Ember提高16.74%，TPOT减少17.29%；相对SGLang，请求吞吐高5.62%、TPOT低1.49%。**本轮固定配置基本追平decode，不能以这1.49%差额宣称稳定领先。** 请求吞吐含prefill/HTTP，不能把5.62%都归为decode加速。启动相对SGLang减少45.80%，但比旧Ember增加0.704秒；首次候选native启动60.914秒包含冷编译，SAVE18.979秒，不计入LOAD对照。

三臂各一次预热、一次正式请求。此前诊断和后续候选Nsight采样不混入上述数据；没有重测择优。旧Ember使用上轮冻结源码和原合格归档，新组使用新SAVE；SGLang沿用原合格源码、Runtime overlay和七bucket归档。

- 新native/SAVE/独立LOAD各四rank×七bucket graph/eager logits精确一致，输出全部有限。
- 新组完整32token在三种模式、预热/计时之间一致；LOAD四rank capture均为0。SAVE观察到8次capture/rank（七模型图加一次Foundry工作区准备），native为7。
- 独立Transformers FP32参考：teacher NRMSE **1.9016%**、maxabs **0.23281**；chunk/split NRMSE **1.7629%**、maxabs **0.19798**，均通过预注册2%/1.0预算。teacher误差高于旧组1.6021%，没有放宽门槛。
- **新旧Ember完整生成序列不同**（本例前25个生成token一致，第26个起分歧）；跨引擎输出也不同。这是固定精度预算内的实现差异，不是bitwise等价或通用质量验收。SGLang自身输出同原SAVE。
- 候选保留显式开关，默认关闭。实测性能范围为32B TP4、短上下文、单并发；TP2、长上下文和高并发未做模型性能验收。context>256不启用这条路径。

## 机制复核

候选Nsight仅诊断，不作第二轮性能数据。GPU kernel中位时间：

| 每层操作 | 旧Ember | 新Ember |
| --- | ---: | ---: |
| 单次小消息all-reduce | 7.968μs | 3.168μs |
| Q/K norm + RoPE + KV写入（五kernel之和） | 8.064μs | 2.176μs（一个kernel） |
| decode attention + merge | 6.688μs | 3.168μs（一个kernel） |

三个主要GEMM家族和第四投影的kernel及耗时保持基本相同；通信/attention两类变化确实进入恢复图。按次数估算，上述GPU kernel中位差约1.216ms/token，再加消除每步plan，与端到端少1.504ms/token方向和量级一致。它们是时间线诊断，非独立机制消融，不能严格相加作为因果分账。bucket1图节点从1,228降至908，其余bucket亦减少。GPU采样首次步有profiler/跨rank启动等待，聚合均值不用于性能排名。

## 版本与证据

- 本地分支`codex/native-tp-engine`，HEAD `34097e6d740dcae2ef32dfe9f091e43d32cfff7d`，保留已有dirty/untracked内容；未提交、未推送。候选实际快照：服务器`/home/kanascale/Ember/experiments/runs/decode-bottlenecks-20261204/source-v2`。
- 旧Ember：`fastpath-gpu-20261204/source`及`results/candidate-archive`；本轮旧组与上轮测量有自然波动，不能用上轮数字替代本轮对照。
- SGLang固定`b8eab207d843333be3a5a6739678dd59fe47e89a`，原`load-engine-seven-20261204`归档；Ember使用`foundry-8ebf121` overlay，SGLang使用原TP4 pull overlay，两者Runtime二进制身份分别保留，不声称完全相同的Runtime。
- 复用该固定SGLang版本的独立kernel/JIT包，并在`ember/kernels/push_reduce.cuh`保留改编说明及Apache许可证；未升级依赖。框架不导入SGLang Engine/ModelRunner。
- 新push二进制及实际SG kernel源码、Ember Runtime文件SHA在`metadata/dependencies-sha256.json`；活动源码在`metadata/source-sha256.json`。计时脚本、各rank日志、完整输出、精度诊断、三份Nsight报告、scheduler回执均留存。
- 本地忽略证据目录：`experiments/results/h20-2026-12-04-decode-bottlenecks/`。证据包108文件、11,717,316字节，SHA256 `9f1bb303a6c2492442dcf17a498f6dabd65c523eeeab27dc966b4b0418c081f9`。完整模型图归档留服务器。实验外的归档哈希不加入服务启动热路径。

本地核验107份文件SHA全部匹配（清单本身为第108份），151份源码比较中活动引擎全部一致；仅诊断helper增加候选选择参数，与证据中的`diagnose-final.py`完全相同。新增CUDA头和许可证纳入wheel package data。14:38:51确认GPU0–3为空，实际无本任务claim待释放；文档链接及diff检查通过。

本轮目标已满足，停止继续调参/重复正式测量。仍可后续探索CPU/GPU overlap、分布式top1、通信与残差norm进一步融合及更广泛负载；这些未实现，也不恢复已暂停的在线跨rank模板研究。

## 后续只读定位：为什么 Ember 图恢复阶段更慢

2026-12-04用户要求定位此前84.4ms对44–48ms的差距。本次只读核对原始日志、实际overlay源码及哈希，未运行GPU、未修改生产代码。此前把这两项直接称为完整图恢复成本不够准确：SGLang的`Loaded`统计Phase 1+2和handover，**不包含提前完成的GraphExec pool prewarm**；Ember的`graph_build`是start到finish的墙钟，且没有该预热。两边都使用四线程、二进制归档，并非Ember串行读JSON。

| 原始证据 | Ember fusion LOAD | SGLang + Foundry LOAD |
| --- | ---: | ---: |
| 各rank外层恢复计时 | 82.91–86.72ms（rank0 84.43） | 44–48ms |
| Phase 1归档解析 | 1.9–2.6ms | 2.4ms |
| Phase 2构建/实例化墙钟 | 79.9–83.2ms | 40.9–41.3ms |
| 同rank跨bucket复用 | 7 templates + 0 members | 5 templates + 2 members |
| 提前GraphExec预热 | 未调用 | 75.3–139.0ms，提前约11秒完成 |
| Phase 2实例化新增device memory | 18MB | 0MB |
| 实例化线程busy / idle | 45.3–47.6 / 34.3–35.0ms | 32.1–32.5 / 8.0–8.2ms |

直接定位到三项实现差异：

1. **缺少提前GraphExec预热。** SGLang的`hooks.py:106`在runtime setup后调用`start_exec_pool_prewarm()`；`graph_ops.py:556`将只构建/实例化、不launch的准备放在后台，与分布式初始化和加载权重重叠。Ember实际Runtime的`graph.py`已有同名API，但框架未调用。原日志明确记录SGLang `prewarm finished before Phase 2`、Ember `prewarm not used`。SGLang的75–139ms不能漏报，也不能直接加到端到端墙钟，因为它与其他初始化重叠。
2. **Ember显式关闭同rank跨batch模板复用。** `ember/graph_manager.py`调用`save_graph_manifest(..., enable_templates=False)`；原manifest确有七个单成员组。SGLang为五个结构组、两个成员复用builder后各自实例化，仍产生七个exec。此项与已暂停的跨rank模板研究不同，不涉及其他rank共享归档，也不意味稳态共享一个exec。缺少消融，不能将全部时间差归给这一开关。
3. **异步恢复没有与框架准备重叠。** Ember完成全部七bucket eager warmup后才start，随后立即finish等待；SGLang在per-shape准备循环之前start，循环内逐图handover。两边Runtime内部都有构建/实例化流水线。这个差异影响启动关键路径，但不能用来解释Phase 2自身为何快一倍。

最显著的内部热点是Ember第一批binary preparation约31–32ms，首图prep wait约31ms；后续prep降到3.5–4.0ms。SGLang模板prep约3.4–4.4ms。Ember rank0 Phase 2为81.8ms，实例化线程busy46.8ms、idle34.6ms；SGLang约41ms，busy约32ms、idle约8ms。即差距主要落在前段准备等待和实例化，而非磁盘解析或Python输出交接。提前预热是有实证支持的首要排查变量，但**现有日志不能进一步拆出31ms中driver首次使用、函数属性设置、锁竞争各占多少，也未用消融证明每项的毫秒贡献**。

额外发现：`metadata_read`约19ms包含再次执行Runtime文件指纹检查，`prepare_foundry`阶段已做过约20ms同类检查。它在84ms计时之外，不能拿来解释84对47的差额。图准备总计2.755s中2.647s来自七bucket eager warmup（约96%）；更大启动优化空间在显式资源准备替代/缩减warmup，不能直接删除会影响SAVE/LOAD地址顺序的forward。

反证与边界：Ember七图共6,882节点，少于SGLang的8,052；两边Phase 1接近，不能解释为Ember图更大或JSON解析慢。实际Runtime二进制不同：Ember `libfoundry_ops.so` SHA256 `fe8f5bafb86a66b785823319703d5f44f5516b0cadf6629b36fbfa920d77c03f`；SG扩展 `adc1f5b44d6def18af6e0f79bebe4f33a4ff1b32dc8dda2b17e0561c1c62f542`，未做同Runtime消融。

结论：目前实现具备原生LOAD生命周期与资源绑定，但没有接齐已有Runtime的恢复加速机制；不能把原生能力的设计目标当作恢复路径已优化完成。后续优先验证提前prewarm，再验证同rank跨bucket复用和恢复/准备重叠；统一记录后台工作总量、Phase 2与全组Ready墙钟。只读证据已足以确定接线缺口，具体净收益待用户授权的新实现与模型验收，未修改既有性能结果。

原始证据：[Ember rank0](../../experiments/results/h20-2026-12-04-decode-bottlenecks/evidence/results/candidate-load/workers/rank_0.log)、[启动分解](../../experiments/results/h20-2026-12-04-decode-bottlenecks/evidence/results/candidate-load/startup.json)、[SGLang日志](../../experiments/results/h20-2026-12-04-decode-bottlenecks/evidence/results/sglang-load/server.log)。本次取回[SG graph_ops.py](../../experiments/results/h20-2026-12-04-restore-path-audit/graph_ops.py)与[hooks.py](../../experiments/results/h20-2026-12-04-restore-path-audit/hooks.py)，SHA分别为`ce3819c2b88536d5467895dd4174e87e91bdf7c15a5792ea77b7846de175d989`、`bc85ee924d8879406995e38561dcdf47648c03e5c4c951eefaab9bc8d12a9ac3`，与原基线provenance一致；两侧Runtime graph.py及扩展哈希亦与原证据一致。C++ build目录不含git元数据，只作为辅助源码阅读，不作为已证明构建来源或31ms细分归因。

## 恢复三机制实现与单轮实验预注册

用户明确要求实现上述三机制并快速测Ember一轮。主要变量为三机制整体：Runtime准备后后台GraphExec prewarm；SAVE启用同rank跨bucket模板；LOAD提前映射不移动VMM cursor的剩余区间，在warmup之前start builds，warmup后按SAVE顺序finish。保留原模型、计算kernel、通信、warmup次数、精度和Runtime版本，跨rank共享研究不在范围。`graph_build`使用Runtime的build_seconds，另记submit、finish等待/交接和包含重叠warmup的restore window，禁止把重叠项相加。

可证伪假设：预热应在Phase 2前完成，恢复首次准备/实例化成本减少且在warmup内完成大部分构建，复用manifest组数少于7；稳态执行与旧fusion相同，不预设吞吐提升。源码由本地dirty快照冻结至`restore-pipeline-20261204/source`，沿用`foundry-8ebf121`合格overlay，实际身份在作业前保存。固定Qwen3-32B BF16 TP4 GPU0–3、context64、KV512、bucket1/2/4/8/16/32/64、25输入/32输出、并发1。新SAVE只作正确性/归档准备；独立LOAD一次预热、一次正式请求，无SGLang复测、不扫参。历史fusion结果只作上下文，不当同期因果对照。

先验正确性：新SAVE/LOAD各四rank七bucket graph/eager logits精确一致；teacher/chunk/split全词表logits及32生成token与旧合格fusion证据完全一致；LOAD capture=0。失败则不测性能，保留日志、修复有新信息的原因，同一原因连续两次无新信息停止。计时在h20脚本用perf_counter，Popen至health Ready和localhost SSE TTFT/TPOT/request吞吐；GPU正确性显式同步。GPU scheduler有效分配后才运行；作业有超时和finally停止服务，结束释放本任务claim、保留reserve。首次本地CPU检查8项通过，2项因Windows未安装torch无法导入，移到服务器隐藏GPU执行。

### 实施、验收与单轮结果

三项已实现并在固定32B TP4模型上验证，生产改动仅`ember/persistence.py`和`ember/graph_manager.py`：

- `prepare_foundry(load)`完成binary/context/VMM/cuBLAS准备后，按数字图序调用`start_exec_pool_prewarm`，与权重和通信资源准备重叠。记录的`exec_pool_prewarm_submit`仅为提交耗时，真实后台耗时仍保留在Runtime日志。
- 新SAVE的manifest启用`enable_templates=True`，此次四rank均为6个template+1个member，batch2/4复用构建结构，七个独立exec保持不变。原七独立template归档仍可LOAD；要获得模板复用需新SAVE。未修改计算、precision、通信kernel或归档配置身份。
- LOAD在cuBLAS workspace准备后执行地址/资源检查与不推进cursor的预映射，start后继续原七bucket eager warmup，最后按原顺序finish。CPU顺序测试确认预映射不消费cursor、finish不早于warmup；实际模型地址/输出验证通过。恢复与warmup重叠，不提前执行graph或重放allocator事件。

服务器CPU相关29项通过。GPU第一次SAVE通过全部正确性检查，但实验脚本在LOAD启动前因端口TIME_WAIT探测缺`SO_REUSEADDR`失败；保留原日志和成功SAVE，修复脚本并复用该归档，不重做SAVE。新冻结`source-v2`只修改实验脚本，生产文件与SAVE冻结源码逐字节一致。没有GPU正确性失败，没有第二次正式性能测量。

2026-12-04 15:43–15:46，北京时间；GPU0–3。结果为一次LOAD预热和一次正式请求：

| 指标 | 本轮Ember LOAD | 上次fusion LOAD（历史参考，非同期对照） |
| --- | ---: | ---: |
| Popen至health Ready | **24.189s** | 18.676s |
| 请求输出吞吐 | **126.027token/s** | 123.605token/s |
| TTFT | **32.801ms** | 35.684ms |
| TPOT | **7.131ms** | 7.199ms |
| 1/TPOT | **140.232token/s** | 138.910token/s |

**启动结果存在已确认的冷JIT混杂，不能据此宣称整体启动加速或退化由三机制造成。** 修复实验脚本后LOAD的冻结目录从`source`换为`source-v2`，独立push JIT生成的`cuda.cu`内嵌该header的绝对路径，缓存key随之变化。本轮LOAD在15:45:32生成新`.so`，`.ninja_log`明确记录编译5797ms+链接57ms=**5854ms**；上次合格LOAD已命中缓存。worker累计weights/KV ready为8.951s（旧8.939s），communication ready为16.148s（旧10.589s），新增时间集中于通信准备。此问题源于本轮快照组织；不将24.189减去5.854冒充新实测，不补跑择优。下次实验应在固定源码绝对路径完成SAVE/LOAD，或在计时外先准备同路径的JIT产物。

机制实测：四rank均提前完成prewarm，约85ms，与权重准备重叠；首次binary prep约3.5–4.2ms，旧约31ms。`graph_build`各rank为83.270/43.534/83.071/58.597ms，最大值仍约83ms，没有证明全组构建工作本身减半；与warmup并发期间部分rank出现node attrs/instantiate耗时增加，原因尚未单独消融。每rankPhase 2新增设备内存4MB（旧18MB）。warmup后的`graph_finish_wait_and_handover`只有0.399–0.473ms，表明后台构建完成于warmup窗口；完整图准备2.713–2.714s，对比历史2.754–2.758s仅少约40ms。不能把“尾部等待低于1ms”写成“所有恢复工作不到1ms”，也不能把历史吞吐约2%的差异归因于仅改启动的三机制。

正确性：新SAVE与独立LOAD均通过四rank×七bucket图/eager逐元素相等；三种teacher/chunk/split全词表logits与原合格fusion证据完全一致，各rank一致；SAVE预热、LOAD预热及唯一正式请求32token全部与旧fusion相同；LOAD四rank capture=0。验证后保留三项实现，不追加调参或GPU测量。通用模型/长context等未扩大验收。

资源与来源：SAVE claim `c_ede534d8d088430684e99de9f8284bdd`及LOAD claim `c_63e4afa11d1d461eb02fb1ddd1acd352`均已释放，后者15:45:38释放；15:48:29重新查询monitor及直接nvidia-smi均GPU空。原16–19点reserve保留。Runtime graph.py/扩展与原合格hash一致；304活动源码文件与最终冻结快照相同，未升级依赖、未覆盖服务器原dirty工作区、未提交/推送。

本地[原始summary](../../experiments/results/h20-2026-12-04-restore-pipeline/evidence/results-v2/summary.json)、[启动分解](../../experiments/results/h20-2026-12-04-restore-pipeline/evidence/results-v2/load/startup.json)、[分析](../../experiments/results/h20-2026-12-04-restore-pipeline/evidence/analysis.json)及全部失败/成功日志、源码、JIT编译记录、分配回执已取回。证据包678文件（677项SHA全部核验），3,218,278字节，SHA256 `10e71ad53575aec388efb0182eecad4bfdb08066065cc1853d2263080a289469`；完整新archive留服务器并在证据中保存内容SHA。正式结果仅这一轮，SGLang没有复测。

### 进一步定位预注册：恢复与warmup争用诊断

用户进一步要求定位83ms对44–48ms的差距。已有分解显示慢rank0/2的实例化线程busy约71ms、rank1约30ms，idle均约10ms；特别是唯一member实例化25.8/25.7ms对5.9ms，batch1 node attrs15ms对0.2ms。假设：后台restore与eager warmup并发造成CUDA Driver上下文/API争用，延长局部build，但因被warmup隐藏未必损害总体物化。

有界诊断保持原`restore-pipeline-20261204/source-v2`绝对路径、Runtime二进制、原新SAVE归档和JIT缓存，不改生产文件。只用实验sitecustomize在worker注入测量：overlap原生产顺序；serial在start返回后读取pending.build_seconds等待后台构建完成并全rank barrier，再运行原warmup，allocator/输出finish仍在warmup后。两臂各一次启动与七bucket/32token正确性检查，无HTTP正式吞吐测量。唯一主要变量为build与warmup是否重叠；若serial没有降低异常实例化/attrs耗时，则争用假设受反证。必要时仅追加一份overlap Nsight启动trace定位API等待，不作正式启动/吞吐数据。计时由服务器原Runtime日志与单调钟保存；失败或两次同因无新信息停止，保留全部结果。

16:01重新查询0–3空，复用本人16–19点reserve `r_2a8561771a814a078cdf6ee002eda28e`，无新claim；结束清理作业、保留reserve。诊断输出在`restore-contention-20261204`，不改归档、不重新SAVE、不升级依赖。

### 争用定位结果：CUDA Driver锁等待与预热覆盖不足

诊断完成，未修改生产代码，也没有追加正式吞吐测量。两组使用同一冻结源码绝对路径、同一七图归档和已存在push JIT；304文件SHA再次匹配，JIT `.so`时间戳仍15:45:32，未重编译。overlap、serial及后续Nsight组均通过四rank七bucket图/eager校验、32token同旧fusion与capture=0。

| 本轮同条件诊断 | overlap原顺序 | serial等待build完成后warmup |
| --- | ---: | ---: |
| 四rank Runtime build | 62.39–63.98ms | 49.56–51.04ms |
| 图准备总时间 | 2.6099–2.6102s | 2.7307–2.7310s |
| warmup | 2.584–2.585s | 2.656s |

单次受控结果支持warmup并发放大局部恢复成本：移除并发后约少12–14ms，异常长的节点属性调用消失/明显缩短。serial包含全rank build完成barrier，图准备总时长反而增加约121ms，其中warmup本身也有波动；不能把121ms严格分账或宣称稳定幅度。上次43.5–83.3ms的rank分化本轮未原样复现，因此83ms不是固有常数，结论不依赖重复取得最大值。

随后只采一份overlap Nsight启动trace（cuda全部API、NVTX、OSRT；不将profiler绝对耗时当正式性能）。**已直接定位到libcuda内部读写锁等待**：

- `cuGraphKernelNodeSetAttribute`一次19.606ms，内部`pthread_rwlock_wrlock`19.599ms。
- `cudaGraphInstantiateWithFlags`一次22.431ms，内部同类锁等待16.743ms。
- 栈为`Foundry apply_binary_kernel_attrs → cuGraphKernelNodeSetAttribute → libcuda.so.580.178.04 → __pthread_rwlock_wrlock`，不是Python GIL/JSON解析的推测。
- 同进程主线程在`ember_eager_warmup`范围内同时执行`cuLibraryLoadData`及首次`cudaLaunchKernel`；对应例子kernel launch持续17.793ms，时间覆盖上述两个长调用。其他rank也有18–19ms属性调用，几乎全部在同类锁内。

因而可确认：当前重叠窗口包含Driver密集的lazy module/kernel初始化，恢复构建/实例化与warmup以及彼此之间争用Driver资源。受控启动对照与API/OSRT栈相互支持。没有锁owner采样，不能逐次证明锁由哪一个线程持有，也不能声称全部35ms历史差额都是warmup造成。早期约31msbinary prep已被提前prewarm降到约4ms，当前瓶颈已转移。

残余差距有两项结构性因素，已确认事实但未量化独立贡献：

1. **kernel-only预热不覆盖Memcpy执行资源。** Ember batch8/16/32/64各有131个D2D MemcpyNode；部分为multimem通信前后copy/clone，batch1/2/4各1个。SG归档各bucket无MemcpyNode（batch8也有64个memset）。实际Runtime `build_prewarm_graph`将非kernel节点替换成`cuGraphAddEmptyNode`，且不设置完整node attrs。因此“prewarm已完成”不等于所有真实exec资源已热；Ember正式实例化仍新增4MB，SG为0。该4MB不是41ms额外耗时的充分解释，尚未做真实Memcpy预热消融。
2. **复用程度不同且部分差异是真实kernel约束。** Ember六个结构组、只有batch2/4同组；SG五个结构组，batch2/4/16同组。Ember batch16/32有64个节点的拓扑约束标签不同（`C4_1_1N1_10_1`对`C2_1_1N1_36_1`），不能强行合组当相同图。Ember总节点仍较少，rank1曾约43.5ms，因此“多一个template”不足以解释慢rank83ms。

与SGLang的调度差异只能作源码支持的解释：其BaseRunner warmup有跨runner一次性标志，EagerRunner可提前warmup，capture循环前还有GC等CPU准备；Ember在start返回后立即开始原七bucket eager forward。未采同期SG启动trace，不能断言其44–48ms内完全没有竞争。

后续优化优先级：保持端到端重叠，先把首次module/kernel准备与图Driver API阶段错开，尽可能让构建重叠CPU准备；其次评估真实Memcpy/attrs资源的预热，或减少通信copy/clone。以全组图Ready/启动墙钟验收，不能为了局部build好看直接改成serial；本轮未实施这些新优化。

第一份Nsight启动脚本误命名`profile.py`遮蔽标准库，未生成trace；重命名并保留失败脚本/日志后唯一成功trace通过。该失败不计为新的模型/性能结果。GPU作业均退出，scheduler确认0–3空；4–7的其他用户进程未触碰，原reserve保留，无claim待释放。

证据：[对照分析](../../experiments/results/h20-2026-12-04-restore-contention/evidence/analysis.json)、[API等待与栈](../../experiments/results/h20-2026-12-04-restore-contention/evidence/api-waits.json)、[节点清点](../../experiments/results/h20-2026-12-04-restore-contention/evidence/graph-workload.json)、[原始Nsight](../../experiments/results/h20-2026-12-04-restore-contention/restore-trace.nsys-rep)。60文件证据包（59SHA核验）102,341字节，SHA256 `d8237088310900f875f72018fbe940adb89de656dc52d352ff64e212a48dba56`；9,886,162字节原始trace另行取回并核SHA。SQLite留服务器，取回来源/调用栈/耗时与全部诊断脚本。保留单次实验限制，不推广稳定性能排名。


## 初始化前置与内存节点预热：实现及实验预注册

2026-12-04，用户要求实现上一轮建议。有限方案：LOAD 的第一个 bucket eager forward 在 Runtime build 前完成，剩余 bucket 仍与 build 重叠；每个 bucket 恰好一次、顺序不变，不添加 capture 或模型计算优化。此举隔离首次 module/kernel 初始化，不能保证后续 bucket 不再加载任何新 kernel variant。不为了制造 CPU overlap 添加无用 GC/哈希扫描。

Runtime 使用固定输入 SHA 的隔离 Foundry 源码补丁，在已有 prewarm 专用线程创建私有两字节设备 scratch，保留 D2D memcpy/memset 节点类型与边，instantiate 后销毁，绝不 replay；非 D2D/其他节点仍为空。已核对该 hook 的 VMM region 为 thread-local，专用线程默认 disabled，scratch 不推进主线程 cursor。它预热资源类别，不访问旧模型/peer 地址，也不声称完整复制 node attrs。ENV `FOUNDRY_EXEC_POOL_PREWARM_MEMORY=0` 仅供消融。新二进制需新 SAVE，禁止给旧归档改身份。

可证伪假设：整组候选将减少 first-forward 与 restore 的 Driver 争用，并减轻正式 instantiate 的内存资源分配；最大 rank graph build / 全组 graph ready 墙钟应降低且输出精确一致。主要变量为初始化调度与资源预热整组，不独立归因单项。控制：同一模型、配置、Runtime 新二进制与新 SAVE、同一绝对源/header 路径；基线用旧 materialize 顺序和 memory prewarm 关闭，候选启用两项。SAVE 提前建立 JIT 缓存，留存日志与身份，随后各 LOAD 一次，不挑最快。

验收：Qwen3-32B BF16 TP4，GPU0–3有效 reserve（重新查询），七bucket1/2/4/8/16/32/64，context64/KV512，decode_fastpath+fusion，25→32token、C1。先全rank图/eager、三种teacher全logits对旧fusion、完整输出一致及LOAD capture=0；再单轮localhost请求。服务器 perf_counter 计Popen到Ready、请求及rank图阶段，重叠时间不相加。首次forward、剩余warmup、build、handover、total分别记录。任何地址/输出/资源生命周期错误停止，不据此声称收益；同假设两次无新信息失败即停止。若无净收益，保留实验证据并调整/关闭候选，不重复刷数据。


### 初始化前置与内存节点预热结果

已实现并完成一次受控 SAVE / 两臂各一次 LOAD。新 Foundry 来自原固定源码的隔离复制，仅修改 `CUDAGraphParallel.cpp` 的 prewarm；构建前 SHA `09210b27ddd1aded3f8b07aa1feb66433757c0590975bf4dcd22c32aa81c179f`，补丁后 SHA `f2467bacf21b6153cb220e25223f8277af24a126df0bdf417866ef3d6620e9de`。原合格 Runtime 未覆盖。两臂同一新二进制、新归档、绝对源码/header 路径，SAVE先完成JIT；baseline仅恢复旧materialize/warmup方法并关闭memory prewarm。旧方法的来源和SHA记录于identity.json。完整版本、构建和补丁收据随证据保存，不以目录名冒充commit。

| 指标 | 对照：旧调度/kernel-only预热 | 候选：首次forward前置+D2D/memset预热 |
| --- | ---: | ---: |
| rank0 build | 64.622 ms | 54.343 ms |
| rank1 build | 64.110 ms | 50.909 ms |
| rank2 build | 62.956 ms | 53.050 ms |
| rank3 build | 68.613 ms | 54.491 ms |
| 最大rank图准备墙钟 | 2.631046 s | 2.638496 s |
| Popen→全组服务Ready | 18.874209 s | 18.973306 s |
| 正式instantiate额外device memory（Runtime日志） | 4 MB/rank | 0 MB/rank |
| 单请求输出吞吐（含首token） | 120.946 token/s | 107.081 token/s |
| TTFT | 39.310 ms | 73.067 ms |
| TPOT | 7.265688 ms | 7.281243 ms |

最大rank build降低20.58%，正式实例化的新增memory消失；早期prewarm从83.0–86.0ms变为87.2–91.3ms，此额外工作在权重准备期间完成。首次forward占2.4295–2.4299s，其后六bucket约176.8–182.7ms足以遮住50.9–54.5ms恢复。warmup后handover0.473–0.531ms。**整个图准备反而多7.45ms、启动多99.10ms；没有证实端到端启动净收益。** 原baseline恢复本就被2.6s warmup遮住，局部build缩短不自动缩短关键路径。

这是整组单次测量，不能独立量化first-forward和memory prewarm各自贡献，也不能证明锁等待完全消除。TPOT差0.21%，含首token的吞吐下降主要体现本轮TTFT从39.3到73.1ms，原因未进一步剖析；不丢弃该结果、不补测挑选较快请求、不宣称稳态吞吐提高。候选仍与剩余eager warmup重叠（其中有CPU派发和CUDA调用），没有将它包装成完全纯CPU窗口，也未保证所有bucket变体的首次初始化都已提前。

正确性：新SAVE、对照LOAD和候选LOAD的四rank×七bucket图/eager精确一致，teacher/chunk/split全词表logits同旧fusion精确一致，完整32token一致，两个LOAD均capture=0。模型数学、通信buffer所有权、图输出和allocator顺序未改变。

基于无端到端净收益，首次warmup前置作为 `TPConfig.restore_warmup_first=False` / CLI `--restore-warmup-first` 实验选项保留，默认仍用旧重叠顺序。该调度字段不进入归档执行兼容身份：两策略不改变形状/地址/计算，但**换Foundry二进制仍须新SAVE**。新增两种调度的分配顺序测试及配置身份测试，最终相关CPU31项通过；最终开关版另做正确性验收，不增加性能轮数。内存预热通过 `experiments/overlays/restore-resources/apply.py` 提供，须在固定输入源码的私有副本构建；`FOUNDRY_EXEC_POOL_PREWARM_MEMORY=0`可关闭。支持当前Ember的D2D与memset资源类型，其他节点及完整node attrs并未补齐，不称通用完整图预热。

构建失败记录：首次PATH选到系统CMake3.22，不满足4.0；改用原构建的CMake后，补丁遇到CRLF字符串替换和Driver API版本名问题。修复为先验SHA、统一LF、`cuMemAlloc_v2/cuMemFree_v2`；第三次构建成功，失败源/log保留。这些均发生在GPU验收之前。最后将候选改为默认关闭的配置开关；最终源码独立快照，不覆盖正式测量源，最后一次仅验正确性（新快照路径可能触发JIT，不纳入性能比较）。

服务器产物位于 `/home/kanascale/Ember/experiments/runs/restore-resources-20261204/`：`source`是性能测量源码，`source-optin`是最终开关版，`foundry-source/python`是新Runtime，`results/save/archive`是配套新归档。使用最终候选需同时选择 `PYTHONPATH=.../source-optin:.../foundry-source/python` 和 `--restore-warmup-first`，其余沿用本报告固定TP4配置；不全局升级依赖。可复现实验入口为 `experiments/native_tp_restore_resources_check.py`，支持独立新目录的SAVE/对照/候选，勿对已有结果重复运行。


最终开关版验收已完成：31项CPU通过，真实Qwen3-32B TP4 LOAD四rank七bucket及三种全logits、32token均同旧fusion精确一致，capture=0。最终343活动源码同冻结快照逐字节核对。16:39:19北京时间scheduler确认GPU0–3空，作业全退出，原reserve保留，无claim。没有追加正式性能轮数。

证据：[分析](../../experiments/results/h20-2026-12-04-restore-resources/evidence/results/analysis.json)、[实验身份](../../experiments/results/h20-2026-12-04-restore-resources/evidence/results/identity.json)、[Runtime构建身份](../../experiments/results/h20-2026-12-04-restore-resources/evidence/runtime-identity.json)、[最终正确性](../../experiments/results/h20-2026-12-04-restore-resources/evidence/final-validation/checks.json)、[CPU检查](../../experiments/results/h20-2026-12-04-restore-resources/evidence/cpu-final.log)。788文件包（787 SHA逐一通过）4,483,262字节，SHA256 `0d8cc2b56ac41acac534c95f7028a06da36556539fb209b7a931829f0f636f83`；包含前后源码、补丁/构建失败及成功日志、JIT来源、全部模型验证与请求记录、scheduler记录。完整图归档和新Runtime二进制留服务器，不自动提交私有证据。


### Ember与SGLang恢复实现对照：剩余构建差距

2026-12-04用户要求按实现方式继续对照。本轮只读源码、归档结构和已有原始日志，未运行GPU实验、未改生产代码。对照为上午SGLang固定fork/旧pybind Foundry与下午Ember候选/隔离stable-ABI Foundry，不是同Runtime的同期因果实验。补取`cuda_graph_setup.py`与`graph_ops.py`并核SHA与原SG测量provenance精确匹配；SG二进制debug记录的`/tmp/foundry-wheel.9MBw2u/src`已不存在，未把别的C++版本冒充它的实际构建源。

两边都在各rank独立读七个二进制归档，用manifest同rank分组，4线程准备，再后台构建/实例化，最后主线程allocator/output交接；不是Ember逐节点Python而SG C++、不是SG跨rank只建一次，也不是Ember仍读JSON。Python两版`start_graph_builds`都先CUDA synchronize，进入capture stream再调用native API。SG `_log_restore`明确用`pending.build_seconds`，Ember相同；GC、按shape准备及全部warmup不包含在这个build值内。

为减少Python/交接和计时范围差异，直接对比native Phase 1/2日志（四rank范围）：

| 阶段 | SGLang固定基线 | Ember默认顺序/kernel-only | Ember前置+memory预热候选 |
| --- | ---: | ---: | ---: |
| Phase 1读取/解析/图壳 | 2.5 ms | 1.8–2.2 ms | 1.7–2.1 ms |
| Phase 2构建+实例化墙钟 | 40.9–41.4 ms | 60.6–62.6 ms | 49.0–52.3 ms |
| instantiate线程busy | 32.0–32.6 ms | 51.0–52.7 ms | 40.0–40.5 ms |
| instantiate线程idle | 7.9–8.2 ms | 9.1–10.6 ms | 8.0–11.5 ms |
| template build累计（含等待prep） | 22.7–23.3 ms | 37.1–52.4 ms | 38.3–42.3 ms |

build与instantiate并发，不能把表中子项相加。候选剩余Phase2差约8–11ms，日志将主要差额落在instantiate线程busy（约8ms），部分rank还有idle增加。模板构建时间也更长，但并非全部进入关键路径。此前44–48ms是SG总build的近似历史说法；本次重读原始SG日志按三位小数显示45–49ms，宜用上表40.9–41.4ms做统一native阶段比较。

**差别一：框架安排首次初始化的窗口不同。** SG `capture_cuda_graphs`先创建`EagerRunner(... run_warmup=not defer_distributed_setup)`，正常非deferred路径先调用共享的`BaseRunner.warmup`，`mr._kernel_warmed_up`保证decode runner再次调用不重复；然后进入Foundry capture_scope，在其中start restore，后续有GC、dummy batch、metadata及按shape工作。Ember默认在其首次模型forward之前start；候选只前置batch1，仍与其他batch的真实forward并发，不保证新kernel variant/Driver API不再争用。旧Ember Driver rwlock等待已有Nsight直接证据；本次候选没有新trace，不能声称锁完全消除。SG源码说明其如何错开首次准备，不证明所有配置都无Driver竞争。

**差别二：图结构和模板复用不同。** Ember七图是六template+一member（2/4）；SG是五template+两member（2/4/16）。它们最终都实例化七个独立GraphExec，SG的优势是少完整构建一个CUDA图，而非少一个exec。按manifest计算：Ember七图总节点6882少于SG8052，但真正完整构建的template节点是**5973对5734**，反而多239（约4.2%）。Ember完整template中有526个MemcpyNode，SG为0。Ember batch16/32还存在64个kernel的cluster约束差别，不能强行归并。此为统计和结构事实，不能直接把多一个template换算成全部时差。

**差别三：Ember通信布局产生混合节点图。** `TPCollective.all_reduce`的大消息路径copy进对称区；`linear_reduce`可直接写对称区，但`_finish_reduce`仍clone出独立结果供原地残差操作，`all_gather`也clone，避免把外部对称storage作为持久化输出。当前batch8/16/32/64每图131个D2D拷贝，SG对应归档没有MemcpyNode。新prewarm将新增device memory从4MB降到0，仅证明资源池增长已提前，正式图仍要添加这些节点、绑定真实地址及instantiate。

实际每template instantiate：batch1 Ember4.1–4.2ms、SG4.4–4.6ms；batch8 Ember6.3–6.8ms、SG4.7–4.9ms；batch16 Ember6.3–6.6ms、SG4.7–4.9ms；batch32 Ember6.3–6.5ms、SG4.2–4.4ms；batch64 Ember6.0–6.4ms、SG3.6ms。大bucket混合图持续较慢，与其更高的恢复成本相符，是下一步最有依据的目标；kernel/cluster参数及Runtime也不同，尚不能把每个额外毫秒归给copy，需同Runtime受控消融才能定量。

其他差别：Ember按小到大SAVE，SG按大到小SAVE；当前Ember native模板遍历来自unordered_map，日志顺序也不同，并非按代价调度。可能影响流水线填充和idle，未消融，不列为已证明主因。两种Foundry ABI/二进制有别，Python包装均只调用一次native批量入口，现有证据不足以把差距归因stable ABI或绑定开销。Ember元数据阶段重复Runtime指纹约19ms在build外，删它不能解释上述Phase2差额；无证据把该差距归因防御代码。

后续优先级：先固定同Runtime与资源布局，检查四个大bucket的真实Memcpy节点生命周期，尝试保留独立输出语义的copy融合/结果buffer复用；随后评估兼容GEMM选择带来的template合并及构建顺序。不要直接删clone破坏残差或图输出所有权，也不要仅为恢复强制较差的GEMM。若目标为端到端启动，应单独针对约2.43s的首次warmup，当前约50ms build已被剩余准备遮住，继续缩短局部build不自动产生服务启动收益。

新增可复核证据：[日志阶段/按batch解析](../../experiments/results/h20-2026-12-04-restore-path-comparison/analysis.json)、[来源SHA](../../experiments/results/h20-2026-12-04-restore-path-comparison/provenance.json)、[SG初始化顺序](../../experiments/results/h20-2026-12-04-restore-path-comparison/sglang_cuda_graph_setup.py)、[SG恢复入口和计时](../../experiments/results/h20-2026-12-04-restore-path-comparison/sglang_graph_ops.py)。本轮不改实现、不升级依赖、不追加GPU测试。
