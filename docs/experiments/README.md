# 核心实验与证据索引

维护日期：2026-12-07。图恢复加速暂时停止。表中数据属于不同冻结版本，单轮结果不能视为稳定排名；每份报告保留配置、原始证据位置、身份与失败记录。

## 核心数据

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
