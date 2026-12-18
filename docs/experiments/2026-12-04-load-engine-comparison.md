# SGLang Foundry LOAD 与 Ember LOAD 单轮对照

用户要求快速取得一套配置、一轮数据。最终配置为Qwen3-32B BF16 TP4、H20 GPU4–7、25输入/32输出token、并发1、context64、max batch64、KV总容量约512token、decode bucket1/2/4/8/16/32/64。SGLang关闭radix cache，保留Custom AllReduce与overlap，按合格LOAD接线关闭FlashInfer allreduce fusion。Ember使用已验收的合并/融合+chunk128优化组LOAD。

初始计划用max batch4、1/2/4三个bucket；SGLang SAVE捕获成功，但现有TP4 pull恢复接线要求非空pull注册，而三个小bucket仅用push，报错`SAVE did not complete graph input registration`。保留失败，不绕过检查，也未测该配置性能。随后统一两边为上述七bucket，64触发pull；各自重新SAVE，再分别LOAD一次。SAVE准备不计入比较，不复用不同容量的旧归档。

实验前假设为Ember的原生恢复路径启动更快，稳态吞吐由实际数据判断。比较变量为整套引擎+其合格Foundry接线，不作单项机制消融。Popen→同机health为启动（50ms轮询）；每个LOAD先一次25→32预热，再一次同负载SSE计时，perf_counter在h20采集。不清文件/JIT缓存，不含SAVE准备；运行顺序SGLang SAVE、Ember SAVE、SGLang LOAD、Ember LOAD。正确性要求各引擎SAVE/LOAD完整输出一致、预热/计时输出一致、32token全部完成；核实SGLang真正恢复7图且通信guard激活、Ember LOAD capture=0。若校验失败则停止、不发布收益结论；作业超时480秒。

两种attention/通信实现、KV page布局及必要Runtime overlay不同，记录差异；单轮不作统计显著性或通用排名推断。GPU以有效scheduler分配执行，有界超时，结束清理进程、保留reserve。

## 结果

| 指标 | SGLang + Foundry LOAD | Ember LOAD |
|---|---:|---:|
| 进程启动到HTTP健康（秒） | 34.844 | 18.077 |
| 预热后请求输出吞吐（token/s） | 116.823 | 93.265 |
| TTFT（ms） | 47.795 | 37.373 |
| TPOT（ms） | 7.293 | 9.861 |
| decode输出速率，1/TPOT（token/s） | 137.118 | 101.414 |

本轮Ember启动减少48.12%（16.767秒）；请求输出吞吐低20.17%。请求吞吐为32 / HTTP请求开始至流结束时间，包含prefill；decode速率为31 / 第一至最后token间隔。均为h20本机loopback端到端指标，包含框架调度和HTTP/SSE，不是纯GPU kernel计时。每边只有一个计时请求，不是饱和吞吐或统计稳定排名。启动亦包含模型加载、依赖导入等，不把全部差额归因于Graph Restore。

两组均完成32token，SAVE/LOAD与预热/计时输出各自一致。**跨引擎输出不完全一致，不能宣称等价精度**；本轮仅验恢复/重复一致性，未新增独立数值参考验证。SGLang四rank各恢复7图（日志恢复阶段约45–49ms）、pull通信guard均通过；Ember四rank LOAD capture次数均为0。SAVE准备启动SGLang46.975秒、Ember21.816秒，仅供过程追踪，不作为对照结论。

## 版本与边界

- 本地基点`34097e6d740dcae2ef32dfe9f091e43d32cfff7d`，未提交原生引擎优化使用服务器冻结`native-throughput-20261204/source-qualified`；本轮不改引擎。runner为[compare_load_engines.py](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/compare_load_engines.py)。
- SGLang fork commit `b8eab207d843333be3a5a6739678dd59fe47e89a`；实际包源码、Runtime `.py/.so`与Ember源码SHA记录在`provenance.json`。SGLang dirty列表保留，`git diff --ignore-space-at-eol --numstat -- python/sglang`为空。
- SGLang使用`sglang-tp4-pull` overlay和`compact-load-20261203`恢复helper；Ember使用`foundry-8ebf121` overlay。两者二进制不同：SG hook SHA `e66444086bdac852dcdeff1b06b97b9450a70df2e49e5510c9d7b741cf446dc9`、ops `adc1f5b44d6def18af6e0f79bebe4f33a4ff1b32dc8dda2b17e0561c1c62f542`；Ember hook `e011175215eac81c15029dd6a6d4dbc8b613887adb2263494931b0784ee16adc`、ops `fe8f5bafb86a66b785823319703d5f44f5516b0cadf6629b36fbfa920d77c03f`。目录名不代替实际构建身份，也不据此声称同Runtime机制消融。
- 同Python环境`sglang-foundry-push-probe`，Torch2.14.1+cu130、FlashInfer0.7.4、Transformers5.19；模型`/home/kanascale/models/Qwen3-32B`。未升级依赖。SGLang KV page1，Ember page16；通信/调度、VMM配置仍不同。比较的是当前可运行的两套LOAD方案。

## 证据与收尾

最终服务器目录`/home/kanascale/Ember/experiments/runs/load-engine-seven-20261204`及对应`-job`；首次准备失败在`load-engine-compare-20261204`。完整图归档留服务器。原始summary含token IDs、逐事件SSE时间、启动命令和输出；日志、版本哈希、调度记录与runner打包到本地忽略目录`experiments/results/h20-2026-12-04-load-engine-comparison/`。

作业退出码0、总墙钟145.679秒。11:54:03确认GPU4–7为空；使用有效09–12点reserve `r_24811d712caf42da87955d2572da15d0`，未创建claim，保留reserve。证据包706,391字节，SHA256 `5e0059f2bea1af99eade55aa0c705151ec0d0aef2bb6e8c9a3190e0b5d0e4abe`；39项文件逐项核验。全部工作未提交、未推送。


## 新实验预注册：未加Ember适配的旧SGLang + Foundry

2026-12-04，用户明确要求对照组不使用我们提供的任何新适配。此前本页SG基线使用了CustomAllReduceV2恢复overlay及compact-load helper，不能作为原始Foundry对照；本轮替换该基线，不沿用其数据。

对照定义：从固定SGLang commit `b8eab207d843333be3a5a6739678dd59fe47e89a`的git对象导出干净Python源码；原工作树仅EOL差异但仍不直接使用。Foundry取保留的`sglang-foundry-seeded-b8eab`原安装，其26个包文件已逐一匹配wheel RECORD，hooks/pins是原始SHA，无ember-original备份。复制到独立只读来源目录，SG子进程PYTHONPATH只含该SGLang与Foundry，不含Ember/compact-load/TP4 overlay，不设置任何EMBER适配变量；保留原pins，预期disable_custom_all_reduce=True、enable_torch_symm_mem=True。旧Foundry已有的prewarm/模板/原生集成照常使用，不人为关闭它自带的能力。

Ember固定为已验收`restore-resources-20261204/source-optin`（与当前源码一致），使用原合格`foundry-8ebf121`Runtime，decode_fastpath+decode_fusion开启，restore_warmup_first=False（无端到端净收益的候选关闭），不加入新memcpy预热Runtime补丁。两组依赖版本相同：Torch2.14.1+cu130、FlashInfer0.7.4、Transformers5.19.0、Triton3.8.0；SG使用原seeded Python环境。

假设：相对禁用Custom AR的原始Foundry基线，Ember保持更短启动且decode吞吐有优势；单轮结果也可能反证。主要变量是两套完整引擎/恢复实现，不独立归因某个机制。固定Qwen3-32B BF16 TP4、GPU0–3、25输入/32输出、C1、context64、KV512、maxbatch64、七bucket1/2/4/8/16/32/64；SG关闭radix、prefill graph、FlashInfer allreduce fusion，与此前一致。两组各新SAVE并验证后分别LOAD，仅一次预热和一次正式计时请求。SAVE不计启动对照，两组各自同绝对源路径完成SAVE/LOAD并复用JIT缓存，不清缓存。所有计时在h20 localhost，以perf_counter测Popen到health及SSE事件；不是Windows转发时间。

正确性：每组SAVE/LOAD完整输出一致，预热/计时32token一致；SG必须实际LOAD每rank七图、Custom AR关闭、Symm开启且无Ember guard/hook、无恢复fallback；归档检查通信kernel类型。Ember四rank七bucket图/eager、历史全logits、capture=0验证。跨引擎输出是否相同单独报告，不要求不同BF16实现bitwise等价。失败停止性能结论，保留原始结果，不补测挑优。

CPU准备后使用有效GPU分配，有界作业600s，16:58查询0–3空，已有16–19点reserve `r_2a8561771a814a078cdf6ee002eda28e`，结束清理进程、保留reserve。源码/Runtime指纹、环境、命令、归档来源在实验外记录；不改原基线环境或生产引擎。

## 原始旧基线单轮结果（2026-12-04）

上述预注册已执行完成，无追加正式轮次。Qwen3-32B BF16、H20 GPU0–3、TP4、输入25/输出32 token、并发1；各LOAD一次预热后一次正式请求。

| 指标 | 原始SGLang + Foundry LOAD | Ember LOAD |
|---|---:|---:|
| 进程启动到HTTP健康（秒） | 34.613 | 19.372 |
| 预热后请求输出吞吐（token/s） | 102.782 | 124.465 |
| TTFT（ms） | 57.559 | 35.247 |
| TPOT（ms） | 8.184 | 7.155 |
| decode输出速率，1/TPOT（token/s） | 122.187 | 139.763 |

Ember本轮启动减少44.03%（15.241秒），请求吞吐提高21.10%，TPOT降低12.58%，decode速率提高14.38%。请求吞吐含prefill和HTTP开销，decode为第一至最后token的31个间隔；均为h20本机单调时钟采集。只支持这套短输入、单并发的一轮结果，不是饱和吞吐或稳定排名。启动包含导入、模型加载、运行时与图准备，不能把15.241秒全部归因于Graph Restore。

基线身份：SGLang固定commit `b8eab207d843333be3a5a6739678dd59fe47e89a`，git archive干净源码；Foundry 0.1.0rc5原安装的26个文件全部匹配wheel RECORD。实际导入路径仅指向独立`sglang-original/python`与`stock-runtime`；没有我们的Custom AR恢复适配、compact-load helper、Ember overlay或EMBER环境开关。结束后6972个SG源码文件、26个Foundry文件及82个Ember源码/Runtime文件哈希与运行前身份一致。runner为[compare_stock_load_engines.py](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/compare_stock_load_engines.py)；它只在外部启动/测量SG，不给SG进程注入Ember代码。

原始pins实际令`disable_custom_all_reduce=True`、`enable_torch_symm_mem=True`。四rank归档均实际含Torch `multimem_all_reduce_kernel`，每张图129个该通信kernel、258个MemcpyNode；没有Custom push/pull。这也澄清：此前“SG没有memcpy节点”仅适用于加过Custom AR恢复适配的旧对照，不适用于本轮原始Foundry基线。原始Foundry支持Symm AllReduce，不能简称为“不支持AllReduce”。本轮替换的是整套对照实现，没有单独消融通信机制，不能把全部差额归给Custom AR。

正确性全部通过：两引擎SAVE/LOAD及预热/正式请求的完整32token一致，跨引擎本次也完全一致；Ember四rank七bucket图/eager最大绝对误差0，teacher/chunk/split全logits与历史合格fusion参考逐元素一致，LOAD各rank capture=0。SG四rank各实际LOAD七图，无恢复fallback。此次没有新增独立FP32质量审计，单提示输出一致不证明通用精度等价。

恢复细分保留不利结果：SG日志`Loaded 7`为54–59ms/rank，native Phase1为2.5–2.6ms、Phase2为49.9–53.5ms；Ember后台`graph_build`为74.124–105.918ms/rank，完整图准备2.7011–2.7014秒，其中warmup约2.676秒，与build重叠，warmup后交接0.518–0.613ms。两边日志边界不完全一致，不能将四rank求和；Ember整体启动更快也不意味着局部构图更快。本轮使用默认重叠调度，未启用无端到端收益的`restore_warmup_first`候选或新memcpy预热Runtime补丁。

两组各自新SAVE只用于准备归档与校验，SG/Ember准备启动110.729/62.812秒，不混入LOAD对照。保留缓存并固定各自SAVE/LOAD绝对路径；没有清缓存或按冷启动定义测量。运行顺序固定，单轮不分离系统状态、缓存与调度噪声。

服务器证据根为`/home/kanascale/Ember/experiments/runs/stock-load-20261204`，完整图归档保留服务器且逐文件SHA已记录。原始summary、四组日志、正确性/启动数据、版本身份、原包Python源码、通信节点审计、归档SHA及scheduler记录已取回[本地证据](../../experiments/results/h20-2026-12-04-stock-load-comparison/results/summary.json)。证据包61文件、60项SHA全部核验，2,441,647字节，包SHA256 `6d9e209141c1f4c74eb22e73ccd3ac343de91531b4260ee8bf4a8c4508ab4ea5`。

作业退出码0、总墙钟251.440秒。17:10:45最终scheduler确认0–3无进程，直接nvidia-smi映射也确认；4–7其他作业未操作。复用16–19点reserve并保留，无本任务claim需要释放。未改生产引擎、未提交/推送；不再追加测量。
