# 当前状态与接续点

维护日期：2026-12-04，北京时间。本文是单会话接续的工作状态，不替代实验原始证据。

## 代码整合：恢复实验成果归入本地 main（2026-12-04）

本次整合`codex/explicit-launch-descriptors`上的当前源码、相关测试、后端overlay、实验报告和暂停决策。保留默认关闭的norm/QKNorm描述符、attention资源批次、离线ABI绑定及可选压缩执行缓存；不把无显著收益的候选改为默认。实测源码按原始字节入库以保留证据SHA，完整日志/二进制/归档和私有报告继续保留在本地忽略目录。

本次仅做提交完整性、Python语法及diff检查，沿用各报告已有CPU/GPU验证，不新增实验，不推送远端。整合后当前工作分支为本地`main`；下方历史“未提交/当前分支”描述按当时状态解释。在线模板重建研究仍按下述决定暂停。

## 当前决策：暂停在线跨 rank 模板重建研究（2026-12-04）

用户决定暂时放弃该研究路径。当前以SAVE可提前完成、在线恢复速度优先为目标：最新模板重建45.710秒、同期完整归档LOAD35.974秒，未取得稳态吞吐收益；持久化产物更小不足以抵偿启动成本和继续适配后端ABI的投入。此处体积收益指磁盘归档，未证明运行时CPU内存或GPU显存占用更低。

停止该方向的新增实现、调优及GPU实验，包括为追平LOAD继续扩展完整离线ABI和局部capture替代方案；用户明确恢复前不自动续跑。保留现有代码、默认关闭的实验开关和原始证据，不删除未提交成果，不改变服务默认路径。下方历史记录中的“下一步/若继续”均不再是当前执行计划。

Ember目标仍是通过Framework + Runtime co-design恢复并拓展实际模型执行收益。后续选题以完整归档LOAD为恢复基线，优先识别推理框架兼容性造成的具体优化损失，再决定新切片；当前未自动启动替代项目。可复用的通信恢复、资源所有权和参数契约成果保留。决策依据见[架构决策ADR-015](decisions.md)。

## 最新完成点：离线ABI布局/原生当前参数绑定已验收，未获显著加速（2026-12-03）

[实验报告](../experiments/2026-12-03-offline-abi-program.md)。新增64图参数布局预编译与native批量绑定，并在第二候选中让operator provider直接交付当前CUDA节点与owner，Runtime读取两种CUDA参数封装，省去Python逐参数对象中转。6项native CPU和9项现有绑定检查通过；两候选均四rank各64图完整产物逐字节等价、logits误差0、完整capture=0、6case/308请求/18,100token/26EOS输出一致。`mm`/`copy_`等仍做局部capture，**完整离线语义ABI未完成**。

第一候选启动中位45.874秒，对照45.963秒，仅差0.089秒。第二候选45.710秒，对照46.121秒，减少0.411秒（0.89%）；两对差值0.818与0.004秒，不能宣称稳定显著收益；同期LOAD35.974秒，仍差9.736秒。吞吐约125token/s。保留默认关闭的实验路径，不继续重复最终打包/中转优化；若继续需直接改变高覆盖率后端的参数生产机制，不能把布局预编译误称为完成全语义绑定。所有前轮dirty成果保留，未提交；证据在本地忽略目录`experiments/results/h20-2026-12-03-offline-abi/`。

两份证据分别442/534文件逐项SHA通过，最终6份活动源码与实测快照一致。22:48:37确认GPU0–3进程为空、无本任务claim、用户reserve保留；本轮测量结束。

## 最新完成点：attention共享资源批次降低恢复0.81秒（2026-12-03）

[本轮报告](../experiments/2026-12-03-attention-resource-batch.md)。Framework每图导出一次共享wrapper/plan/workspace/alibi快照与独立逐层KV，Runtime持有并批量消费；保留owner/换代检查，FlashInfer内核和局部capture不变，默认opt-in关闭。10项相关CPU检查通过；四rank各64图logits误差0、完整capture=0、六边界与308请求/18,100token/26EOS一致。

同GPU0–3同源runner的off/on/on/off启动46.698/45.829/46.020/46.780秒；中位数46.739→45.925秒，减少0.814秒（1.742%），吞吐约125token/s。同期LOAD35.754秒，仍差10.170秒。方向一致但仅固定配置各两轮，不外推；没有完成全算子离线ABI绑定机制。21:59:40作业清理完成，无claim，用户reserve保留。分支不变，之前所有dirty成果保留；原始结果与实测源码归档在本地忽略目录，493文件逐项SHA通过，5份活动源码与实测版本一致；尚未提交。

## 最新复评：共同 capture allocator 准备无收益，已撤回（2026-12-03）

[实验记录](../experiments/2026-12-03-capture-preparation-epoch.md)。尝试由Framework持有整个恢复阶段资源，Runtime将每rank284次局部capture的device/host allocator清理合并到阶段入口一次，保留同步和公开capture生命周期。四rank64图、六边界、308请求/18,100token/26 EOS输出通过；11项相关CPU检查通过。候选启动48.701/46.413秒，关闭46.327秒，同期LOAD35.619秒，图准备分阶段亦无下降。两次无收益后撤回活动源码中的候选接线/helper/测试，源码与124文件证据在忽略归档保留；不继续重复allocator清理优化。用户GPU0–3 reserve保留，作业结束。此前QKNorm等未提交成果保留。

## 最新完成点：SGLang JIT 显式 ABI/资源槽接缝（2026-12-03）

[实验报告与原始证据](../experiments/2026-12-03-explicit-jit-abi.md)：在固定 fork 的隔离副本中，Framework 的 QKNorm 实际 dispatch 现在可不执行 kernel、不创建局部图，直接导出当前函数句柄、完整结构参数和四个显式资源字段；Runtime 用当前 rank 地址绑定并交付既有批量 native 生产。单调用逐字节与真实捕获节点一致；四 rank 各64图、六边界和308请求/18,100 token/26 EOS 输出通过，完整模型 capture=0。15项相关CPU测试通过。默认关闭该 opt-in。

**未证实可重复启动净收益，也未追平 LOAD。** 最终 owner 版本同一 runner 的开/关为46.131/46.794秒、完整 archive LOAD35.639秒，在线候选仍慢10.492秒；之前两组开/关差异方向相反，不把本次0.664秒差值外推。首编新JIT出口的58.647秒另列，不与预编译后的恢复混算。QKNorm仅覆盖每rank 4,096个节点，其他算子仍做局部capture；operator准备累计每rank约3.3秒，LOAD缺口还含其它逐图参数及图生产成本。停止按同一假设逐类扩展小JIT算子，若继续在线模板方向需先解决高覆盖率`mm`/`copy_`后端完整ABI与其余lowering成本。GPU0–3作业结束，用户reserve保留，无本任务claim。

## 最新完成点：现有实现三维基线与新机制进展（2026-12-03）

**压缩执行缓存达到LOAD级恢复（20:30，固定配置已验证）：**[报告与证据](../experiments/2026-12-03-compact-archive-load.md)。同一H20 GPU0–3、Qwen3-32B BF16 TP4、64图、同版二进制/服务入口下，直接LOAD中位35.816秒，45.30MB压缩完整rank归档启动时并行解包再LOAD为35.739秒，在线共享模板重建46.515秒；三组输出与参考一致、吞吐约125token/s。解包0.876–0.895秒包含在启动边界，和模型初始化重叠；staged/direct的0.077秒差在噪声内，不宣称更快。该收益来自**提前物化的rank专属完整归档**，并未缩短在线模板重建；同codec共享模板assets仅3.74MB，压缩执行缓存约12.11倍、解包后需873MB磁盘。可选ready门、CPU stage helper与runner已保存，默认路径不变。71文件证据归档逐项SHA通过，本任务GPU进程清空，用户reserve保留，无claim。

**当前调用复用候选已停止（20:15）：**[原始过程和失败证据](../experiments/2026-12-03-current-call-reuse.md)。11,974次相同调用全部是图内重复，跨图为0；修正统计后尝试图内复用，但GPU审计发现当前CUDA参数`arguments`不同，故未执行复用/性能对照。候选执行代码已撤回，原基线未覆盖。一次同机阶段计时得到重建46.903秒及每rank约3.4秒算子、4.9秒其它图准备；这些成本量级提示必须改变在线恢复机制，不能靠小缓存追平LOAD。GPU0–3本次由用户预约并使用，作业已停止；本次及次日GPU4–7的reserve均保留，无claim。

**LOAD追平方向复评（19:30）：**[关键路径复评](../experiments/2026-12-03-load-parity-co-design.md)确认每rank全64图约3.4秒算子准备、0.7秒plan/通信、5.7秒其余lowering/打包/建图，不能四rank求和。尝试把公共结构/DAG预编译移到早期Framework CPU进程，但真实1095节点结构重复64次仅约0.145秒；候选源码已全部撤回，避免把低上限微调积累为复杂度。下一机制应取消逐图现场ABI/参数发现，用Framework提前生成受版本约束的调用程序、Runtime批量绑定当前rank资源；这是设计，尚未实现或GPU验证。19:30 GPU4–7由他人有效作业占用，本任务无claim；次日既有reserve保留，未新增预约。

**恢复口径补充（18:05）：**用户指出SAVE可提前准备，关键是已有产物的LOAD速度。沿用main `3d8aee6`冻结实现及原`capture-1`完整archive，在GPU4–7两轮LOAD→重建→重建→LOAD交错。Popen→health中位数LOAD **35.329秒**、当前模板重建**45.576秒**，LOAD快**10.247秒（22.48%）**；共同batch1吞吐约125 token/s。LOAD四rank各恢复64图、通信注册guard通过，四臂固定请求输出与参考一致。故下文“重建比capture/SAVE快”的结论只适用于SAVE准备也计入时，不能推断已有归档的LOAD更慢。详见[独立LOAD恢复对照](../experiments/2026-12-03-load-vs-rebuild-recovery.md)。76文件证据本地SHA核验，服务进程清理，使用既有reserve且保留、未新增claim/预约。

任务1报告统一见[启动、吞吐与持久化体积](../experiments/2026-12-03-main-rebuild-baseline.md)。固定main `3d8aee6`及合格外部环境，使用early来源子进程，不开操作数预取。两组capture/current、current/capture交错结果：启动中位数49.424→45.877秒（重建快3.548秒，7.18%），吞吐125.283→125.054 token/s（基本持平），完整图资产873.043→140.129MB；纯cugraph216.043→54.011MB。重建本次SAVE写出3.7KB，完整依赖包另含共享结构和配方。结论限于固定配置的两组测量，跨时段稳定收益仍未证明。278文件证据已本地SHA核验，GPU作业已清理，reserve保留，无本任务claim。

当前分支`codex/explicit-launch-descriptors`，基于`773eac2`，未提交实现/文档仍保留。任务2先尝试同源CUDA norm描述出口及当前launch契约，但切换后端造成77请求token差异，已停止；后改为原CuTe编译对象直接物化private library、从当前host IR核compact ABI并绑定当前资源。GPU0–3再次通过四rank各64图/72,131节点、逐图logits误差0、六边界、308请求/18,100 token/26 EOS；完整capture=0、norm局部capture=0。16项相关CPU检查通过。

**三组交错性能已完成：原重建46.782秒、CuTe候选47.024秒、capture/SAVE48.351秒（启动中位数）。候选相对原重建慢0.242秒，没有取得新机制净收益；相对capture快1.327秒，不能全归因于此次norm机制。** 吞吐分别124.950/124.711/125.450 token/s，基本持平。保留默认旧路径及新opt-in，不继续重复本假设。详情、全部轮次及失败见[候选记录](../experiments/2026-12-03-explicit-norm-descriptors.md)。本轮400文件证据及196份冻结源码已本地SHA核验，8份合格源码与本地字节一致；旧382文件候选证据保留。

**15:22阶段按用户要求停下且未抢后续卡时。** GPU0–3 claim于15:22:23释放，reserve保留。18:00用户提出新的LOAD实验后，使用原有18–19点GPU4–7 reserve完成上述对照。当前新任务已结束。将来若继续，先依据实际恢复关键路径选择下一切片；目前只证明norm可脱离局部capture，未证明全模型后端协议通用或额外启动加速。

## 最新整理点：启动 overlap 合并 main（2026-12-03）

将`codex/startup-source-overlap`的来源预取、Framework hook、CPU来源子进程、操作数预取实验开关、相关测试与两轮实验文档整理提交，并快进合并到本地`main`。默认仍关闭这些实验开关，性能结论与限制保持如下记录。大型原始证据和临时脚本继续保存在本地忽略目录，私有报告未纳入提交。本次合并没有新增执行机制，也未重跑CPU/GPU实验；沿用已记录的验证，并核对提交源码与实测版本字节一致。未推送远端；以下“分支/未提交”表述是各轮实验完成时的历史状态。

## 最新完成点：进一步启动 overlap（2026-12-03）

同一`codex/startup-source-overlap`分支保留前轮及本轮未提交成果。尝试当前操作数准备前移、静态调用编译进一步前移、独立CPU来源进程三种机制。首次VMM未物化前创建tensor view失败，修正为描述/准入/view三阶段。三个修正候选及来源进程单独开启均通过四rank各64图/72,131节点、capture=0、逐图logits误差0、六边界与308请求/18,100 token/26 EOS；26项相关CPU检查通过。

**优先保留较简单的来源CPU子进程：两组同期early为62.348/61.097s，source-only为59.250/58.168s，中位数减少3.013s（4.88%）。** 当前参数仍在rank原进程绑定，来源准备与权重初始化/加载重叠。两个线程操作数候选没有净收益；完整进程+操作数预取前两轮45.318/45.134s，但后三轮69.073/63.728/64.740s，未取得可重复额外收益，不推荐开启。所有机制默认关闭，保留显式消融入口。吞吐仍约124–125 token/s。

后半段early/capture也共同变慢，原因未定位；source-only仅两组同期对照且顺序固定，3秒结果不作为稳定跨时段承诺，不与前轮收益相加，也不宣称已经证明它快于capture。后续若继续，应先比较更大串行lowering/参数生产机制的成本，不再无界重复当前线程方案。详细全部轮次、机制、版本和失败见[本轮记录](../experiments/2026-12-03-startup-operand-overlap.md)。

北京时间12:32:40已确认GPU4–7与本任务CPU进程清空、无claim；本轮直接沿用今天11:00–14:00用户reserve，今天及明天预约均保留。服务器候选已冻结，本地`experiments/results/h20-2026-12-03-startup-operand-overlap/`归档1028文件逐项SHA核验，19份本地实测源码与最终候选一致，未覆盖原服务器dirty工作区。

## 最新完成点：启动来源 overlap（2026-12-03）

分支 `codex/startup-source-overlap`，基于已推送的 main `8356120`，本轮改动未提交。用户重新授权必要 CPU/GPU 实验。第一候选以单个 CPU 线程预取下一图来源，`off/serial/overlap` 消融未显示净收益，已冻结停止。第二候选 `early` 在 Framework 加载权重前启动同一纯 CPU 准备，CUDA/当前参数生成仍在原线程。28 项 CPU 检查通过；两个候选均通过四 rank 全64图、六次切换及308请求/18,100 token/26 EOS，完整capture=0。

第二候选完成三组交错净性能测量：early中位数46.147s，原重建off为47.559s，capture为47.309s；分别减少1.412s（2.97%）和1.162s（2.46%）。三次early均快于三次capture，吞吐仍约125 token/s。首个off51.954s偏慢，保留该轮，不据此声称节省6s。计时统一服务器Popen→health、50ms轮询。默认仍off；early需固定Framework hook，以约140 MB/rank原始来源及额外Python描述换取加载期提前准备，未测峰值RSS。

北京时间11:36:23确认GPU4–7进程为空、无claim；使用的现有reserve `r_f4075578fd6041a788439fefecc12111`（今天11:00–14:00）及用户后续预约均保留。服务器候选目录 `experiments/runs/source-overlap-early-20261203/` 已冻结；原合格目录与服务器dirty工作区保持不变。本地证据 `experiments/results/h20-2026-12-03-startup-source-overlap/` 共498文件逐项SHA核验，13份本地实测源码与冻结版本一致。源码/输入身份、所有轮次和收益边界详见[本轮记录](../experiments/2026-12-03-startup-source-overlap.md)。后续可基于该合格版本评估内存预算或其他配置，不必继续重复本配置实验。

## 最新整理点：main 提交与分支收敛（2026-12-03）

最新全 64 图当前参数绑定、批量生产、启动准备优化、相关测试、接口/架构文档及核心实验结论整理到 `main`。19 份最终实测源码按原始字节保存，避免 Git 换行转换使运行身份失配。旧实验文档以 `archives/history_experiments.zip` 和清单保留；私有 `docs/reports/`、大型结果包、本地运行目录及旧多 Agent 配置继续仅在本地保存。精选证据与复现边界见[结果说明](../../experiments/results/README.md)。

四份测试依赖的本地 SGLang 源码已复制到带来源、SHA256 和许可证的 `tests/fixtures/sglang-static-preparation/`，四个测试模块改用此固定样本，不再依赖被忽略的本地 checkout。未修改模型执行机制，也未新增 GPU 实验。用户要求本次停止继续测试、后续再跑：初轮 339 项检查有缺少 PyTorch 及回环网络受限的失败；在授权回环网络、UTF-8 模式下单独重跑的 9 项 HTTP 检查通过。整理后的完整测试仍待后续执行，不声明全套通过。

本节取代下方历史记录中的“当前分支/未提交”描述；下方性能数据、版本与实验边界仍按原始记录解释。远端同步与旧分支清理以实际 Git refs 为准。

## 分支整合（2026-12-03）

当前工作分支已切换为 `main`，HEAD `8ffca48648165430a7cea6e227462f992c00a1a2`。检查并 fetch 后确认，chunk-prefill、跨 rank 模板、启动准备优化和站点来源文档分支的提交均处于同一条历史线上，已全部快进整合至本地 `main`，较 `origin/main` 领先 7 个提交；未推送、未删除旧分支。

最新实验实现及文档仍有大量未提交、未跟踪成果，分支整合未将它们提交。整合前后核对 4,194 个原有路径，文件字节、原有删除状态及暂存区均保持不变；三个远端新增来源文档保留本地原文，差异仅为远端多出的末尾空行。本节是整合后唯一主动追加的工作区修改。核对清单与三份原文备份保存在本地忽略目录 `experiments/runs/branch-integration-20261203/`。以下分支名与 HEAD 是各实验完成时的历史记录，不代表当前分支。

## 最新完成点：批量绑定启动优化（2026-12-02）

分支仍为 `codex/rebuild-startup-preparation`，HEAD `7d20f76c7e342db1acba2304c2a3660bff3409ce`，改动未提交，原有dirty成果保留。[本轮记录](../experiments/2026-12-02-batch-current-binding.md)。冻结候选服务器目录为 `batch-qualified-recipe-20261202`，804bff74 Runtime与既有SGLang基线未升级。

**同一1s health轮询下，重建三次49.157/49.028/48.033s，中位数49.028s；上一轮current约57.3s，降低约14.4%。** 交错capture/SAVE为49.027/48.028/48.033s。统一50ms精测两对为重建47.999/47.315s、capture47.733/46.775s，重建仍分别慢0.266/0.540s，尚未实现快于capture。不能选较早51.313s的慢控制组宣称胜出，也不混用轮询口径相减。吞吐仍约125 token/s。

实现：当前局部调用记录整批生产不可变native参数/函数表，取消逐节点注册对象往返；通信包整批交付，DAG一次检查顺序；共同push/attention owner在每图准备阶段检查一次；每rank当前module image查询1113次只实际拷贝51次；合格整份配方先核根SHA，省去逐call JSON/身份重建。保留当前scope、ABI、资源、通信注册及native校验。细粒度view/extent/call缓存实测无收益，已撤回；只保留高成本结构摘要的阶段复用。

最终候选四rank全部64图、各72,131节点、3354行pull、完整模型capture=0，逐图logits最大误差0，六次切换及308请求/18,100token/26 EOS一致；69项相关CPU测试通过。限定独占准备窗口，禁止module卸载/重载与结构性mutation，不称通用热更新支持。

后续重点应改为算子局部lowering/capture及Python/C++当前记录的批量导出，继续压缩便宜校验没有证据支持。本轮代码冻结，19:51:41确认GPU4–7进程为空、无本任务claim，两份用户reserve保留。所有候选原始结果及源码在服务器batch-*隔离目录；精测runner独立保存，未覆盖此前冻结计时入口。

本地证据已保存至 `experiments/results/h20-2026-12-02-batch-current-binding/`：23次运行、1172文件逐项SHA通过，归档SHA `d80e13d6fd23e3e5a5330a797922fc7c2e9a9670325d6d0707018830c8514951`；19份本地实现与实测快照一致，并保存源码前后diff和结构化结果。

## 前轮完成点：准备描述优化（2026-12-02）

分支 `codex/rebuild-startup-preparation`，改动未提交，原有dirty成果保留。[本轮记录](../experiments/2026-12-02-startup-prepared-descriptors.md)与证据 `experiments/results/h20-2026-12-02-prepared-descriptors/` 已保存。

**净启动从70.035s降到57.406/57.209s，降低约18.0–18.3%。** 同配置近邻capture/SAVE为48.026s，当前仍慢约9.2–9.4s。共同batch1服务入口吞吐约125 token/s、GPU replay约7.30ms，稳态基本持平。全部64图四rank各72,131节点、逐图logits误差0、六次切换及308请求/18,100token/26 EOS通过，完整模型capture=0；性能路径跳过逐图诊断，5轮64token输出一致。固定Qwen3-32B BF16 TP4、804bff74 Runtime、64 buckets；不称LOAD对照，不外推其他模型/批次。

本轮机制：按完整不可变值复用scope/variant描述校验；配方只解析一次；VMM范围预编译索引。push函数从当前comm的一次局部调用取得并持有，跨图复用owner，各图参数仍由自己的当前gate生成。首候选在旧全局函数查询处SIGSEGV，原始证据保留，底层成因未定；新来源路径通过全图和两次性能运行。55项相关CPU测试通过。

后续若继续压缩，重点是约22s的rank内CPU准备，考虑稳定调用描述与当前参数向native批量传递，先量化可省预算；不能将局部profile相加或四rank求和当启动收益。不要回到无owner的全局push候选遍历。

全部实验作业已结束，无本任务claim；只用GPU4–7，未取消reserve。当晚18–20 `r_90dfe91444bf4af89cef5f78d642cf7e` 及次日11–14 `r_f4075578fd6041a788439fefecc12111` 均保留。新实验前重新核scheduler和进程。

## 较早运行停点（17:52）

**全64图四rank独立构建、全图固定输入logits和正常模型服务均已通过。** 每rank64图、72,131节点、3,354行pull，完整模型capture=0；逐图首次输出和六次边界切换与eager最大误差0。正常服务6case/308请求/18,100token/26 EOS的token、finish、逐请求执行shape与参考一致。真实请求覆盖38/39/64，其他shape单步logits和所选边界切换已验。

两份原始结果均已取回：全检查 `experiments/results/h20-2026-12-02-shared-all64-current/run-20261202-1707-all64/`（2487.188s诊断启动），跳过重复section扫描的正常服务 `experiments/results/h20-2026-12-02-multigraph-serving/results/run-20261202-1728-all64-serving/`（1080.407s诊断启动）。两者都与另一作业并行，含64次eager等诊断，不是净启动收益。前者仅停作业、保留用户预约；后者claim c_68314…释放。

CRC候选首轮已按420s预算超时退出：四rank完成55/64图，已完成logits误差0；没有全64图或服务验收结论。claim `c_44ba17557bc04364957cc34f435ec4c4` 已释放，原始结果在 `experiments/results/h20-2026-12-02-multigraph-serving/results/run-20261202-1747-all64-crc/`。operator约0.8s/图（旧6.4），剩余lowering/build/output约5–6s/图；初始420s预算不足是本轮停止原因。

**用户最新要求：后续使用GPU4–7；只释放本任务claim，不取消任何reserve。** 当前GPU4–7在用户已有预约 `r_90dfe91444bf4af89cef5f78d642cf7e` 内运行 `run-20261202-1800-all64-crc-profile`（18:00启动，600s启动预算、180s请求套件、120s清理，保留reserve）。18:02已通过11图，最大误差0。隔离目录 `shared-serving-crc-profile-20261202`，仅增加可选rank0单图cProfile；本轮复验全部64图及308请求，并profile graph25定位剩余成本。GPU前仍须查询并确认有效预约和进程。
用户预约GPU4–7：17–18 `r_9997b0f246e9489d8f9dad60ab004ff6`（当前无本任务作业），18–20 `r_90dfe91444bf4af89cef5f78d642cf7e`，次日11–14 `r_f4075578fd6041a788439fefecc12111` 均保留，不取消。下一步收CRC完整结果，定位重复provider检查等剩余成本；性能比较仍须固定同一二进制/服务入口/通信/64图覆盖，并排除诊断重复工作，单独比较h20并行启动墙钟与稳态。不以当前诊断启动外推净收益。

## 12 月 2 日全64图来源与共享两图接续

全64图代表SAVE `all64-call-trace-20261202-1634` 受控308请求/18,100token与参考一致；64图72,131节点的调用映射全部闭合，结构与旧同通信基线逐图一致。来源包、原始回执、映射在 `experiments/results/h20-2026-12-02-all64-call-trace/`；已生成全64图当前参数来源manifest（仅代表相对偏移/调用语义，不是目标rank参数），SHA `92a1a3af17b70d3a7431ef8ddec5e6efe2bf0f66cc8d36cba59a85ae70a940c6`。

共享batch64/39已通过 `run-20261202-1645-switch-reference`：四rank按64→39→64→39切换，每次与同shape eager及首次已验证输出逐元素相等、完整capture=0，258行pull。前两次失败证据保留：首轮SIGSEGV原因未定；第二轮eager沿用了错误shape wrapper，已修正对照入口。当前正在准备batch64/39/8/2/1混合push/pull/memset全图共享验收，再扩全部64图。原始证据在 `experiments/results/h20-2026-12-02-shared-current/`；不能算正常serving或净收益。

## 12 月 2 日 batch 64 全图接续

16:27 北京时间，Graph0 / batch64 四rank各1,098节点、1,097当前函数及3个当前alibi初始化节点，NaN输出完全覆盖，`[64,151936]` logits与同rank eager逐元素相等，完整decode capture计数0。[记录](../experiments/2026-12-02-batch64-current-binding.md)和本地 `experiments/results/h20-2026-12-02-graph0-current-full/run-20261202-1625-full/summary.json` 已保存。claim已释放。batch2/8/39/64分别独立启动的全图验收完成；尚未完成多图同时持有与切换、全64图生产及净收益。下一步[全64图计划](../experiments/2026-12-02-all64-current-binding.md)：一次代表SAVE补齐所有图的调用来源，再共享rank资源生产多图。85.039s仅诊断启动。

## 12 月 2 日 batch 39 全图接续

16:21 北京时间，Graph25 / batch39 四 rank 全图输出已通过：[记录](../experiments/2026-12-02-batch39-current-binding.md)。每 rank 1,095 节点、1,094 当前函数；705 算子、129 norm、128 attention/merge、3 tail、129 当前注册 pull 和事件全部绑定。NaN 哨兵完全覆盖，`[39,151936]` logits 与同 rank eager 逐元素相等、完整 decode capture 计数 0。成功原始回执 `experiments/results/h20-2026-12-02-graph25-current-full/run-20261202-1619-full/summary.json`；首轮旧 Runtime pull 拒绝门禁失败也已留存。两轮 claim 释放，用户未来预约保留。下一步 batch64 的3个 attention 初始化节点及全图；之后多图共享准备与全64图验收。73.118s 仅诊断墙钟，没有性能收益结论。

## 12 月 2 日 batch 8 全图 GPU 接续

16:02 北京时间，**Graph 56 / batch 8 四 rank 全图 replay 与模型输出已通过**：成功回执（本地材料，未纳入 Git：`experiments/results/h20-2026-12-02-graph56-current-full/run-20261202-1600-current-memset/summary.json`）。每 rank 1,223 节点、1,158 当前函数，当前 cuBLAS counter 的 64 个 memset，NaN 哨兵被完整覆盖，`[8,151936]` logits 与本 rank eager 逐元素相等，完整 decode capture 计数 0。使用 GPU 0–3 的新预约已自动释放、进程清空；原 17 点之后预约保留。HTTP health 短暂 503 后就绪，155.134 秒诊断启动不作性能结论；正常 serving、多输入和全部 64 图尚未验证。下一步扩展 batch 39 的 705 当前算子、shape39 plan 和 pull 注册，再接完整图。

15:29 北京时间，[batch 8 实验](../experiments/2026-12-02-batch8-current-operator.md)已推进到四 rank **native 图构建完成，但 replay 挂起、模型输出未通过**。修复了把 memset 计入函数数的旧检查，并给 native host preflight 增加 memset 支持；隔离新 `ops.so` SHA256 为 `804bff74b7f66c7f650fbea24009864744c62f0f6aebeb3563e39b0b5e69a2f8`，原对象重链接精确复现旧 SHA 后仅替换 preflight 对象，构建回执已取回。12 项 C++ host 测试通过。

定位运行 `run-20261202-1526-diagnostic` 的阶段日志和 faulthandler 证明四 rank 都在 native replay 后的 CUDA synchronize 等待；当前算子生成的 64 个 memset 指向本进程 cuBLAS counter，地址不同于代表 VMM offset。已实现 `prepare_graph8_capture_memsets` 直接消费当前局部调用参数，持有 capture owner；这一路用于无请求的 disposable startup，要求 Framework cuBLAS workspace 持续存活。相关 17 项 CPU 测试通过，候选已部署到 `graph56-shape8-plan-20261202`，**地址修正尚未 GPU 复验，不能宣称已解决 replay 或模型正确**。下次从该候选全图 replay/eager 对照继续，不先扩展其他 shape。

四次运行 claim 均已清理释放，原始结果在 本地目录（本地材料，未纳入 Git：`experiments/results/h20-2026-12-02-graph56-current-full`）。15:29:46 调度器全部 GPU 的可申请列表为空；新的 4–7 claim 因其他用户分配而失败，未启动第五次运行。本任务没有活跃 claim，用户未来预约保留。按无可用 GPU 停止条件停下。

## 本日较早结果

14:21 北京时间 Graph 56 全图候选已完成 CPU 接线与隔离部署：shape8 attention packer、64 个当前 split-K memset、norm/tail/push/output/event、native build/replay/eager 对照；语法、offset 来源、合格环境导入及 19 项相关 CPU 测试通过。**尚未 GPU 验证，不得称为 Graph 56 全图或模型输出成功**。入口与停点见[batch 8 实验记录](../experiments/2026-12-02-batch8-current-operator.md)。调度器复查 GPU 0–7 均有其他作业进程，本任务没有活跃 claim；用户未来预约保持原样。按用户的无可用 GPU 停止条件停下，下次需重新查询调度器，并从该候选的四 rank 全图输出验收继续。

14:12 北京时间 [Graph 56 / batch 8 当前算子与 shape8 attention plan](../experiments/2026-12-02-batch8-current-operator.md)四 rank 通过：每 rank 769 个当前 kernel 参数/函数、15-word shape8 plan，完整模型 capture 计数 0。首轮误判 split-K 64 个 memset 为 `copy_` 调用而失败，核代表节点序列后已改为 `aten.mm` 内嵌节点；两次原始运行及清理回执已保存，claim 均释放。**尚无 batch 8 完整 native 图或模型输出**；下步将已有 CPU memset provider 纳入真实 catalog，再接 shape8 attention、norm、tail、push 和 output。

14:02 北京时间 [Graph 62 / batch 2 当前完整 native 图](../experiments/2026-12-02-batch2-shape-plan.md)已通过固定 Qwen3-32B BF16 TP4 四 rank 验收：每 rank 1,159 节点、1,158 当前函数、NaN 输出哨兵完全覆盖，`[2,151936]` logits 与同 rank eager 全模型逐元素相等（最大绝对误差 0），完整 decode capture 计数 0。代表 Graph 62 只提供结构/偏移，目标 rank 未读取完整节点归档的结论尚无 syscall 追踪。服务器启动 98.045 秒仅为诊断，无同边界性能对照，不算收益。成功原始回执（本地材料，未纳入 Git：`experiments/results/h20-2026-12-02-graph62-current-full/run-20261202-1401/summary.json`）已取回；claim 已释放，四卡清空。下一步验证 batch 8 memset 与 batch 39/64 pull，最后才评估多图共享准备和收益。

13:50 北京时间后续[shape2 plan 与当前 attention 参数包实验](../experiments/2026-12-02-batch2-shape-plan.md)通过：四 rank 均显式准备 batch 2 FlashInfer 15-word plan，并从各自 KV、workspace、alibi、VMM 地址生成 64 个 384B 包；本 rank 128 个局部 attention/merge 节点核对除 C++ 填充字节外的全部语义字段，完整模型 capture 计数 0。Graph 62 的 Q 经过前置 direct-copy 才进入 FlashInfer；`sm_scale` 必须采用 Framework 层值，不能用 FlashInfer 默认值。原始成功和三次失败回执均保存；最新 claim 已释放且四卡清空。**Graph 62 的完整 native 图、模型输出和收益仍未验收。**下一步接 norm、tail、push、output/event 的 batch 2 当前来源并生产全图。

11:34 北京时间 h20 GPU 0–3 变为空闲，成功 claim `c_c24ae2e5535640d4831040cf3b8d3dd3` 并立即运行 batch 2 当前算子 probe。四 rank 均生成 769 个当前算子节点参数和 769 个当前函数句柄，完整模型 capture 计数均为 0；结构 SHA256 均与代表 batch 2 图一致。[原始摘要和日志](../experiments/2026-12-02-batch2-current-operator.md)已保存。该 claim 在停止服务、GPU 清空后释放；11:37 调度器回查无本任务活跃分配和 GPU 0–3 进程。原定 17:00 重跑同项的 cron 已移除，未使用预约 `r_9596612361774074afa17e89d4d4dc89` 已取消。**这只验收算子级参数/函数，未构建 batch 2 完整 native 图，也没有模型输出或性能收益结论。**下一步需补 batch 2 专属 attention、copy、tail、通信和 output/event 后做全图模型验收。

## 12 月 1 日多图重建扩展尝试

[四类边界图的实施与采集记录](../experiments/2026-12-01-all-graph-call-trace.md)已开始。代表 rank 的 64 个 v2 图 CPU 结构清点通过：batch 2 新增 64 个 direct-copy kernel；batch 8 有 64 个 memset；batch 39–64 使用 129 个 two-shot pull 而非 one-shot push。Runtime 新增当前 rank memset 节点生产、图集合共享 catalog/registry 入口、图索引隔离的当前函数注册；batch 8 的 64 个 memset 有依据四 rank 相同 VMM 相对偏移构造的当前 arena CPU 适配器，尚未纳入真实多图 catalog。46 项相关 CPU 测试通过。**这些是接口与 CPU 实现，尚不是新增图的 native 构建或模型验证。**

20:27 的补充代表 rank 0 完整 SAVE 已启用 SGLang/copy 调用采集；四 rank 受控 308 请求、18,100 token 与同版本参考一致，batch 2/8/39/64 四图结构哈希匹配原同通信 64 图。严格映射现覆盖四图全部节点：batch 2/8 的新增 64 个节点分别为 copy kernel/memset；batch 39/64 的 129 个通信节点为 pull；batch 64 首层 attention 另有 3 个单独的 `arange/fill/pow` 初始化节点。图事件由 graph owner 提供。batch 2/8 的 390 个非算子节点已生成无代表 rank 地址的来源配方；batch 2 的 577 次算子调用覆盖 769 个节点，1,474 个图内视图通过共享 VMM 范围 CPU 检查。batch 2/8 all-gather ABI 比 Graph 63 多一个 int32 参数位。以上只验证代表 rank 调用归属和 CPU 配方，**没有新增 native 图或模型输出**。

batch 2 当前算子 lowering 已接入图索引/769 节点契约，隔离四 rank GPU probe 已暂存。首次 claim 在模型启动前因 runner 写入旧 fork 哈希被预检拒绝，核对当前合格哈希后已修正；第二次 SSH 在提交前断开，未进入模型。两次 claim 均已释放；12:55 UTC 调度器确认本任务无活跃分配，GPU 4–7 无本任务进程。当时查询的下一窗口已过期，以本文件顶部 12 月 2 日预约为准。当前仍只在 Graph 63 构建并验证真实 native 图；batch 2/8/39/64 和全部 64 图的独立重建、模型输出与净收益均未完成。下次先验 batch 2 四 rank 当前算子 769 节点，再补 shape 专属 attention/tail/output 与全图；pull 还需真实 peer table 注册和 104B 参数包。不要把代表 SAVE 输出记作目标 rank 重建。

## 12 月 1 日 Graph 63 吞吐归因补充实验

[同二进制、同 serving bridge 的三组对照](../experiments/2026-12-01-graph63-sharedpath-throughput.md)已通过四 rank 固定 32-token 输出。当前模板图 Custom AllReduce push 为 116.665 token/s、CUDA event replay 7.293 ms；同 `ops.so` 的普通 capture 使用 Torch symmetric memory、每图多 258 个 10 KiB memcpy，为 102.659 token/s、8.171 ms。把完整 capture 改为相同 Custom AllReduce push 后，其 graph 63 的 1,095 节点、1,094 边和逐节点 kernel 符号与代表模板一致，服务为 **116.216 token/s、7.297 ms**，与当前图基本持平。**此前 13.67% 稳态差异主要是通信实现选择，不能归给跨 rank 模板重建。**它可作为 Framework + Runtime 恢复 Custom AllReduce 的固定配置收益，但不能重复记账。当前图与同通信 64-bucket 完整 capture 启动分别约 52.0 与 47.0 s，仍无净启动收益。实验 claims 已释放、四卡无进程；用户预约保留。服务器临时入口文件已按 hash 恢复。

## 12 月 1 日跳过重复全图检查对照

[隔离 disposable worker 对照](../experiments/2026-12-01-graph63-unchecked-startup.md)仅将 `ValidatedCurrentV2Sections.require_live()` 改为 opt-in 空操作，原模型和 Foundry `ops.so` 不变。Qwen3-32B BF16 TP4、graph 63、固定 batch 1 启动至 ready 从 132.061 降到 **53.029 s**，并行 probe 从 99.580 降到 **20.339 s**；原 46.9–47.6 s 的 `build_current_v2_graph()` 调用缩至约 **0.009 s**，确认其主要消耗是重复的 Python 全图检查。四 rank 哨兵、eager logits 最大误差 0、完整 capture 0 和真实请求均通过，三次 32-token 输出与基线相同，固定负载中位 116.617 token/s，和跳检前 116.681 接近。此开关不具备资源换代保护，只是一次隔离实验；当前启动仍比不同覆盖配置的完整 capture 基线 36.023 s 慢约 17.006 s。下一步针对 section 生产剩余约 7.7 s 和注册约 11 s 找可保留正确性的低成本实现，不再把 native 建图误当主瓶颈。本次 claim 已释放，用户预约仍有效。

## 12 月 1 日 Graph 63 启动耗时定位

[同机四 rank 阶段计时](../experiments/2026-12-01-graph63-startup-breakdown.md)已完成，固定配置启动至 ready 为 132.061 s，对照完整 capture SAVE 为 36.023 s。当前图 probe 的并行墙钟为 99.580 s；四 rank 均各耗约 99.5 s，基本并行。每 rank 主要窗口是 section 生产 15.5–16.1 s、显式 section 检查/序列化 7.8–8.1 s、`build_current_v2_graph()` 整体调用 46.9–47.6 s、哨兵 replay 7.8–9.0 s、bridge 发布 7.8–7.9 s。源码显示整体 build 调用内触发六次完整 `require_live()`；重复校验是主要嫌疑，**纯 CUDA 建图耗时尚未分离**。eager 对照仅约 0.125 s。四 rank 输出哨兵、eager logits、完整 capture 计数与真实请求均通过，固定负载中位 116.681 token/s；本次只新增计时点，不改变原有收益边界。下一步先合并冗余全图检查并保留有效性门禁，再实测启动与输出；若仍有大额耗时，补 C++ 内部计时。实验 claim 已释放，用户预约未释放。

## 12 月 1 日固定 graph 63 验收

[输出哨兵、真实 batch 1 请求和同机对照](../experiments/2026-12-01-graph63-serving-window.md)已在 h20 GPU 4–7 验证。四 rank 的受控输出槽在 replay 前全 NaN、之后全 finite，与 eager logits 最大绝对误差 0，完整 decode capture 计数 0；四 rank 都记录真实请求 native replay。固定 Qwen3-32B BF16 TP4、graph 63、单并发 32-token greedy prompt 下，三次请求与完整 capture 基线的 token ID 序列完全一致。逐 token 全量扫描 1,095 节点的旧 replay 中位吞吐仅 0.1297 token/s；一次全量校验加轻量 Framework owner 门禁的新隔离二进制为 116.349 token/s，batch 1 完整 capture 基线为 102.354 token/s，**该固定负载稳态服务边界高 13.67%**。启动至 `/health` 分别为 131.05 s 与 36.02 s，候选目前没有启动收益，且两者 graph 覆盖范围不同。快路径限无结构性 mutation 的 disposable worker，通用 serving owner pin 和写入门禁仍缺。原始数据与所有失败日志在实验结果目录（本地材料，未纳入 Git：`experiments/results/h20-2026-12-01-graph63-serving-window`）；最终 claim 已释放，后续未使用预约已取消，监控四卡无本任务进程。

[当前函数注册、全图生产与模型输出实验](../experiments/2026-12-01-graph63-current-native.md)已在 h20 隔离构建的 Qwen3-32B BF16 TP4、batch 1 graph 63 通过：四 rank 各自准备当前 plan/activation/函数/通信，注册 965 个当前 compute handle 和 129 个当前 push，生成 1,095 节点/1,094 kernel v2 sections，native 单图 build/replay。固定 token 1 的 `[1,151936]` logits 与同 rank 随后执行的 eager 全模型输出逐元素一致，四 rank 最大绝对误差均为 0；完整 decode capture 计数均为 0。运行 archive 只有五份 `warmup_state.json`，无目标 rank 完整节点文件；目标 rank 读取尚未做系统调用追踪。成功 原始回执（本地材料，未纳入 Git：`experiments/results/h20-2026-12-01-graph63-current-native/summary.json`） 已取回；GPU 4–7 claim 释放，未使用的 GPU 0–3 预约取消。

这是**此前固定图、无请求 disposable worker 的受控输出验证**。该早期运行未设 logits 哨兵、未接真实请求，125.07 秒诊断启动值没有同边界对照；结果不能归给后来新增的 serving 代码。上方新实验已补哨兵、固定 batch 1 请求与同机稳态对照，但仍未验独立 KV 重置、更多 batch、结构性 serving mutation、完整通信生命周期、64 shape、含 pull 的图或目标 rank 完整归档读取的 syscall 追踪。跨 rank 模板仍只是 Framework + Runtime co-design 的一条路径。下文 11 月 30 日的未完成描述保留为历史 checkpoint，不覆盖本节最新结果。

## 当前授权和版本

- 当前参数生成接续：[graph 63 当前 rank 参数生成器](../experiments/2026-11-30-graph63-current-parameter-generator.md)已实现受限 CPU 接缝：embedding、all-gather、softcap 指针槽，以及固定 FlashInfer 0.7.4 的 RMSNorm/fused RMSNorm 完整 ABI。固定 FA2 paged-prefill 384B 参数包经 h20 host-only nvcc 检查；[代表 rank 当前 plan 同次图对照](../experiments/2026-11-30-graph63-missing-call-recipes.md)显示 64/64 节点语义字段匹配，byte-exact 0/64，仅 3 个 C++ 填充字节不同。四 rank 合格 VMM 布局字节相同，[193 次 norm/attention 代表 rank activation 偏移](../../experiments/results/h20-2026-11-30-graph63-norm-forward/activation-views.json)与同次图 ABI 对照通过。新增首次 plan/当前 KV、workspace、alibi 到 attention 包的 owner 适配器；复核合格 Foundry v2 后修正 sparse VMM 映射不会推进 cursor 的错误假设，显式推进并读回。**最新 h20 同源 overlay TP4 无完整 decode capture 启动：四 rank 均完成精确 VMM 起点/终点、当前首次 plan/alibi 和各 64 个 384B 包，capture 计数 0；见[原始回执及边界](../experiments/2026-11-30-graph63-live-owner-probe.md)。** 后续新增 attention 包 → 内存 v2 参数 section 的当前函数/ABI gated 分支，仅 17 项相关 CPU 测试通过，不能倒推到此前 GPU 结果。目标 rank 完整归档读取尚未 syscall 追踪；native 全图节点、受控模型输出与净收益仍无验证。push/event 沿用专属 provider。

- 最新 graph 63 缺口节点工作：[代表调用采集与来源配方](../experiments/2026-11-30-graph63-missing-call-recipes.md)已取得**代表 rank 现场** `node_id → call_id`：第一次 TP4 SAVE 的静态结构和受控输出通过，但 `forward_cuda` 因 SGLang 缓存绑定方法漏掉 129 个 norm kernel；根据源码改挂 `RMSNorm.forward` 后第二次受控 SAVE 和严格新旧图合并通过，390/390 个缺口节点唯一归属，现场配方在[本地原始证据](../../experiments/results/h20-2026-11-30-graph63-norm-forward/semantic-recipes.json)。两次 GPU 4–7 预约/claim 已分别取消、释放，15:08 UTC 监控四卡无进程。**这只验证代表 rank 的语义映射；目标 rank 当前参数、完整无 capture 重构和收益未验证。**

- 协作方式：用户决定停止多 Agent，改为定期新建单会话接续。旧 Custom Agent 配置、流程、模板和配置验收材料封存于本地 `archives/multi-agent-team-2026-11-30.zip`；历史技术任务报告保留。后续不启动子 Agent，除非用户明确改变决定；接手以[项目定位](project.md)和本文为准，不另写交接说明。
- 最新用户指令：继续推进各 rank 独立重构图；需要 GPU 实验时可直接使用 gpu-scheduler 查询、预约并执行，不再等待额外授权。此前的 GPU 4–7 预约已取消，不能沿用。[本轮实现记录](../experiments/2026-11-30-explicit-rank-preparation-implementation.md)：本地固定 fork 的 opt-in workspace 首用零化、首次 plan 显式调用与 push finalize 回执接线；Ember 新增一次性准备租约、当前 CUDA module provider 和 push 资源适配器，72 项相关 CPU 测试通过。**没有**正常 startup 的首次 plan 自动调用、Foundry 当前函数 registrar、完整 native builder 或实际模型结果；本次授权不改变这些证据边界。
- 工作分支：`feature/cross-rank-graph-template`。已有代码改动尚未提交；接手先检查实际 git 状态，禁止 reset/pull 覆盖工作文件。
- 主要证据：[11 月 30 日算子绑定 checkpoint](../experiments/2026-11-30-operator-binding-checkpoint.md)。其记录的最后 GPU 状态为 00:34:59 全部预约释放、GPU 0–3 无进程；这是历史状态，不代表当前可用性。

## 已有成果与证据边界

| 项目 | 状态 | 结论与限制 |
| --- | --- | --- |
| 单 GPU Ember 原型 | 已有模型验证 | Qwen3 Dense、分页 KV、batching、native/SAVE/LOAD；不是 TP4 原生框架 |
| SGLang TP2 push / TP4 pull Custom AllReduce 恢复 | 已验证 | 独立 LOAD、受控输出与固定配置性能证据；见 [TP2](../experiments/2026-11-29-h20-sglang-custom-push.md)、[TP4](../experiments/2026-11-29-h20-sglang-tp4-pull.md)，不能归为跨 rank 模板的新收益 |
| Runtime 直接消费共享结构和 rank 参数 | 已有模型验证 | 见 [直接模板实验](../experiments/2026-11-29-h20-direct-template-runtime.md)；不展开完整旧归档，但仍依赖部分捕获产物 |
| 六类算子的调用级资源绑定 | 已验证指定版本 | GEMM、clone、QK norm、RoPE、KV 写入、激活；Qwen3-32B BF16 TP4、64 种形状，每 rank 重建 47,168 节点；308 请求、18,100 输出 token、26 EOS 与参考一致 |
| 绑定器一次遍历优化 | 已编译，未 GPU 验证 | 当前工作区含新改动，不能套用上一行正确性和计时结果 |
| S0 来源清点与 S1 三个 provider/CPU 集成 | 本轮 CPU 验证通过，S1 全阶段部分完成 | 原始 summary/provenance/release 已取回；4×64 图精确清点完成。资源、函数、通信契约及 CPU 全组 gate 通过 86 项相关测试，独立审查 P2 已修复；真实模型 provider 与 Foundry 新生产/执行后端尚缺，见 [整合验收](tasks/2026-11-30-s0-s1-cpu-binding/integration-result.md) |
| S1 真实资源接缝切片 | 限定 CPU 实现与抽样取证通过独立审查 | 当前 tensor 外部租约、代表 `.cugraph` v2 严格结构读取、TP4 整组注册预检、同一当前 binary 的 SHA256/Foundry CRC64 身份；82 项相关标准库测试通过。Reviewer 的换代绕过 P2 已修复；性能风险仍待量测。真实 CUDA module/IPC、VMM/allocator/generator/output、Foundry 新 producer 和模型执行均未接通，见 [S1 契约](tasks/2026-11-30-s1-real-providers/s1-contract.md)与[审查](tasks/2026-11-30-s1-real-providers/reviewer-report.md) |
| 固定 graph 63 非代表 rank 免完整 capture | 固定 TP4 受控模型输出已验证 | 当前函数/参数构建 native 图并单次 replay，四 rank 与 eager logits 一致、完整 decode capture 计数 0；目录无目标完整节点档，文件读取未 syscall 追踪，正常 serving 未验 |
| 本轮绑定的实际模型净收益 | 未证明 | 既有每 rank 绑定约 15.1–15.3 秒和本次 125.07 秒诊断启动边界不同；不得求和当墙钟时间或宣称启动加速 |
| graph 63 push-only 全组 CPU gate | CPU 已验证并经独立审查 | 四 rank × 129 次 push、当前配方与回执的一次性预检/Ready；Reviewer 发现的两项 P1 已修复，22 项相关 CPU 测试通过。无 native/transport/GPU 证明，见 [集成验收](tasks/2026-11-30-s1-graph63-live-bridge/integration-result.md) |
| graph 63 当前 tensor 与 v2 section producer | 受限 CPU 已验证并经独立审查 | 显式已准备 owner/pin 的固定模型 tensor 来源；合成 kernel+event 11-section round-trip，真实 graph 63 缺逐节点 provider 时拒绝。Reviewer 三处问题已修复，28 项相关 CPU 测试通过。peer push、真实 pin、native/模型仍缺，见[验收](tasks/2026-11-30-s1-graph63-current-producer/integration-result.md) |
| 四 rank 当前 tensor → Runtime section 接缝 | rank 准备入口已实现，CPU 合成集成通过；真实模型未验证 | [准备入口](../../ember/graph63_rank_preparation.py)接起当前 tensor/output 物化、严格 v2 producer 与 owner 持有；同一合成公共图四 rank 各自绑定输入、权重、输出地址，换代/撤销或当前节点缺失后拒绝。该阶段 24 项相关测试通过；后续部分 provider 接线见下一行。没有缩小 graph 63 的完整节点缺口；见[记录](../experiments/2026-11-30-four-rank-current-parameters-cpu.md) |
| graph 63 显式准备扩展 | 本地代码已接入；72 项相关 CPU 测试通过，GPU 未验证 | 固定 fork opt-in 专属零化 workspace、first-plan 诊断调用、push post-barrier 回执；Ember 一次性 owner、当前 CUDA module 加载和 push 资源适配器。尚无正常 startup 自动调用、完整写前 gate、Foundry 当前函数 registrar、1,095 节点来源、native builder 或模型收益；见[本轮记录](../experiments/2026-11-30-explicit-rank-preparation-implementation.md) |
| 固定 fork graph 63 capture 前静态准备 | opt-in CPU 切片经独立审查 | 构造可在静态 buffers/FlashInfer graph state 后停于完整 capture 前，默认启动仍完整 capture；隔离 17 项 CPU 测试和 fork diff 检查通过。正常启动接线、warmup、plan、真实 owner pin/GPU 未验证，见[验收](tasks/2026-11-30-s1-graph63-capture-free-prep/integration-result.md) |
| graph 63 push pack 接 v2 producer | 受限 CPU 已验证并经独立审查 | 80B 参数仅经当前四 rank gate 取得，独立 output spec 有一致性门禁；push symbol 绕 gate 已修复，39 项相关 CPU 测试通过。真实 129 节点语义映射、native/模型未完成，见[验收](tasks/2026-11-30-s1-graph63-push-producer/integration-result.md) |
| graph 63 正常 startup 静态入口 | opt-in CPU 接线经独立审查；GPU 未验证 | 固定 fork 显式开关下先 eager warmup 再静态构造，普通 decode 走 eager；默认仍完整 capture。精确 1..64 bucket 门禁、逐 rank marker 与 decode `capture()` 入口计数经 10 项 CPU 测试；真实 forward/plan/workspace、模型输出仍未知，见[审查](tasks/2026-11-30-s1-graph63-startup-smoke-entry/reviewer-report.md) |

六类绑定历史原始 summary、Runtime provenance 和 claim-release 已在本轮 S0 成功取回，见 [S0 证据](tasks/2026-11-30-s0-s1-cpu-binding/s0-evidence.md)。此前 checkpoint 中“未取回”保留为历史记录；本次取证不等于重跑模型或独立重新比对全部 token。已验证与待验证适配器必须继续区分。

## 下一步及停止条件

本轮[复盘](retrospective-2026-11-30.md)已按用户纠正回到项目目标：先盘点“兼容性约束 → 被舍弃的优化 → 已有损失/恢复证据 → 可测收益”，比较候选 co-design 切片，再选下一项有界工作。跨 rank Graph Template 的 M1/M2 仍是该路径的验收条件，**不自动成为整个项目的下一步**。尚无新的 GPU/模型结果；以下 graph 63 接续记录保留原版本语境，不代表当前优先级。

最新接续：[S1 真实资源任务](tasks/2026-11-30-s1-real-providers/task.md)。优先三个契约已有 CPU 基础，并新增当前 tensor、单代表图结构及整组通信切片；Foundry 当前 binary hash 已核实为 CRC64/XZ，须由实际当前 module bytes 与符号/ABI 校验，不可截断 SHA256。每 rank 64 图中有 55 个 member JSON 省略依赖边，而 `.cugraph` v2 保留完整 DAG/PDL；[二进制审计](../../experiments/results/h20-2026-11-30-s0-binding-evidence/binary-topology-inventory.json)显示每 rank 共 72,067 条边。新 reader 在 h20 只读 CPU 解析代表 rank 的 graph 0/25/26/63 成功，详见抽样证据（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/representative-parser-real-samples.json`）；torch 2.14.1+cu130 的 CPU storage API smoke（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/torch-storage-api-cpu-smoke.json`） 成功。这些不证明完整模型绑定或 CUDA 正确。清点新增 arange/fill/pow 各 1 节点；all-gather 为每 rank 两个归档内核 identity，不能仅沿旧家族列表扩展。

2026-11-30 后续只读源码审计已形成[全模型绑定分阶段方案](tasks/2026-11-30-full-model-binding-plan/plan.md)。新增确认的边界：候选生产仍读取四 rank 完整归档并复制辅助文件，局部参数替换保留输出元数据和二进制身份；通信注册仍依赖 capture observation。绑定器的 `full_model_capture_calls=0` 是固定统计值，不是独立 capture 观测。上述发现不否定既有指定版本输出验证，但不能将其升级为完整免 capture 证明。

此前路线规定先收敛全链路来源清单、资源物化/当前函数/通信注册契约，再补完整绑定与非 kernel 元数据；之后先证明一个非代表 rank 的少量代表 shape，再覆盖所有目标 rank、64 shape 和生命周期，最后评价净收益。路线梳理时未实现新路径；最新 CPU 进展以上方 S0/S1 验收为准。下列保留实验接续注意事项。

1. 当前可做的 CPU 工作：复核未覆盖算子的资源契约、设计测试、取证计划；不以整理文档代替后续模型验收。
2. 固定 graph 63 静态接缝 smoke 的原 4–7 号两小时预约已按用户暂停取消，未启动模型。恢复后需重新调度、核现场有效期/占用和来源门禁，再运行已审查的最小序列；原 TP4 一次遍历脚本固定 0–3，不能混作该 smoke 的结果。
3. 正确性通过后，只比较绑定阶段与实际端到端成本；以同机并行墙钟评估。若无净收益，记录负结果，判断是否仍有明确架构价值，停止无依据的微调。
4. 面向完整依赖闭环，安排 RMSNorm / fused-add、attention / merge、AllReduce、embedding、all-gather、softcap 和事件元数据的绑定设计。rank 不同二进制、attention plan、通信 workspace 的生命周期是重点，不可复制 rank 0 地址或内核身份冒充恢复。
5. 最终实验必须证明至少一个非代表 rank 既不做完整模型 capture，也不读其完整节点归档，并通过完整输出验收。之后再评估可复用性和性能范围。

本轮独立审查已指出当前 tensor guarded catalog 的每次 resolve 会重查全部资源，按资源数 × 查询数增长；此外根 storage 重叠检查为二次复杂度。尚未做真实模型计时，属于待处理性能风险，不能把新增 CPU 切片称为净收益。下一步需有当前 owner pin/epoch 契约、单图 rank-local ABI/布局完整 provider、原生组注册与新 Foundry producer 后，再做 GPU 正确性和同机成本比较。

[graph 63 单 bucket 覆盖审计](tasks/2026-11-30-s1-graph63-coverage/coverage.md)已由 Framework/Runtime/Integration 完成并经[独立复核](tasks/2026-11-30-s1-graph63-coverage/reviewer-report.md)：代表图 1,095 节点、1,094 边（834 PDL），旧 trace 仅为 705 节点提供语义线索，390 节点未覆盖；**全部 1,095 节点仍无目标 rank 完整当前绑定**。本图为 129 个 push、零 pull，故新 `GroupRegistration`（pull-only）不适用；本地 push packing 有 CPU 契约，当前 communicator workspace/epoch 与跨 rank Ready 尚未接入。权重 385 名、64 对 KV 旧偏移、attention plan/activation/VMM/output/generator 均只完成离线清点或候选入口定位，不能当已物化。h20 合格 operator build 的同目录 header 为 v2，so SHA256 与 S0 provenance 一致；本地 Foundry v3 only 不作为首候选 reader。下一门槛是 graph 63 的逐节点当前 provider/ABI 和 push-only 组协调，再到 graph 25 pull；无新增模型或性能结论。

2026-11-30 接续：上述“push-only 组协调未接入”现在已推进到 [CPU 描述 gate](tasks/2026-11-30-s1-graph63-live-bridge/integration-result.md)及 [producer 当前 pack 接线](tasks/2026-11-30-s1-graph63-push-producer/integration-result.md)；真实 communicator workspace/epoch 观测、跨进程协调和 CUDA 图 Ready 仍未接。历史记录：当时的新 Custom Agent 实例按用户更新的 TOML 运行，旧实例已停止复用；当前机制已由 ADR-008 封存。[ADR-006](decisions.md)选定合格 h20 v2 严格单图内存入口；[受限 CPU producer](tasks/2026-11-30-s1-graph63-current-producer/integration-result.md)现已实现合成 11-section round-trip，但 graph 63 因其余 966 节点等当前 provider 缺失仍拒绝。[固定 fork opt-in 静态准备](tasks/2026-11-30-s1-graph63-capture-free-prep/integration-result.md)与[正常 startup 接线](tasks/2026-11-30-s1-graph63-startup-smoke-entry/reviewer-report.md)经 CPU 审查；默认仍完整 capture，尚不能宣称非代表 rank 的全模型免 capture 或绑定。`EagerRunner` 先执行 warmup，但真实 forward、通信回执与 FlashInfer fast plan仍需 GPU 验证。合格 v2 实际源码取回核哈希，旧本地 direct-template 源缺 direct reader patch，不可混用。h20 原固定 fork 的六个 dirty 文件经只读核对仅有 CRLF 差异；已在新隔离 clone 应用 hash 锁定的三文件 opt-in 补丁，原工作树未覆盖。原 Python 环境自带 Foundry so 为旧 hash，smoke 必须显式导入合格 v2 构建。原 GPU 4–7 预约已按用户暂停取消，未运行模型；恢复时重新预约。

实验需满足 [可行性评估](../strategy/cross-rank-graph-template-feasibility.md) 的收益/架构门槛。连续无新证据的失败按 AGENTS.md 停止该路径，由当前会话重新分解问题；只有确需用户提供权限、资源或方向决策才停下来求助。

本轮接续的两个 P1 合同已完成只读交叉审查，仍是**设计**：[合格 v2 内存单图入口](tasks/2026-11-30-s1-v2-native-entry/reviewer-report.md)须有无路径 Python 调用、完整 section/逐节点 hash、同线程 TLS VMM 与 current device/context/非空 pool、安全函数查询、延后 generator、event/output owner；[真实 owner pin](tasks/2026-11-30-s1-graph63-owner-pin/reviewer-report.md)须有 TP 全组写前一致决议、checkpoint callback 调用时门禁、实际 replay stream/drain 与 output 最后引用。已写入 [ADR-006/007](decisions.md)，未实现或 GPU 验证。graph 63 的 129 个 push 无需 pull 式 graph-input peer 行；仍需当前 symmetric push workspace/epoch/peer slab 回执。FlashInfer [0.7.4 来源研究](tasks/2026-11-30-s1-flashinfer-plan-provider/researcher-report.md)支持在实际 CUDA Graph capture 外先做首次 `plan()`，但静态路径缺输入播种、真实计划及 stream 完成回执；安装 `decode.py` SHA 已核，设备可行性未测。受限 C++ host 预检与 Framework 首次 plan 接缝合同正并行推进；不把这些 CPU/设计工作当模型收益。

最新 CPU 接续：[v2 host preflight](tasks/2026-11-30-s1-v2-host-preflight/runtime-report.md)已实现无路径的 11-section 内存/逐节点 hash 边界工厂；首审复现的 TOCTOU P1、symbol 起点和重复边 P2 已修复。随后[私有 validated handle](tasks/2026-11-30-s1-v2-opaque-handle/reviewer-report.md)收起公开可变 `.file`；11 项 MinGW CPU 测试与独立审查通过。仅是 host 格式子层，当前 module/结构/ABI/native Ready 均未验。[首次 FlashInfer plan 的 Framework 合同](tasks/2026-11-30-s1-first-plan-framework-contract/framework-report.md)已定位输入播种、graph stream、真实首次 plan 与 event/owner 回执；[独立审查](tasks/2026-11-30-s1-first-plan-framework-contract/reviewer-report.md)发现异常污染全局 indptr、replan/event 顺序两项 P1 与 workspace 首次零化、outer context 退出注册两项 P2。本地隔离[CPU 候选](tasks/2026-11-30-s1-first-plan-cpu-provider/framework-report.md)修复了首审复现的懒 manager 换代漏检与 context 退出异常未 poison 两项 P1，13 项 CPU 测试与[独立复核](tasks/2026-11-30-s1-first-plan-cpu-provider/reviewer-report.md)通过；真实 owner/零化/普通 serving 停用仍缺，已冻结 GPU smoke 不包含该候选。候选任务的 SSH 请求被 auto-review 以任务禁止 SSH/GPU 为由拒绝，现只用本地已取回源码，不重试服务器写入或将候选计入 GPU 已验证结果。

[合格 v2 当前函数合同](tasks/2026-11-30-s1-v2-safe-function-contract/reviewer-report.md)已由 Runtime 只读审计并经 Reviewer 复核：普通 driver load 不填旧 hash→handles 表，归档 loader 才写该表，旧查询缺项直接 `abort()`。下一 native 实现须从当前 bytes/handle 建独立 registrar 与强 module lease，全图 checked 预解析后替换严格 prepare/prewarm 的旧查询；未找到 unload 代码不证明 driver handle 永不失效。当前无 registrar/checked hook 或真实函数覆盖率，用户暂停期间不继续实施。

最新 [Framework owner/零化来源审计](tasks/2026-11-30-s1-first-plan-owner-zero-contract/framework-report.md)尚待独立复核：`Scheduler` 构造完成到发送 init info 前是源码可定位的无事件循环请求接入窗口，但不能推断异步 GPU/共享 workspace 排他。FlashInfer 的 shared `torch.empty` float workspace 必须在 backend 取得 buffer 后、任何 wrapper/eager warmup 前建立首用零化及同 storage/stream 完成回执；在 warmup 后清零不能补证首次使用，还可能干扰共享消费者。一次性 owner manager、同步换代复查与失败后 worker 停用仍未接线。本轮无 GPU/模型结果，按用户指令暂停。

## 交接维护

任务状态和历史报告放在 [任务索引](tasks/README.md)。新会话完成工作时更新本文件，标注证据版本和未验证内容；历史实验记录原样保留。不得把任务摘要中的“计划”自动升级为已实现能力。
