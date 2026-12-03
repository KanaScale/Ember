# 启动 overlap：来源进程与当前操作数准备

## 结论（2026-12-03 12:32 收尾）

完成两阶段当前资源准备、静态调用编译前移、CPU来源子进程三种机制，并用来源进程单独开启作消融。**本轮优先保留更简单的来源子进程方案：两组同期early控制为62.348/61.097s，source-only为59.250/58.168s，分别减少3.098/2.929s；中位数61.723→58.709s，减少3.013s（4.88%）。** 这两组观测支持继续使用该可选路径；没有证明跨时段稳定节省3秒，也没有得到它与capture的同期成组比较。不能将4.88%与前轮相对capture的2.46%相加。

完整操作数预取首次两轮约45.2s，但后三轮分别69.073/63.728/64.740s，未取得可重复的额外端到端收益，不推荐开启；两个线程候选也不推荐。全部候选保留为显式opt-in与消融证据，默认路径不变。此次没有继续扩大并发、去掉资源校验或重复挑选低值。

三个修正候选与source-only均完成四rank各64图/72,131节点、完整模型capture=0、逐图logits最大误差0、六边界切换及308请求/18,100 token/26 EOS验收；26项相关CPU检查通过。吞吐仍约124–125 token/s，本轮不声称稳态性能收益。

来源子进程用独立解释器准备与当前地址无关的图结构和调用描述，与Framework权重初始化/加载重叠。当前rank在原进程持有并绑定权重、VMM、函数、attention与通信资源。最终source-only不需要启用操作数loader hook。比把更多Python绑定工作塞入同一解释器后台线程更值得保留，但GIL争用只是设计动机，未单独证明为全部净收益来源。

## 全部净性能结果

所有值为同机Popen→health秒数、50ms轮询，GPU4–7，固定Qwen3-32B BF16 TP4、全部64图、共同Custom AllReduce/服务入口/Runtime；每轮服务输出均与参考一致。以下保留慢轮次；不同时间段的绝对值不混合计算优化百分比。

| 候选 | early轮次 | operand轮次 | capture轮次 |
| --- | --- | --- | --- |
| 两阶段线程 | 50.537 / 46.336 | 46.333 / 47.323 | 47.667 / 47.205 |
| 编译前移线程 | 50.769 / 45.868 | 46.623 / 46.544 / 46.553 | 47.331 / 47.057 |
| 来源进程+操作数 | 50.223 / 46.019 / 64.855 / 62.348 / 61.097 | 45.318 / 45.134 / 69.073 / 63.728 / 64.740 | 47.032 / 50.834 / 60.097 |

| 同期消融组 | early | 仅来源进程 | 来源进程+操作数 |
| --- | ---: | ---: | ---: |
| 1 | 62.348 | 59.250 | 63.728 |
| 2 | 61.097 | 58.168 | 64.740 |

本轮后半段所有模式的启动普遍变慢，原因未定位；后两组消融保留固定执行顺序early→source-only→operand，不能排除时间漂移与顺序效应。前两组约45秒的候选不能作为最终稳定基线。source-only的3秒是两组同期观测收益，暂不作为通用默认性能承诺。更大收益需要减少或重构真正串行的当前lowering/参数生产成本，而非继续凭线程前移量推断总收益。

## 证据与清理

本地`experiments/results/h20-2026-12-03-startup-operand-overlap/analysis-summary.json`包含全部轮次、吞吐、分阶段计时及正确性；同目录完整包`startup-operand-overlap-evidence-20261203.tar.gz`为9,456,383字节，SHA256 `677b1faf674f257da0595cf72154bd6dc3268820a7cc236f91ac611e10a128a2`。归档1028文件逐项SHA核验，19份本地实测源码与最终冻结候选一致。失败与无收益候选均包含在包内；大型来源/模型不重复打包，沿用前轮合格资产。

SGLang固定commit `b8eab207d843333be3a5a6739678dd59fe47e89a`；performance ModelRunner hook SHA `211c2549cf91f500edd049b9bb706a04b22fc2374b31ee1cedaf44446a298d0c`；loader patch SHA `8020141a3a1c977c401fcf1fa20ae2fbf26bdbf946495a2a73c19068a126b12e`；Runtime SHA `804bff74b7f66c7f650fbea24009864744c62f0f6aebeb3563e39b0b5e69a2f8`；来源manifest SHA `92a1a3af17b70d3a7431ef8ddec5e6efe2bf0f66cc8d36cba59a85ae70a940c6`。每轮launcher/Framework manifest/源码hash随包保留；source-only与对照也使用同一patched loader，但不启用它的操作数hook。

北京时间12:32:40确认本任务CPU子进程/控制器已退出、GPU4–7监控新鲜且为空、无claim。本轮直接复用用户reserve `r_f4075578fd6041a788439fefecc12111`（12月3日11:00–14:00），未新增claim；此预约与12月4日09:00–12:00的`r_24811d712caf42da87955d2572da15d0`均保留。代码与必要文档仍在`codex/startup-source-overlap`未提交，未覆盖服务器原工作区。

## 假设与有界计划

基线为12月3日early来源准备候选（全64图已验证，净启动中位数46.147s），继续保留其纯来源预取。当前profile显示graph26 native建图约12ms，主要剩余工作是算子操作数/调用参数准备与参数打包；本轮不把小于1秒的native建图预算作为主要路径。

唯一主要变量：在固定DefaultModelLoader已分配模型存储、尚未填充权重数值的边界，启动当前操作数准备线程。第一阶段读取当前rank权重存储元数据与已认证的公共配方，验证shape/stride/extent、生成待物化的地址描述和调用参数树；不读权重数值、不执行CUDA kernel/capture、不分配GPU storage。当前VMM物化后，主线程核对映射范围及权重tensor/storage/address/shape未替换，再准入第二阶段。第二阶段绑定当前CUDA device、创建host tensor view，与主线程首次attention plan准备重叠；这些view通过固定adapter引用已物化的CUDA storage，不申请新storage。准备窗口禁止结构性mutation，权重加载可原地填充数值。

Framework提供存储稳定边界，Runtime消费者在资源就绪后准入并持有当前视图/捕获对象。CUDA kernel执行、capture、plan与通信仍在原线程，后台第二阶段只做设备选择及view构造所需的指针归属查询。最多提前当前64图，记录等待/生产时间；额外host tensor对象是内存代价。默认关闭，新loader hook显式开启。模型数值正确性与计时不能从CPU对象准备推断。

CPU验收：当前地址解析等价、未映射范围拒绝、storage替换拒绝、未准入不可消费、顺序与后台失败传播。GPU先四rank64图逐图logits、六边界和308请求参考验收，再做同Framework/Runtime/服务入口/Custom AllReduce的early与operand交错对照及capture参照。计时统一h20服务器Popen→health、50ms轮询；诊断profile不计收益。

停止条件：输出不一致立即停止；同一候选两次无净收益且无新信息则停止，不靠挑选慢控制组。GPU只用4–7，现有用户预约北京时间11:00–14:00可复用，所有作业结束清理进程，保留reserve。服务器独立候选，原工作区与前轮合格版本不覆盖。

## 版本与执行记录

分支`codex/startup-source-overlap`，基于main `8356120`，前轮与本轮改动均未提交。固定loader输入SHA `f5dd973d6d0d0d4d89f28cd933b72ee64f2df4c6adf7819a86a29fac8e008324`，Runtime保持`804bff74…`；新patch及实际运行源SHA写入独立manifest。

前置诊断：首次launcher遗漏PYTHONPATH，在导入runner时退出，未启动GPU；修正后`profile-early`完成同入口输出验收。该轮含cProfile，不用于净性能结论。graph26累计389,381次Python调用、0.206s（有profile开销），native建图0.012s；操作数resolve/view/invocation是本轮拟提前的工作。

首候选`operand-overlap-20261203/validate-operands`失败：在VMM物化前调用adapter的`at::from_blob`，CUDA指针归属查询拒绝未映射地址（`The specified pointer resides on host memory and is not registered with any CUDA device`）。保留失败目录；作业清理。新信息确立了“纯地址描述”和“tensor view物化”之间的真实依赖，没有重试原机制。

修正候选`operand-overlap-phased-20261203/validate-phased`已通过四rank64图、六边界和308请求参考验收。21项相关CPU测试通过。四rank操作数生产累计1.344/1.350/1.352/1.456s，显式等待约0.0006s；提前量约9.8s，不能直接等同端到端节省。现进行同一patched loader下early/operand/capture九轮交错测量。

两阶段候选性能停止点：early-1为50.537s（偏慢首轮），operand-1为46.333s、capture-1为47.667s、operand-2为47.323s、early-2为46.336s。operand没有比正常early控制组更快；rank0逐图operators由3.949降至2.926s，但该轮权重加载约5.85s，高于前轮约5.25s，说明部分成本可能转移到加载期。两次无明确净收益后停止序列控制进程，让当时已启动的capture-2正常完成/清理；不再跑第三次同候选。保留全部结果，不选择慢首轮early计算收益。

下一候选`operand-overlap-compiled-20261203`：将shape/extent/映射语义与调用参数树编译并入更早的来源准备窗口（ModelRunner构造开始、权重存储尚未分配）。权重分配后线程主要按当前storage容量检查、地址加offset、绑定调用树；VMM准入后再创建tensor view。假设减少与权重加载争用的CPU量，不能把它称为已证明性能收益。新增编译/动态路径等价、容量变化拒绝及嵌套调用树tensor身份检查；全部相关CPU检查通过，已开始新版本全图验收。

三阶段线程候选同样通过四rank64图/308请求。当前操作数生产降到约0.67–0.72s，但净性能仍未改善：early-1 50.769s（首轮偏慢），operand-1 46.623s、capture-1 47.331s、operand-2 46.544s、early-2 45.868s。两个operand轮次均未快于正常early控制组；停止第三轮，已启动的capture-2允许正常结束。将工作前移未自动消除Python线程与主线程争用，不能把局部operators下降当模型启动收益。

下一有界机制调整为`operand-overlap-process-20261203`：纯来源解析和静态调用编译交给每rank独立CPU子进程，用私有管道传回只含公共结构/配方的对象，不传当前权重地址、tensor、函数句柄、plan或通信资源。子进程移除CUDA hook预加载、隐藏GPU；当前资源绑定与view物化仍在原rank。假设独立解释器减少GIL争用，收益必须包含启动、pickle传输与父进程反序列化成本。先验证线程/进程源字节与结构等价、错误传播/退出回收，再重新做全图及交错净性能。若两轮无改善且无新信息，停止继续扩展该overlap方向。

停止三阶段线程序列时，capture-2已完成47.057s，operand-3已在执行；让该作业正常完成（46.553s）并清理，没有再启动后续轮次。12:10确认GPU4–7为空。SSH曾短暂断开，恢复后先核清理与预约再启动新候选。

进程版`validate-process`通过四rank全64图/308请求；26项相关CPU测试通过（含真实CPU子进程源等价、坏源异常及退出回收）。四rank来源生产累计2.29–2.33s、操作数准备约0.70s，消费等待分别约0.0008s/0.0006s。当前开始交错净性能；脚本在两次候选和三次early控制组后自动判定：若候选中位数未快至少0.25s，则停止第三次候选，不继续同假设重试。

进程版首三组出现大幅波动：early为50.223/46.019/64.855s，operand为45.318/45.134/69.073s，capture为47.032/50.834/60.097s。全部保留。early-3的rank0算子、plan/通信及remaining阶段均变慢；尚不能把异常归因于某一种机制或外部负载。此时直接使用中位数会夸大收益，不能宣称稳定节省约5秒。

补充实验限定为一次来源进程单独开启的全图正确性验收，再按early-4、process-only-1、operand-4、early-5、process-only-2、operand-5完成六轮交错测量。新消融变量仅为是否开启当前操作数预取；source-only保持现有当前参数绑定路径。目的为判断独立来源进程是否已经足够，以及前两次约45.2s的结果是否可重复。保留全部五次early/operand结果及三次capture，不通过删除慢轮次美化结果；完成后收尾，不自动扩展成无界重复跑分。

北京时间12:26:15的只读主机检查：可用内存约1.8TiB、无swap，CPU pressure avg10为0.20%，memory pressure为0；存在其他用户进程，但这些瞬时观察不能证明外部争用造成慢启动。early-4的权重加载约5.85–5.87s，rank0逐图operators/plan-and-communication/remaining分别5.243/3.021/7.036s；正常early-2分别3.963/0.705/4.721s。多个阶段共同变慢，不能仅归因于重建CPU绑定或仅归因于GIL。
