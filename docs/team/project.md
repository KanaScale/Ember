# 项目定位与架构

2026-12-18 [P71 后架构对照与收尾建议](../strategy/2026-12-18-architecture-after-p71.md)记录单机推理主链、模型与任务继承、服务接口和跨机扩展的边界。混合投机优化已暂停，成果保留。[P72–P73 接口](interfaces.md#模型能力声明与请求计量)统一模型声明、任务支持原因和 HTTP 请求计量。

2026-12-18 [P51–P54](../experiments/2026-12-18-scale.md) 共用现有递归调度、图归档和 KV 传输。混合模型在 SAVE 固定各 rank 分片，LOAD 按本地头数恢复。图文模板在请求时加载，视觉 token 和编码缓存分别计量。发布由副本之上的路由层管理，外部前缀 I/O 显式开启后交还调度器统一发布。默认路径不加载这些模块。

2026-12-18 [P60–P63](../experiments/2026-12-18-composition.md) 复用视觉准入、分块计划和 TP 通信。秩间只传必要元数据或本地未持有的特征。专家压缩诊断在空闲时按需加载。灰度绑定在解析请求之前，修复重建新代次。外部缓存的成本决策限显式预取。

## 源码导航

| 目录 | 职责 |
| --- | --- |
| [entrypoints](../../ember/entrypoints/) · [serving](../../ember/serving/) | 命令行与部署参数、HTTP 路由、兼容接口、流式输出、请求计量。 |
| [engine](../../ember/engine/) | 每副本一个 [DistributedEngine](../../ember/engine/coordinator.py)。[DataParallelEngine](../../ember/engine/dp_engine.py) 管理多副本、路由和发布。 |
| [distributed](../../ember/distributed/) | [WorkerGroup](../../ember/distributed/worker_group.py) 管理进程与握手。每个 rank 在 [WorkerRuntime](../../ember/distributed/worker_runtime.py) 中初始化、绑定、释放资源，由 [dispatch](../../ember/distributed/dispatch.py) 按序处理命令。 |
| [scheduling](../../ember/scheduling/) · [cache](../../ember/cache/) | 请求调度、token 传递、KV 页分配、前缀复用与显存驻留。 |
| [sampling](../../ember/sampling/) | 主机与设备采样、约束生成、投机解码与拒绝采样。 |
| [models](../../ember/models/) · [multimodal](../../ember/multimodal/) | 模型特性与分片、视觉编码进程与输入会话。 |
| [execution](../../ember/execution/) | 根据能力选择执行策略，绑定 [Prefill](../../ember/execution/prefill.py) 与 [Decode](../../ember/execution/decode.py) 计划。 |
| [graphs](../../ember/graphs/) · [resources](../../ember/resources/) · [bindings](../../ember/bindings/) | CUDA Graph 捕获、SAVE、LOAD 与重放，资源规划与绑定契约。 |
| [weights](../../ember/weights/) · [kernels](../../ember/kernels/) | 权重布局、打包与传输，随包分发的 CUDA 源文件。 |
| [diagnostics](../../ember/diagnostics/) · [legacy](../../ember/legacy/) | 按需加载的数值与资源检查、显式启用的旧单卡引擎。 |

包根仅保留包声明与 [模块入口](../../ember/__main__.py)。暂停的跨 rank 模板研究存放在本地 `experiments/research/`，下文相关源码链接指向迁移前版本。

[CLI](../../ember/entrypoints/cli.py) 根据 `--tp-size`、`--ep-size`、`--dp-size` 创建副本和工作组。TP 与 EP 共用 [worker](../../ember/distributed/worker.py)，模型层根据并行配置选择分片方式。仅显式指定 `--legacy-single-engine` 时进入旧单卡 [Engine](../../ember/legacy/engine.py)。[接口契约](interfaces.md) 列出了旧入口与新模块的对应关系。

[并行拓扑](../../ember/distributed/topology.py) 划分副本和工作组。[执行能力](../../ember/execution/capabilities.py) 把局部执行、KV 归属和通信约束提供给各计划。新优化应先检查其他并行度、分片方式和外层副本能否复用，按实际依赖选择，按受影响的配置验收。[执行计划](../../ember/execution/planning.py) 保存组内布局、通信与 EP 算子选择，LOAD 绑定到当前进程。[调度策略](../../ember/execution/policy.py) 由运行配置决定，支持在不改变捕获形状的前提下调整请求更替、合批与混合前向。见[接口契约](interfaces.md#并行执行计划)。

[启动计划](../../ember/execution/startup.py) 从归档选择初始化和离线对象，从进程配置绑定传输能力。[权重索引](../../ember/weights/weight_index.py) 把已验证的 checkpoint 切片描述传给[原生传输器](../../runtime/weight_transfer/transfer.cpp)。[契约与验收](interfaces.md#启动计划)说明当前已验证的组合。

## 功能扩展与启动成本

**新增模型只声明自身的计算特征、资源需求和能力约束，由框架自动继承适用的启动优化、调度、采样、缓存和持久化机制。** 适配器实现模型数学语义，框架按局部形状、数据归属、生命周期和后端能力统一选择。SAVE 持久化静态方案，LOAD 只绑定运行环境，按需导入已选模块。每次建设检查现有模型与新增模型的正反例，核对关闭时的导入、图桶和资源，记录实际选择和未继承原因。

2026-12-18 [P45 后架构对照与建设计划](../strategy/2026-12-18-architecture-after-p45.md)按部署入口、请求调度、资源归属和图恢复列出待补能力，建议从已有模型的组合验证开始。

2026-12-17 [架构差距与 P36 起建设计划](../strategy/2026-12-17-architecture-gaps.md)按任务、层状态、服务和并行能力区分已有实现与待补路径。P34 性能优化暂停，详见[当前状态](status.md)。

2026-12-16 起，功能建设以当前部署实际使用的能力决定启动工作量。依次验证依赖隔离、已有 MoE、LoRA、量化、多模态，再扩展模型与服务能力。

1. **未启用的能力以零额外成本为目标。** 公共入口只保留轻量配置与选择逻辑。按角色和阶段加载实现，不全局扫描模型、枚举量化后端或预热可选算子。关闭时不为该能力预留设备内存、工作区、图桶或逐层判断。检查间接导入，避免通过共享工具拉入整套后端。
2. **SAVE 规划，LOAD 绑定。** 在现有 GroupPlan、StartupPlan 和资源 Schema 中表达模型结构、局部权重布局、算子、通信、资源生命周期与图依赖。可离线完成的分析和适配器准备前移。改变执行形状、地址合同或内核选择的能力进入归档身份。有兼容布局的动态数据可单独绑定，发布 Ready 或接收下一批请求前保证所有使用方就绪。
3. **依赖止于所需接口。** LoRA 面向投影与分片，MoE 面向路由和本地专家，量化按算子与存储布局选择，多模态分开编码器与语言执行。共享能力按实际局部形状和所有权复用。沿用现有模型、调度、持久化与报告路径，避免引入第二套全局注册或执行系统。
4. **同时验证关闭和启用。** 固定 Qwen3-32B BF16 TP4 跟踪功能增长对原路径的影响，记录各角色导入、最慢 rank、首条正确输出、请求显存、稳态吞吐和并发。再用实际启用该功能的一组代表配置验证正确性、资源、恢复和性能。区分新进程和常驻，计入首次使用成本，检查是否把启动开销推迟到了请求期。遵循 [项目实验约定](../../AGENTS.md)，无 GPU 时只报告 CPU 证据并标记待验收。

## 实现进展

2026-12-18 [P46–P50](../experiments/2026-12-18-continuous.md) 将混合任务的模型和参数检查前移至部署准备。MTP 按请求分配可回滚状态，SAVE 固定槽位、验证宽度与预填充形状，LOAD 按兼容记录恢复。未启用时不分配草稿资源。专家诊断在空闲时按需装载，常规组保留连续切分。

2026-12-18 [P42–P45](../experiments/2026-12-18-extensions.md) 按依赖边界接入流式观测、逐行 INT8 专家、LoRA 版本发布和投机采样。转换期确定专家布局，部署时保留适配器备用槽。Qwen3.5 由 SAVE 绑定 MTP 权重、独立 KV、可回滚状态及验证图，LOAD 按归档恢复。未选择这些能力时沿用已有图和加载路径。

2026-12-17 [P36、P38 与 P41](../experiments/2026-12-17-hybrid-vision.md) 在同窗口 GPU 对照中验证物理回收。Qwen3.5 的解码批宽和文本预填充块长由 SAVE 选择，LOAD 沿用旧图或绑定新图。动态视觉按需加载，同一批内按请求维护图像身份与位置偏移。

2026-12-17 [P38–P40](../experiments/2026-12-17-text-tasks.md) 按任务激活混合文本生成、向量、重排。三条路径通过同一 GraphManager 和初始化恢复协议。混合模型在固定图上更新请求状态，池化模型复用 Dense 层，只保留预填充图及结果所需投影。普通生成按原路径启动。

2026-12-17 [P36–P38](../experiments/2026-12-17-window-state.md) 将逻辑页、局部层物理驻留和请求递归状态分开。全局注意力继续用分页 KV，滑窗按层组独立回收，线性注意力只为活跃请求和有界检查点分配固定槽。混合文本骨干复用现有调度与分页存储，已验证 CPU 原型。

2026-12-17 [P31–P35](../experiments/2026-12-17-kv-service.md) 将 KV 布局和页所有权分开。本机主机缓存和分离部署使用同一传输接口。多副本复用一份兼容的 TP 归档，路由、扩缩容与故障恢复由协调进程按需启用。

2026-12-17 [P29–P30](../experiments/2026-12-17-elastic-mla.md) 将潜向量与旋转键接入现有页引用和 CUDA 虚拟内存管理。两段按不同宽度映射，按同一组逻辑页提交和回收。物理上限可在 LOAD 或空闲时调整，图与地址不变。

2026-12-17 [P26–P28](../experiments/2026-12-17-portable-startup.md) 把静态能力和进程选择分开。协调进程只读取适配器声明，SAVE 按实际布局和调度预算生成归档。LOAD 继承归档并绑定本机传输后端。串行预填充图和解码图共用 Foundry 恢复、资源固定和输出借用机制。

2026-12-17 [P23–P25](../experiments/2026-12-17-mla.md) 接通首个真实 MLA 模型 MiniCPM3。TP 共享潜向量和旋转键的逻辑页号，独立拥有各 rank 的物理存储。解码图、图外预填充和热启动共用 Worker 模型与归档契约。可选融合把位置编码移到每步，SAVE 预编译写入和选词内核。

2026-12-17 [P20–P22](../experiments/2026-12-17-precision-plan.md) 将权重、激活与 KV 的精度分开选择。按每层的注意力范围复用分页表和浮点工作区，各组独立规划整数工作区。MLA 直接缓存压缩向量和旋转键，按相同物理页编号调度。

2026-12-17 [P17–P19](../experiments/2026-12-17-scored-decode.md)将词表分数存储纳入可选 SAVE 资源合同，贪心与定制输出共享解码图。约束匹配保留在控制端，筛选和采样由 rank 0 执行。批量投机在已分配的私有页范围内复用目标模型预填充验证。

2026-12-17 [P16](../experiments/2026-12-17-lora-scale.md)将高秩 LoRA 按投影组织为固定矩阵，纯文本和适配器图共用输入、KV 和工作区。在线管理复用调度队列，按别名保护在途请求和回收前缀。

2026-12-17 [P15](../experiments/2026-12-17-lora-graph.md)把 LoRA 投影布局写入 SAVE。LOAD 绑定各 rank 的因子，贪心解码随原有输入包传递行槽位，所有适配器共用同一组图和设备接力。普通归档维持原来的资源布局。

2026-12-17 [P12–P14](../experiments/2026-12-17-service-extensions.md)让设备采样复用已有 TP 通信空间。限额按副本计入排队和执行请求，按请求 LoRA 在绑定时载入因子。普通部署按需导入，基础权重和归档沿用原路径。

2026-12-17 [P10–P11](../experiments/2026-12-17-request-control.md)将请求取消和超时交给调度线程，HTTP 和 DP 只向持有请求的副本提交操作。混批按实际输出行区分分数需求，复用已绑定的词表候选算子，普通 LOAD 和贪心图沿用原有归档。

2026-12-17 [P5–P9](../experiments/2026-12-17-service-stages.md)共用原有调度和 KV 所有权。分片分数按需传回，约束编译在控制端首次使用时进行。投机验证复用因果 prefill，适配器由部署方显式注册，兼容服务仅由 HTTP 入口加载。参见[接口](interfaces.md#文本采样与约束)。

2026-12-17 [多种量化格式和预训练图文](../experiments/2026-12-17-precision-llava.md)已完成 TP4 验证。整数与 FP8 投影共用分组执行路径，预训练图文请求按副本共享编码进程，各自持有独立的视觉行。

2026-12-16 [可选能力](interfaces.md#量化部署)已接入分布式引擎。量化投影共用权重索引和通信布局，视觉编码器在独立 CPU 进程中按需启动，Worker 绑定固定输入行。见[性能和适用范围](../experiments/2026-12-16-quantization-vision.md)。

2026-12-11 [原生 EP](../experiments/2026-12-10-native-ep.md)：Qwen3 MoE 由 Ember 自己分片专家、执行 top-k 路由并合并输出；支持 TP4+EP4 和复制注意力的 TP1+EP4，复用同一 worker、调度、权重流水与图归档。小模型正确性及真实 Qwen3-30B-A3B 的 SAVE/LOAD 服务链路已验收；实模型 LOAD Ready 10.519s、四 rank 零 capture，HF 贪心输出存在 BF16 分叉，严格数值等价待定位。

2026-12-10 [原生 DP](../experiments/2026-12-10-native-dp-startup.md)：在现有 Ember 分布式 worker、调度、KV 和图生命周期上添加独立副本层，支持一个 HTTP 服务内 DP2/DP4×TP1、并行 LOAD、独立 GPU 映射和按在途请求数分发；不引入其他推理框架。最终代码 Qwen3-32B/H20 完整累计优化 DP2/DP4 LOAD Ready9.124/11.030s，四并发输出一致、零capture；DP×TP 的通用设备分组接口已实现，GPU资格待补。

最新结果：[有界物理KV前瞻映射](../experiments/2026-12-08-kv-lookahead.md)。保留既有优化，在预算内最多提前映射4组、预览64token需求，逻辑页/chunk/图保持，复用原归档。各一次LOAD：短请求116.412→116.579（持平），C16 1452.343→1502.977（+3.49%）；稳定P99 17.191→10.333ms、全段P99 19.452→10.554ms，显存不变。诊断确认第32token处的映射前移至入场前几步，稳定段每rank新增映射1→0；全段最大仍22.929ms，主要剩余尖峰在第1→2token。53 CPU、全部输出/零capture、EOS及trim通过；最终candidate-source/candidate，五份生产增量。两个claim已释放、reserve保留，后续优先入场阶段尾延迟；边界见报告。

最新结果：[decode页表调度与共同停顿定位](../experiments/2026-12-08-decode-gap.md)。保留准备融合/紧凑上传，新增页表形式的host/RPC元数据；同配置各一次LOAD短请求116.722→116.623（−0.08%，持平）、C16 1451.619→1469.801（+1.25%），显存不变。C16调度3.944→0.082ms、发布到客户端4.868→0.487ms；稳定P99 19.596→14.337ms，全段P99 19.928→21.471ms。诊断将约第32token共同停顿定位到KV映射更新8.56–10.50ms，尚未消除；优先拆driver调用并研究预算内物理预备，不改变逻辑页/chunk。FA2固定planner无整批收益已撤回，实验保留。57 CPU、正式/诊断输出及零capture通过；最终candidate-source/candidate复用上轮归档，GPU清空、reserve保留，细节见报告。

最新结果：[decode准备融合与紧凑上传](../experiments/2026-12-08-decode-prepare.md)。在Tensor Core＋动态split上累计，短请求/C16各一次LOAD吞吐109.728→116.411（+6.09%）、1340.862→1460.481（+8.92%），每卡少6 MiB；同机SG整批吞吐领先2.40%/23.50%，稳定decode短请求仍慢2.06%、C16均值基本追平。Q/K norm＋RoPE＋KV复用原准备kernel并持久化合同，需新SAVE；paged输入上传2 MiB→2 KiB，复用融合归档。完整输出、零LOAD capture和相关CPU验证通过；最终source-v2/candidate-packet、results/ember-archive，94份源码一致。GPU清空、reserve保留。C16约19ms共同停顿使稳定P99升至18.932ms，下一步优先定位停顿及短请求图外间隙，细节与边界见报告。

最新结果：[持久化Tensor Core decode](../experiments/2026-12-08-tensor-core-decode.md)。基于SG算子对照接入FA2与动态split-KV，沿用原执行/资源/SAVE/LOAD主线，匹配已验证执行签名时默认启用、无新开关，需要新SAVE。短单请求/C16各一次LOAD，吞吐106.159→109.470（+3.12%）、1154.761→1351.106（+17.00%）；稳定间隔9.243→8.996、12.506→10.788ms，显存不变。33 CPU、局部跨长度重放、新SAVE及LOAD完整输出/零capture通过；生产仅两份文件变化，最终归档为tensor-core-decode-20261208/results-split/ember-archive。GPU清空、reserve保留；短请求尾部、启动增量与适用边界见报告。该准备融合现已完成，见最新结果。

最新尝试：[采样prefill持久化图](../experiments/2026-12-07-sampling-prefill-graphs.md)。在首token流水上新增双请求采样图，每rank命中36次，旧图覆盖与调度保持；各一次LOAD吞吐101.420→100.800 token/s（−0.61%），decode平均/P95/P99间隔略升，每卡多6 MiB。152 CPU、新SAVE及两LOAD正确性通过，已撤回无收益增量；94份生产源码恢复首token流水合格版本，候选和证据保留。

最新尝试[请求接纳时准备KV](../experiments/2026-12-07-kv-admission-preparation.md)：减少执行中的映射增量，但提前逻辑页分配改变chunk切分，损失已有图覆盖；单轮吞吐−7.88%、decode尾部回退，已撤回。保持首token流水合格版本；后续资源前移必须与执行形状联合验证。

最新尝试[连续prefill深度两批队列](../experiments/2026-12-07-prefill-queue.md)：只对稳定KV映射下的非采样图prefill后移完成等待。正确性通过，但单轮吞吐−1.29%、decode尾部延迟上升；已撤回，当前仍为合批与首token流水累计版本。

累计[采样prefill首token直连与流水](../experiments/2026-12-07-prefill-token-relay.md)：采样prefill提前回执，首token进入原设备relay，CPU继续下一步调度；同批decode/prefill样本共用ticket不同槽行，沿用原完成/EOS/资源边界。同配置各一次LOAD吞吐再+2.95%、显存不变、平均与P95 token间隔下降；148 CPU及两LOAD正确性通过。保留`--prefill-token-relay`默认关闭，运行时策略、原归档可复用。

累计[跨请求合批与流水联合调度](../experiments/2026-12-07-prefill-coalescing.md)：无ready decode时放大prefill token预算，有decode恢复原预算与优先级；较大执行图和资源容量在SAVE准备、LOAD恢复，沿用已有CPU/GPU流水及完成边界。同配置各一次LOAD吞吐+14.58%，每卡多110 MiB、启动多0.642s；token间隔平均基本持平、P95多8.023ms、P99/最大值下降。144 CPU及新SAVE/两LOAD验证通过，保留`--coalesce-prefill`默认关闭，需要新SAVE。

累计[非采样prefill末层裁剪](../experiments/2026-12-07-prefill-kv-only.md)：在QKV准备融合上，整批不采样时于末层KV写入后结束，省去无消费者的attention/输出投影/MLP及最终norm；原GEMM形状与前序层保持。同配置各一次LOAD，85.150→86.046 token/s（+1.05%），整批少0.251s，每卡少2 MiB，启动多0.471s。133 CPU、局部GPU KV逐位、新SAVE及两LOAD完整输出/零capture/EOS通过；保留`--prefill-kv-only`默认关闭，需新SAVE。94份源码冻结，GPU清空、reserve保留。

累计[prefill QKV准备融合](../experiments/2026-12-07-prefill-qkv-fusion.md)：根据分块/段图失败与图覆盖证据，优先缩短图内串行路径，将Q/K整理、norm、RoPE和KV写从每层7个kernel合为1个。同配置各一次LOAD，82.386→85.102 token/s（+3.30%），整批少0.793s，每卡少16 MiB，启动持平。131 CPU、局部数值、新SAVE及两LOAD完整输出/零capture/EOS通过；保留`--prefill-qkv-fusion`默认关闭，需新SAVE。94份生产源码冻结，GPU清空、reserve保留。

累计[页尾prefill图](../experiments/2026-12-07-prefill-tail-graphs.md)：在整段FA3图上增加四种短查询FA2形状、共8个双槽图，沿用原执行与持久化路径。同配置各一次LOAD，81.268→82.334 token/s（+1.31%），整批少0.326s，每卡多118 MiB；119 CPU、新SAVE及两LOAD完整输出/零capture/EOS与复用通过。保留`--prefill-tail-graphs`默认关闭，需新SAVE；93份源码冻结，GPU作业清空，reserve保留。

最新累计[整段prefill持久化图](../experiments/2026-12-07-prefill-graphs.md)：原GraphManager统一保存/恢复4个非采样prefill图，双规划槽复用worker准备流水、独立图池保持prefill/decode并发。同配置单轮LOAD吞吐+4.39%、每卡多78 MiB、启动多0.311s；118 CPU及GPU正确性通过，显式入口默认关闭，需新SAVE。

最新累计[worker准备流水](../experiments/2026-12-07-worker-preparation.md)：host输入与独立prefill规划槽提前准备，原decode图、VMM及模型执行完成边界保持；在已有并发/权重流水上，单轮LOAD吞吐+1.11%、每卡多2 MiB，107 CPU及GPU正确性通过。显式入口默认关闭。

最新累计[权重CPU/H2D流水](../experiments/2026-12-07-weight-load-overlap.md)：复用原WeightPipeline到non-fused TP4，全部权重就绪后进入原GraphManager；保持prefill/decode并发开启，各一次LOAD启动少0.445s（2.31%）、吞吐/显存持平，103 CPU及GPU正确性通过。显式入口默认关闭，未恢复图恢复算法研究。

最新[独立prefill/decode并发](../experiments/2026-12-07-prefill-decode-overlap.md)：撤回无收益MLP段图后，使用私有prefill执行资源与原decode图合并提交、event汇合；同配置单轮吞吐+3.79%、每卡多174 MiB，99 CPU及GPU正确性通过。保留`--prefill-decode-overlap`显式入口，已有默认主机流水与token直连保持启用。

最新[SAVE预备prefill MLP执行段](../experiments/2026-12-07-prefill-segments.md)：先撤回GEMM/TP两块流水，再把MLP算子序列在SAVE捕获为128个段图，LOAD直接恢复。固定C64单轮吞吐−0.30%、启动多0.392s、每卡多14 MiB；108 CPU、新SAVE/两LOAD输出/零capture通过。随后按用户要求撤回MLP段图实现，冻结源码及证据保留；已有两项流水继续开启。

2026-12-07随后实现[GEMM/TP分块流水](../experiments/2026-12-07-tp-row-pipeline.md)：prefill行投影两块计算/通信重叠，正确性与恢复通过，但同配置LOAD单轮吞吐−6.14%，显存不变。随后按用户要求撤回实现并保留实验材料；原prefill主机流水和decode直连继续启用。

2026-12-07用户暂停资源管理schema方向，保留全部现有成果；随后授权Framework/Runtime执行流水研究。[prefill流水](../experiments/2026-12-07-schedule-overlap.md)取得单轮+7.40%后已按用户要求移除开关、默认启用；最新累计[decode设备token直连](../experiments/2026-12-07-decode-relay.md)，同Qwen3-32B TP4/C64在prefill基线上单轮LOAD再+1.45%、显存不变，95 CPU、新SAVE/两LOAD及EOS验证通过。greedy fastpath自动使用decode直连；图恢复加速与跨rank模板研究继续暂停。

用户于 2026-12-05 暂停进一步图恢复加速，随后授权实现统一资源生命周期合同与 attention workspace 规划；这不恢复跨 rank 模板或启动加速研究。入口见[当前状态](status.md)与[核心实验索引](../experiments/README.md)。

## 目标和衡量标准

优化重心是即时LOAD及LOAD后的模型服务，SAVE承担可离线完成的分析、规划与产物准备。主要指标为LOAD端到端启动、请求期实际显存和稳态吞吐；SAVE验证产物正确性及可恢复性，预处理成本单列。允许增加SAVE工作换取LOAD收益，性能比较统一使用LOAD对LOAD。

执行原则以 [AGENTS.md](../../AGENTS.md#项目执行原则2026-12-05-用户确定) 为准：自主 infra，从一开始贯彻 Framework + Runtime Co-design 与 Persistence & Restore Native；精简代码；默认特定模型/配置、每组一次；文档简明，限制统一置于文末；新优化在已有能力上累积，保持统一执行与归档主线。

Ember 的最终目标是通过 Framework + Runtime co-design，找回 Foundry 在与现有推理框架集成时因兼容性约束被迫关闭、回避或削弱的优化收益，并验证新增协同机制本身的成本。研究依据为 [核心共识](../strategy/Ember_研究定位与Co-design核心共识.md) 和 [co-design 路线图](../strategy/ember-co-design-roadmap.md)。

跨 rank Graph Template 与资源语义绑定是其中一条优化解锁路径，已有较多技术积累，但不预设为整个项目的主线或最终成果。先核实具体的兼容性约束、因此损失的优化及其可测收益，再比较通信、编译/初始化、启动关键路径、Graph 复用等候选路径。模型输出、恢复正确性和实际模型的净收益是验收依据；模板体积、节点覆盖率和局部阶段耗时只是诊断指标。

当前恢复路径已收敛：TP4 BF16 fused FlashInfer SAVE/LOAD自动选择InitPlan、CPU权重双缓冲、提前module/exec预热与逐图交接，无恢复实验开关。其他后端沿用通用warmup。新归档需新SAVE；失败及收益不稳定策略保留历史归档，不进入主线。范围与验证见[统一恢复](../experiments/2026-12-04-restore-unified.md)。

原生引擎目前以三层组织：ModelAdapter（结构/权重分片）、ExecutionPlan（输入/attention/forward）、GraphManager（capture/SAVE/LOAD/replay）。后端通过InitContract声明初始化策略，固定物理KV支持动态页增长与压力重算；调度按token预算组合decode和多个prefill chunk。目前已实现页前缀共享/COW及真正batched prefill；执行协议已升级为backend-init-plan-v3-batch-prefill，需新SAVE。固定32B TP4、C8吞吐与16请求KV压力已验收，保留BF16序列分叉边界，尚不代表多模型通用性。见[基础边界](../experiments/2026-12-04-native-engine-boundaries.md)。

最新缓存/批量执行及独立FP32验证见[2026-12-05记录](../experiments/2026-12-05-prefix-batched-prefill.md)。冷/热前缀C8单轮吞吐分别提升56.72%/75.09%，本轮启动回退，不将吞吐收益当作启动收益。

第二模型Llama已接入共享dense模型/TP loader，支持无Q/K Norm、llama3 RoPE与多EOS。TinyLlama真实权重TP4在修正残差BF16累积舍入后通过独立FP32数值、新SAVE/LOAD、零capture及多请求验收；保留冷/热greedy近分数分叉边界。Llama TP fastpath静态使用FP32残差，BF16权重/GEMM/KV不变，无实验开关。Llama暂不使用Qwen3专用fused decode/免forward InitPlan；当前TP执行身份dense-decoder-v2-fp32-llama-residual要求新SAVE。见[CPU适配](../experiments/2026-12-05-second-model-cpu.md)、[首轮失败](../experiments/2026-12-05-tinyllama-gpu.md)与[修正及单轮性能](../experiments/2026-12-05-bf16-residual.md)。

## 真实实现布局

新增[schema紧凑权重布局](../experiments/2026-12-06-weight-layout.md)：meta阶段将常驻参数绑定到一个256-byte对齐根存储，沿用checkpoint原地填充和计算实现，接入原合同、计账与图租约。Qwen3-32B TP4/C64[单轮LOAD](../experiments/2026-12-07-weight-layout-load.md)实际少224 MiB/卡、吞吐+1.74%、启动少0.099s；新SAVE和两LOAD正确性通过。`--weight-packing`默认关闭，适用边界见报告末段。

在算子资源主线上新增[cuBLAS/attention静态工作区共享](../experiments/2026-12-06-blas-workspace.md)：原schema规划同一128 MiB backing，准备期原生绑定库将执行stream的32 MiB cuBLAS缓存视图接入，原计算与Foundry v4保留。Qwen3-32B TP4/C64单轮实际少32 MiB/卡、吞吐−0.09%；`--shared-blas-workspace`显式入口默认关闭，要求`--operator-resources`及新SAVE。

最新累计接入[算子调用方资源](../experiments/2026-12-06-operator-resources.md)：原生命周期规划器与arena统一绑定投影、SiLU、norm和attention公开out，并关联现有workspace、页表与staging资源。原Torch/FlashInfer计算实现保留，新增`operator_resources`合同进入同一SAVE/LOAD路径；Qwen3-32B TP4/C64正确性通过，入口`--operator-resources`默认关闭。用户已暂停进一步prefill通信免复制调优，保留下述实现。

最新累计保留[prefill行投影结果借用](../experiments/2026-12-06-prefill-borrow.md)：在原资源及执行路径中，prefill消费通信buffer后再覆盖，embedding残差独立保活，decode策略在作用域退出时恢复。schema增加`prefill_row_output`合同并要求新SAVE。Qwen3-32B TP4/C64单轮LOAD吞吐+0.39%、显存不变；32 CPU及GPU/模型正确性通过。

最新累计加入[主机执行资源准备](../experiments/2026-12-06-prefill-host.md)：Ready时按cpuset/GPU NUMA将TP执行线程放到不同物理核；norm后端与PDL在模型准备时绑定，`norm_dispatch`纳入原资源合同。Qwen3-32B TP4/C64三组LOAD各一次，累计版相对greedy融合版吞吐+1.73%、prefill少0.689s、显存相同；CPU与新SAVE/LOAD正确性通过。当前fastpath归档身份为`dense-decoder-v5-prepared-norm`。

资源主线新增预算驱动接纳与物理组前缀回收：固定虚拟KV容量按配置需求预留，准备后依据各rank实占和schema粒度约束物理提交；调度识别已完成共享页，缓存回收按真实可释放slab选择。两者累计复用原去重、COW、VMM和SAVE/LOAD路径，入口`device_memory_budget_mib`默认0。实现与最新资格见[预算与回收记录](../experiments/2026-12-06-memory-budget.md)。

2026-12-06按用户指定恢复上述预算接纳与首版按组回收的冻结版本；后续跨组依赖回收和混合decode已撤回，实验材料归档。当前执行与吞吐核验见[回退记录](../experiments/2026-12-06-budget-rollback.md)。

随后累计保留[KV初始化精简](../experiments/2026-12-06-kv-initialization.md)：schema声明有效内容生产者和读取区间，只对padding组零初始化，动态物理提交省去整组清零。86 CPU、Qwen3-32B新SAVE/LOAD及NaN污染输出通过，显存与原调度执行量相同；不恢复已撤回策略。

最新累计保留[图临时存储共享](../experiments/2026-12-06-graph-memory.md)：`GraphMemory`将跨bucket串行scratch与本次执行内logits借用纳入资源合同，SAVE共用capture pool、LOAD恢复相同地址。Qwen3-32B同KV容量实际少114 MiB/卡，90 CPU及模型SAVE/LOAD通过；进一步浮点定容因吞吐回退撤回。

随后尝试[将图池存储借给prefill](../experiments/2026-12-06-prefill-graph-memory.md)，完成物理段借用、归还及SAVE/LOAD验证；原常规池占用仍保留，实际仅少2 MiB/卡且再次访问吞吐下降，已撤回。本轮没有新增生产能力。

最新累计接入[词表并行greedy输出](../experiments/2026-12-06-vocab-greedy.md)，并保留[归约融合修复](../experiments/2026-12-06-greedy-fused.md)：schema声明token ID结果、有效词表与确定性并列规则，生成端只汇集局部候选，局部归约与全局选择各一个GPU kernel。B1输出路径17.47µs（完整logits）/27.07µs（原greedy）/12.06µs（融合）；Qwen3同配置LOAD三版各一次吞吐66.394/65.767/67.015 token/s，融合版显存相对接入前少100 MiB/卡。25 CPU、GPU边界和新SAVE/LOAD正确性通过；fastpath使用`dense-decoder-v4-fused-vocab-greedy`新归档身份。

最新原生TP可选`decode_fusion`已通过固定32B TP4验收：QK norm/RoPE/KV写融合、直接slot表短上下文attention、device表绑定当前peer的push通信，单轮decode基本追平SGLang。它复用独立kernel/JIT包而不使用SGLang引擎；原生SAVE/LOAD仍无capture回退。数值与适用边界见[实测报告](../experiments/2026-12-04-decode-bottlenecks.md)，不是恢复跨rank模板研究。

2026-12-04用户决定暂停在线跨rank Graph Template重建研究：现有实现相对完整归档LOAD恢复更慢，未取得额外稳态收益；磁盘归档缩小不是当前关键目标。保留技术成果与证据，用户明确恢复前停止该路径新增开发和GPU实验。后续co-design选题回到具体兼容性损失与实际模型收益，详见[当前状态](status.md)及[ADR-015](decisions.md)。

| 层次 | 当前入口 | 职责 / 限制 |
| --- | --- | --- |
| 单卡旧入口 | [Engine](../../ember/legacy/engine.py)、[Scheduler](../../ember/scheduling/scheduler.py)、[KV cache](../../ember/cache/kv_cache.py)、[Qwen3](../../ember/models/qwen3.py) | `--legacy-single-engine`保留早期单卡归档与执行，默认TP1已改走下方worker引擎 |
| 单卡图执行 | [GraphManager](../../ember/graphs/graph_manager.py)、[persistence](../../ember/graphs/persistence.py) | 物化资源，native/SAVE/LOAD，填入每步输入、plan、replay |
| 原生 worker 引擎 | [DistributedEngine](../../ember/engine/coordinator.py)、[worker](../../ember/distributed/worker.py)、[TP Qwen3](../../ember/models/qwen3_tp.py)、[通信](../../ember/distributed/collective.py) | 不导入SGLang Engine/ModelRunner；TP1/TP2/TP4 和 EP 共用调度与 SAVE/LOAD，TP1使用本地collective，部分高级流水仍限TP4；单卡启动见[验收](../experiments/2026-12-10-tp1-modern-runtime-startup.md) |
| 原生资源合同与规划 | [resource_schema](../../ember/resources/resource_schema.py)、[resource_plan](../../ember/resources/resource_plan.py)、[resource_runtime](../../ember/resources/resource_runtime.py)、[execution_resources](../../ember/resources/execution_resources.py)、[workspace_plan](../../ember/resources/workspace_plan.py)、[capacity_plan](../../ember/cache/capacity_plan.py) | workspace 共槽及预算自动转 KV；权重/buffer、KV、通信及输入/staging 的别名、恢复、就绪与图租约合同 |
| 声明式模板 | [graph_template](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/graph_template.py) | 显式 ABI、KernelVariant、RankBinding、跨 rank 一致性检查；当前为 kernel 节点语义层 |
| 直接模板加载 | [direct_template](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/direct_template.py)、[C++ reader](../../experiments/direct_template_reader.inc) | 公共结构与 rank 参数分离、Runtime 直接消费；仍有 capture 依赖 |
| 调用级绑定 | [gemm_calls](../../ember/bindings/gemm_calls.py)、[gemm_binding](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/gemm_binding.py) | 调用描述、命名资源与当前 rank 绑定；目前覆盖六类算子 |
| 当前资源与全图绑定 | [binding_pipeline](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/binding_pipeline.py)、[resource_manifest](../../ember/resources/resource_manifest.py)、[batch_current_binding](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/batch_current_binding.py)、[collective_binding](../../ember/bindings/collective_binding.py) | Framework提供当前资源/调用记录，Runtime生产并持有native图；固定Qwen3-32B BF16 TP4全部64图及正常请求已验收，通用稳定全模型API仍未统一 |
| 成熟框架集成 | [SGLang runner](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_sglang_foundry_tp2.py)、[TP4 probe](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/foundry_tp4_pull_probe.py)、[绑定 runner](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_gemm_binding_model.py) | SGLang / Foundry fork 和 overlay 实验；历史跨 rank 模板与性能结果来自这一层，不能归给原生引擎 |

现有仓库没有独立的 `ember/framework/` 与 `ember/runtime/` 包。按实际源码边界实施改动，不为了旧角色分工搬动代码。

最新CPU建设：`activation_plan` 描述dense TP模型内部生产/消费生命周期，`activation_arena` 将QKV、gate/up、SiLU接入固定存储和原执行资源合同；资源账目按实际storage去重。它累积在现有workspace与自动KV之上，64项CPU通过，GPU资格与收益等待后续验收。见[记录](../experiments/2026-12-05-activation-arena.md)。

随后累积接入 `step_resources` 的每步输入/CPU页表，以及 `weight_pipeline` 启动期host双缓冲回收；当前76项CPU通过，沿用原执行、图租约和归档路径，无新增策略开关。详见[最新建设记录](../experiments/2026-12-05-step-resources.md)。

2026-12-06更新：累计激活/step arena通过GPU正确性但无收益，继续默认关闭。随后在原workspace/自动KV/fastpath上增加[decode整数工作区定容](../experiments/2026-12-06-compact-attention-workspace.md)，合格Qwen3形状每卡实际显存再减60 MiB；查询仅在初始化阶段，实际尺寸沿用schema合同与SAVE/LOAD路径。

2026-12-06进一步实现[长上下文KV物理按需提交/回收](../experiments/2026-12-06-elastic-kv.md)：图持有固定VA，原调度页引用驱动物理组映射；schema区分VA跨度、实际backing、owner与完成域。随后在同一路径采用[32 MiB连续slab](../experiments/2026-12-06-kv-mapping-cost.md)，降低映射/回收成本；Qwen3-32B TP4/C4请求后每卡少4.44 GiB，trim后少4.85 GiB，单次吞吐相对同期常驻−0.21%；保留`elastic_kv`显式选项。

2026-12-06继续累计[物理KV组紧凑分配](../experiments/2026-12-06-kv-packing.md)：schema中的组粒度直接指导逻辑页选择，优先填活组空洞；Qwen3连续16波保留相同前缀内容，实际显存再少1216 MiB/卡，四卡合计4.75 GiB。123 CPU及新SAVE/LOAD通过，作为elastic路径默认策略保留。

## 执行与恢复边界

2026-12-06已修复[在途prefill前缀复用](../experiments/2026-12-06-prefix-refresh.md)：原调度入场后重新接入其他请求已完成的KV，继续使用原引用、COW和弹性物理映射；Qwen3-32B TP4/C4相同长prompt吞吐62.239→122.094 token/s，120 CPU与新SAVE/LOAD输出验证通过。

2026-12-06进一步实现[在途前缀计算去重](../experiments/2026-12-06-prefix-dedup.md)：当轮相同待算内容仅由一个请求生产，完成后通过原prefix刷新共享；Qwen3 C4 prefill3075→2051 token、单轮吞吐128.226→142.653 token/s。原KV引用、COW、schema物理映射和归档主线保持共用。

Framework 声明模型资源和算子调用语义 → Runtime 校验模板/ABI 与当前进程资源 → Integration 协调 SAVE/LOAD、rank 和 communicator → Framework 更新每步元数据并执行。

单卡原型已有 Prepare → Materialize → Capture/Restore → 每步 Plan/Replay 边界。已暂停的跨 rank 调用绑定研究曾向同样明确的资源边界演进，**尚不是统一稳定的全模型 API**。当前签名和待实现责任见 [接口契约](interfaces.md)。

原生多卡路径将资源、通信、图准备和全组 Ready 纳入显式生命周期，native capture 与 SAVE/LOAD 是并列分支。完整rank提交与轻量配置检查由coordinator管理，各worker持有当前通信关系和固定地址资源；LOAD禁止Python CUDA Graph capture，无静默回退。性能原型不在启动扫描全部checkpoint/归档内容，也不在每步重复全rank采样比较；实验完整性记录与输出诊断留在服务之外。它沿用完整rank归档，不是恢复已暂停的在线共享模板研究，也未继承旧SGLang路径的吞吐或启动收益。

总体推进顺序：识别已有集成中的具体优化损失及其根因，选择有证据且值得投入的 co-design 切片，完成同版本模型正确性与对照/消融，再决定是否抽象和扩展。跨 rank 模板若继续推进，仍须单独证明非代表 rank 免完整 capture、全模型绑定与成本收益；这不是其他路径的前置条件。每条路径都允许“无收益，停止该路径”的结论。具体近期安排见[当前状态](status.md)。
