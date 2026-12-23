# Ember 启动依赖梳理

**最值得讲的是两处原本必须经过完整模型的步骤。** 权重传输原先要从模型对象取得目标位置，图恢复又可能要靠执行带权重的模型完成初始化。Ember 把传输目标、执行结构和初始化副作用分别保存下来，让两边可以从同一份布局独立推进。两条路径在真正使用数据前汇合。

判断时看消费者。**保留原接口，换个启动顺序就能做**，算通用调度优化。**必须改变消费者接受的输入、状态的生产者、资源所有权或完成信号**，才算消除或放宽了一条实现依赖。通用性和依赖变化是两个维度。图持久化、AOT 也能替代在线工作，单凭这点不能判定论文创新性。

## 一、从模型对象到可恢复的执行状态

以具备执行镜像、权重传输计划、Decode 和 Prefill InitPlan 的 LOAD 为例。箭头表示必要条件，方框长短与耗时无关。

```text
SAVE   从真实模型和预热提取布局、传输计划、初始化记录、执行镜像与图归档

LOAD   归档、设备及地址条件满足后
       ├─ 权重根地址 + 分片与偏移 ────────── 读取、传输 ── 权重内容就绪 ─┐
       └─ 执行结构 + 固定地址 + 本进程资源 ── 恢复初始化、绑定各图 ─────┤
                                              其余准备及全组确认 ────┴─ Ready
```

| 原实现的必要前置条件 | Ember 用什么替代 | 消除到哪一步 |
|---|---|---|
| **发现权重传输目标**要遍历当前模型参数 | SAVE 保存每个 rank 的源文件范围、目标视图、别名和相对偏移。[索引读取器](../../ember/weights/weight_index.py#L136)可在没有模型和 GPU 时准备文件与描述符 | [根存储路径](../../ember/distributed/worker_runtime.py#L333)能在绑定模型视图前启动传输。写入仍需有效的目标映射。仅打开索引的旧路径仍可能遍历参数 |
| **取得执行结构**要重新实例化完整模型 | [SAVE](../../ember/execution/image.py#L37) 从实际算子提取权重引用和输出缓冲区位置，LOAD [直接绑定执行镜像](../../ember/distributed/worker_runtime.py#L340) | [Qwen3 TP4](../experiments/2026-12-15-execution-image.md) 跳过 meta 模型和 Parameter 构造，每 rank 绑定 515 个视图。仍需当前进程的执行对象、设备与通信句柄 |
| **取得 CUDA Graph**要在当前进程运行模型并 Capture | [Foundry 恢复](../../ember/graphs/graph_manager.py#L388)按归档重建和实例化图 | 消除 LOAD 的在线 Capture。普通恢复分支[依然执行模型预热](../../ember/graphs/graph_manager.py#L173)，仅有图文件不能保证免前向 |
| **复现预热后的分配状态**要实际跑模型 | SAVE [记录预热分配事件](../../ember/graphs/restore_init.py#L15)，LOAD 按[后端初始化约定](../../ember/execution/execution_backend.py#L31)准备工作区、重放事件并重置可变状态 | [InitPlan](../../ember/graphs/graph_manager.py#L226) 跳过相应预热前向，图交接可以先于权重传输完成。Decode 和 Prefill 分别选择。只覆盖 Decode 时，Prefill 仍可能执行真实预热 |

可以把两条路径并排理解。原有[非 InitPlan 分支](../../ember/distributed/worker_runtime.py#L586)先收齐异步权重，随后在恢复期间跑模型预热。InitPlan 路径先复现分配状态、提交并交接图，再[等待权重传输](../../ember/graphs/graph_manager.py#L280)。替换预热解决了“能不能晚等”，移动等待点决定“实际晚等多久”。

**最强的验证是拿走上游。** [TP2 常驻 Worker 预恢复](../experiments/2026-12-15-prepared-image.md)时，17 个权重分片均未打开，每卡已恢复 32 张图。读取权重、确认内容就绪和发布服务发生在激活阶段。这个实验直接验证了图恢复可以不读取权重数值。它不等价于新进程启动计时。

## 二、同一思路在其他模块的应用

| 具体依赖 | 已经放宽的条件 | 仍须满足的条件 |
|---|---|---|
| 权重映射依赖 PyTorch 和模型存储构造 | [Native LOAD](../../ember/distributed/worker_runtime.py#L117) 在导入 torch 前提交任务，原生线程取得主上下文后映射最终地址 | 新进程[等主机后端导入完成再放行密集读取](../../runtime/weight_transfer/bootstrap.inc#L94)，避免争用。提前提交、地址可用和数据到齐是三个时刻 |
| 通信准备依赖试跑一次集合通信 | 启用打包通信镜像时，[复现临时分配](../../ember/distributed/collective.py#L135)并检查地址和分配游标，省去预热归约与汇集 | 本进程仍要建立通信组、交换 peer 映射、绑定信号区并同步。[同归档对照](../experiments/2026-12-15-image-startup.md) |
| 图外算子原本随模型前向首次初始化，单独准备时临时分配又会扰动图恢复 | [合成输入与空闲工作区](../../ember/execution/prefill_prime.py#L4)让部分算子无需读取参数和真实 KV 即可准备 | [TP4 新建临时张量使游标多走 20 MiB，恢复失败](../experiments/2026-12-14-startup-prime.md)。能隔离才并行，[部分布局仍等交接](../experiments/2026-12-13-parallel-capabilities.md) |
| 交接一张图要等整批图构建完成 | [Runtime 提供逐图完成信号](../../runtime/native_restore/apply.py#L67)，[Framework 按归档顺序交接](../../ember/graphs/graph_manager.py#L427) | 保留图间构建依赖、分配顺序和全组 Ready。单图交接不开放部分服务 |
| 图引用固定地址导致整块显存长期驻留 | [弹性 KV](../../ember/cache/kv_vmm.py#L88)保留虚拟地址，按组提交物理页。[常驻镜像](../../ember/distributed/resident_worker.py#L83)停放时还能释放权重和可回收工作区的物理映射 | 真实访问前必须映射有效页，撤销前须等访问完成。主要改变显存与重载条件 |
| 协调器接收版本号依赖导入 PyTorch | [把 TorchVersion 转为普通字符串](../../ember/distributed/worker_runtime.py#L515)，解除反序列化对原 Python 类型的依赖 | 保留版本核对。[DP4 回执验证](../experiments/2026-12-13-dp-ready.md)。这是通用接口解耦，无需图 Runtime 支持 |

另有一项**默认关闭、已暂停研究**的[渐进式加载](../experiments/2026-12-20-progressive-weight.md)。传入启动请求和层组计划时，首批 Prefill 可从等待整模型改成[按层组等待 DMA 和跨卡同步](../../ember/execution/progressive.py#L88)。常规 LOAD 仍等全量权重和全组提交后再接收服务请求。

## 三、哪些属于通用启动优化

| 技术 | 归类理由 |
|---|---|
| 并行拉起 Worker、Tokenizer 与 Worker 重叠、提前启动 CUDA、后台导入 | 已有独立任务换执行顺序。若为此另改了数据接口，单列接口改动 |
| 权重双缓冲、异步 H2D、并行读取、合并拷贝、DP 条带读取与 NVLink 汇集 | 改变搬运效率和数据通路。能够脱离模型确定目的地址是另一项机制 |
| 延后等待权重、让图恢复与传输并行 | 在已能独立恢复的前提下调整等待点。把预热前向替换为 InitPlan 才改变其输入要求 |
| 提前 GC、绑核、缓存预热、按需导入 | 减少或转移主机工作。把包延至首次使用仍然要导入它。直接[绑定 CuTe 所需函数](../../ember/models/exact_cute_norm.py#L31)绕过包级入口，则确实移除了局部软件依赖 |

**通用的离线复用也能改变依赖。** 三个例子分别替代不同的工作。持久化 CUDA Graph 替代现场 Capture。[图外算子 AOT](../../ember/execution/image_startup.py#L52)替代部分编译与首次调用，但[EP4 仍跑 Prefill 前向](../experiments/2026-12-13-ep-prefill-init.md)。复用布局替代长短上下文探测，[规划调用从每 rank 66 次减到 22 次](../experiments/2026-12-15-graph-handover.md)，[每槽仍须现场绑定](../../ember/graphs/prefill_graphs.py#L104)。

## 四、论文里如何归因

**Schema 提供共同词汇，具体实现改变依赖，调度利用新增的并行机会。** [资源声明](../../ember/resources/resource_schema.py#L53)区分地址、内容、后端和通信组。[执行资源绑定](../../ember/resources/execution_resources.py#L110)将图绑定与 Worker 就绪分开检查。当前这两项是聚合检查，执行镜像、传输计划、InitPlan 和 Runtime 负责具体的替代与同步。[协调器](../../ember/engine/coordinator.py#L309)最终核对各 rank 并提交 Ready。

下列历史对照均为 Qwen3-32B BF16 TP4，新进程 LOAD 至首条正确的 32 token 结果，单位为秒。

| 对照问题 | 观察 | 能支持的结论 |
|---|---|---|
| [同一归档只改变等待点](../experiments/2026-12-14-startup-fairness.md) | 三处提前等 10.593 → 仅提前等权重 6.580 → 完整流水 5.746 | 主机并行节省 4.013，延后权重等待再省 0.834。两步都在已有机制上改时序 |
| [保留并行、AOT、异步传输与图恢复，替换预热](../experiments/2026-12-14-startup-counterfactual.md) | 完整预热 7.839 → 精简预热 6.283 → InitPlan 5.696 | 减少预热次数省 1.556，去掉剩余模型预热再省 0.587。连续区间预留也达到相近水平 |
| [同归档切换模型构造与镜像直绑](../experiments/2026-12-15-execution-image.md) | 镜像首条正序晚 23 ms，反序早 84 ms | 完整模型构造确已跳过，独立端到端收益未稳定复现 |

**范围。** 代码核对基于 h20 `0d2268b`，本地 `25161ba` 的 `ember/` 与 `runtime/` 源码树一致。以 Ember 自身路径和历史消融为比较对象，不推断其他框架必然有相同依赖。各能力按[归档与部署配置](../../ember/entrypoints/deployment.py#L181)选择。表内各项存在因果重叠，跨实验不可相加。计时沿用各报告的版本、配置和缓存条件，另见[缓存诊断](../experiments/2026-12-23-startup-cache.md)与[依赖分析方法](2026-12-22-startup-dependencies.md)。
