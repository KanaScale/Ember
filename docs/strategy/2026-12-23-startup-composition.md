# Ember 如何组合权重加载、图恢复和提前执行

2026-12-23 · [依赖消除审计](2026-12-23-startup-dependency-audit.md) · [相关工作逐项对照](2026-12-23-startup-novelty.md)

**关键问题是，LOAD 改写了初始化顺序，怎样保证每个消费者看到的地址、内容和运行时状态仍然正确？** 持久化图把上次执行的部分结果固定下来。少做一步，可能漏掉必要的分配。多并行一步，可能插入额外分配。把首请求提前，甚至会让原本正确的初始化覆盖已经有效的数据。三种情况分别要求补回副作用、隔离副作用、缩小重置范围。

## 先给对照系统充分的能力

假定已有细粒度编排、异步加载、图恢复、按层消费权重。考察一次新进程 LOAD，保留原权重分片、通信、图外算子和正常调度。先问每项技术的前提在组合后是否依然成立。

| 已有能力 | 组合时还要回答的问题 |
|---|---|
| [InstantInfer §3.3、§4.2](https://arxiv.org/html/2607.18957v1#S3.SS3) 可细分组件状态，重构 Chunk 与 Tensor 的物化过程 | 把分配移到另一个线程、直接删掉一次预热后，原来的状态转移是否仍然等价？定理 4 对内部转移序列有前提。未表达的运行时副作用要另行分析 |
| [Foundry §4.1](https://arxiv.org/html/2604.06664#S4.SS1) 恢复内核与捕获窗口的分配，[Cairn §4.2](https://arxiv.org/html/2611.16180v1#S4.SS2) 允许参数内容异步到达 | 知道某操作不读权重，能否保证它也不会改变归档要求的分配轨迹？ |
| [Dynamo §3、§5](https://arxiv.org/html/2609.25451v1#S3) 已并行恢复进程快照和权重，[SwiftReboot §4–5](https://arxiv.org/html/2612.16000v3#S5) 已验证常驻资源身份及绑定 | 若从执行描述和图归档在新进程中重建，谁建立最终存储、谁接管、谁证明可以开始读取？ |
| [Poppins §4.3](https://arxiv.org/html/2612.15109v1#S4.SS3) 已把前层计算与后层加载重叠 | 按层就绪后，如果全局初始化还没结束，谁保护提前写出的 KV？谁保证正式调度会接纳这批结果？ |

## 一条实际时间线

复算 [Qwen3-32B BF16 TP4 的两次完整镜像 LOAD](../experiments/2026-12-15-image-startup.md)。下表固定查看 rank 2，从新进程启动前计时，单位 ms。每列分别取该 rank 的主机时间戳。[^image-load]

| 运行 | 首次 H2D 提交 | 镜像绑定完成 | 提交构图 | 图交接完成 | DMA 排空 | 权重汇合返回 | 本卡 graphs_ready |
|---|---:|---:|---:|---:|---:|---:|---:|
| I_full | 3487 | 3521 | 4321 | 4688 | 4773 | 4774 | 4814 |
| I_full_r | 3462 | 3497 | 4479 | 4830 | 4771 | 4830 | 4856 |

正序中，图交接比 DMA 排空早 85 ms，反序晚 59 ms。正序四个 rank 中有三个先完成图交接，一个先排空 DMA。相同配置里，正确性必须容许两种顺序。图交接、权重到齐和全组可以服务是三个不同的时点。

## 1. 异步传输 × 固定地址图 × 图外执行

**目标是让加载器、图和图外算子对同一段存储的解释完全一致。** 加载器看到文件片段与目标偏移，图里嵌入的是设备指针，图外路径使用带形状、类型和别名的视图。即使加载器已经正确搬完字节，只要模型另外分配了一份根存储，图与图外计算就可能读到不同的数据。

- SAVE 从实际算子提取[操作数引用](../../ember/execution/image.py#L37)，按[目标布局编译传输记录](../../ember/weights/weight_transfer.py#L53)。LOAD 按同一份布局恢复视图。[图管理器](../../ember/graphs/graph_manager.py#L388)逐项检查资源声明、输入缓冲、模型和 KV 地址。
- 在 Native LOAD 路径，[原生任务](../../runtime/weight_transfer/bootstrap.inc#L92)映射后先发布地址，获得读取许可后再搬数据。[框架接管映射](../../ember/weights/native_load.py#L92)时无需等数据到齐，读取者仍要等内容。上表是较早的镜像路径，两版共用地址和内容分开的要求。
- [无权重预恢复探针](../experiments/2026-12-15-prepared-image.md#L42)提供更严格的验证。TP2 预恢复没有打开 17 个分片中的任何一个，每卡有 32 张图。两次激活各打开 17 个分片，检查还要求 PID、图对象与权重地址保持一致。[^prepared]该实验使用常驻 Worker，验证恢复的前提。

## 2. 免预热 × 通信初始化 × 确定性地址

**去掉一次计算，必须保留后续真正使用的副作用。** 在合格的打包 TP 通信路径，SAVE 的两个流各因通信预热推进分配游标 2 MiB。临时输出已经释放，游标变化仍留在地址布局里。

| 原预热产生的状态 | LOAD 如何处理 |
|---|---|
| 旧通信操作的数值结果 | 无下游读取，省去预热归约与汇集 |
| 对称内存与 peer 关系 | 按本次进程组重新 rendezvous，检查路由、指针 |
| 缓存分配器取得的流局部空间 | 在目标流复现三个临时输出的分配和生存期，核对起止游标 |
| 信号与可变缓冲 | 在通信组边界同步、复位，防止一个 rank 开始使用时另一个仍在清零 |

[通信初始化实现](../../ember/distributed/collective.py#L135) · [复位边界](../../ember/distributed/collective.py#L344) · [实测](../experiments/2026-12-15-image-startup.md#从-save-到-load)。两套通信的预热耗时由约 9.5 / 3.3 ms 降至 0，单开通信优化首条结果一次快 24 ms、一次慢 41 ms。

同样的分解适用于模型预热。[后端声明](../../ember/execution/execution_backend.py#L31)区分模块、工作区、现场通信、驱动分配和可变状态。[Runtime 补丁](../../runtime/native_restore/apply.py#L28)重放初始化窗口事件并检查边界。[FlashInfer 的本进程后端选择](../../ember/distributed/worker_runtime.py#L819)仍需一次 plan。保存分配事件无法代替活的库对象。

## 3. 启动并行 × Runtime 的隐式状态

| 真实改动 | 暴露的隐藏依赖 | Ember 采取的处理 |
|---|---|---|
| [把 TP 的两套对称内存绑定搬到后台线程](../experiments/2026-12-12-early-meta.md#已撤回的通信绑定) | Runtime v4 的分配区是线程局部状态。旧归档两次偏移校验失败。重新 SAVE 后通信地址落到另一地址区，LOAD 仍不能重现 | 在原线程分配，后台负责主机侧准备。四个 rank 各 20 个通信地址恢复到预期区间 |
| 在图构建时用合成输入预热图外算子 | 不读权重，仍会分配设备内存。[TP4 失败分析](../experiments/2026-12-14-startup-prime.md#L36)显示分配边界多出 20 MiB。[DP4](../experiments/2026-12-13-parallel-capabilities.md#dp4-定位) 四个副本各多 2 MiB | 合格布局[借用空闲工作区](../../ember/execution/prefill_prime.py#L22)，避开共享 BLAS 前缀。其他布局可把预热放到图交接后、权重汇合前。[布局资格](../../ember/resources/workspace_plan.py#L96) · [实际顺序](../../ember/graphs/graph_manager.py#L269) |
| [并行构建多张图](../../runtime/native_restore/apply.py#L111) | 后台构建完成顺序可变，分配重放仍受 SAVE 顺序约束 | Runtime 按图通知，[框架按归档顺序交接](../../ember/graphs/graph_manager.py#L427)，再等待必要的权重和私有流工作。[协调器](../../ember/engine/coordinator.py#L309)另行执行全组 Ready 提交 |

[Foundry 的 vLLM 集成](https://github.com/foundry-org/foundry/blob/main/docs/vllm/overview.md)已讨论预热破坏地址一致性，[SGLang 集成](https://github.com/foundry-org/foundry/blob/main/docs/sglang/overview.md)也把部分初始化移出确定性分配区域。Ember 的具体问题是如何同时保留图外路径、通信和预热并行。独立异步池也能解决上述 TP4 偏移问题，见[同档对照](../experiments/2026-12-14-startup-prime.md)。

## 4. 真实首请求 × 合并传输 × 初始化复位

这一例把问题从地址推进到**内容的有效期**。允许真实 Prefill 进入启动窗口后，沿用原初始化逻辑会产生两种风险。

**读得太早。** 文件读取完成、一次 DMA 提交和一整层所有操作数可读，粒度各不相同。[离线规划](../../ember/weights/progressive.py#L9)逐个检查操作数的字节范围，找出覆盖所有需要区间的最后写入。Qwen3-32B TP4 实例中，8、56、64 层的界限对应描述符 124、833、945，实际为第 35、210、239 次 H2D。输出投影保留全量屏障。[传输流记录事件后才发布](../../runtime/weight_transfer/transfer.cpp#L139)，[消费流等已发布的事件](../../runtime/weight_transfer/bootstrap.inc#L169)，然后按层组做[跨 rank 协调](../../ember/execution/progressive.py#L88)。先发布未记录的事件可能使等待直接通过，进而过早读到数据。[CUDA 事件语义](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__EVENT.html) · [实测映射](../experiments/2026-12-20-progressive-weight.md)

**写完又被清零。** 常规恢复会[清零 KV 并复位通信](../../ember/execution/execution_backend.py#L50)。如果真实 Prefill 已写入 KV，继续照做会覆盖首请求。仅在早执行分支，[第 0 组映射时初始化](../../ember/cache/kv_vmm.py#L97)，[后续只复位主通信域](../../ember/distributed/worker_runtime.py#L655)。私有流使用独立资源，辅助线程[绑定已有 BLAS 工作区](../../ember/execution/progressive.py#L78)。[预演调度](../../ember/execution/progressive.py#L5)最多两轮，保留页面、写时复制和采样行。[正式执行](../../ember/execution/progressive.py#L204)核对请求分块、页表和复制计划，[跳过已经完成的写入和复制](../../ember/distributed/dispatch.py#L139)。

[双请求实验](../experiments/2026-12-20-progressive-batch.md#新进程-load)包括共享 9 token 前缀和一次页复制。将各组等待统一推迟到最后一条写入，通信就绪至整批首 token 用时 1290 ms，按层组等待为 1025 / 976 ms。新进程端到端一次晚 266 ms、一次早 246 ms。渐进式路径单独启用，研究已暂停。

## 5. 资源按需映射 × 首次使用 × KV 预算

[TP2 无权重预恢复](../experiments/2026-12-15-prepared-image.md)首版为准备图外入口映射了整块 1840 MiB 工作区，反过来，私有流的 32 MiB cuBLAS 工作区又拖到首次请求才分配，使再次激活的 KV 额度从 431 组变为 430 组。

两项修正方向相反。可丢弃的临时区按[实际使用的槽和偏移](../../ember/resources/resident_scratch.py#L24)只映射 2 MiB。将影响服务期预算的私有工作区则在[容量核算前建立](../../ember/distributed/worker_runtime.py#L871)。最终两组均为 430 组。只按“现在有无读取者”延迟分配，会遗漏下一个消费者，即负责发布 KV 容量的调度器。

## 6. 安全并行也可能变慢

[Native Bootstrap](../experiments/2026-12-15-native-bootstrap.md#关键路径)首版让权重早 774 ms 到齐，后端导入同时从约 237 ms 增至 695–715 ms，图就绪晚 259 ms，首条从 5.205 s 增至 5.463 s。当前新进程仍提前提交地址映射，在主机后端导入后才[放行密集读取](../../ember/distributed/worker_runtime.py#L242)。这条等待是性能选择，可随主机条件调整。另一次[提前构图实验](../experiments/2026-12-15-graph-handover.md#提前构图)将提交提前 163 / 139 ms，首条却晚 39 / 60 ms，已撤下。

## 统一 Schema 实际做到了哪一步

[ResourceSchema](../../ember/resources/resource_schema.py#L53)可表达就绪条件、字节访问和版本。[规划器](../../ember/resources/resource_plan.py#L115)能检查已声明的别名重叠、无序写和内容覆盖。[执行资源绑定](../../ember/resources/execution_resources.py#L110)区分图绑定与 Worker 就绪，调用方完成传输与通信后再[发布状态](../../ember/resources/execution_resources.py#L166)。

用当前 CPU 规划器，将第 4 节的 KV 冲突缩小为一个逻辑区间。下表是实际运行结果。

| 显式声明的顺序 | 检查结果 |
|---|---|
| 清零 KV → Prefill 写入 → Decode 读取 | 通过 |
| 清零 KV 与 Prefill 写入无先后约束 | 拒绝，重叠写入无序 |
| Prefill 写入 → 清零 KV → Decode 读取原结果 | 拒绝，所需版本已被覆盖 |
| 只重置另一个通信缓冲区，保留 Prefill 写入 | 通过 |

<details>
<summary>在仓库根目录用 Python 复算四个声明</summary>

```python
from ember.resources.resource_manifest import StorageSpec
from ember.resources.resource_schema import ResourceSpec, ResourceUse as Use, OperationSpec as Op
from ember.resources.resource_plan import compile_plan
resources = tuple(ResourceSpec(k, 'worker', StorageSpec(k, 64, 'uint8')) for k in ('kv', 'comm'))
def check(write, reset, target='kv'):
    ops = (Op('commit', (Use('kv', 'write', produces='empty'),)),
           Op('prefill', (Use('kv', 'write', produces='live'),), after=(write,)),
           Op('reset', (Use(target, 'write', produces='zero'),), after=(reset,)),
           Op('decode', (Use('kv', 'read', reads='live'),), after=('reset','prefill')))
    try:
        compile_plan(resources, ops)
        return 'accepted'
    except ValueError as e:
        return str(e)
print(check('reset', 'commit'))
print(check('commit', 'commit'))
print(check('commit', 'prefill'))
print(check('commit', 'commit', 'comm'))
```

</details>

这里验证的是声明完整后的表达能力。当前生产代码在 Worker 中手工选择复位逻辑，分配游标、线程归属和实际流同步也由专门代码处理。这给出了下一步可证伪的问题。能否让 SAVE 产出操作读写范围、应保留的分配效果及允许重置的资源，在 LOAD 选择提前执行时自动拒绝会覆盖 KV 的方案、保留合法并行，并给出冲突位置？

## 怎样用这套分析发现下一处冲突

对每一项要移出或移入 LOAD 的操作，先列出原来有哪些后续步骤在观察它的结果，再分别检查下面三种改动。

| 操作变化 | 需要检查的条件 | 下一步的判断 |
|---|---|---|
| 删掉一次执行 | 在下一个必须精确复现的地址边界，分配位置、指针和现场句柄是否仍满足要求？ | 无下游依赖的计算可删，必要的分配效果可重放，当前进程的通信和库对象重新绑定 |
| 把一个任务放到新线程或更早的窗口 | 线程能否访问原分配区？操作是否会推进游标或借用正在使用的工作区？ | 优先隔离分配或借用已证实空闲的区间，否则只延后有冲突的部分 |
| 把真实请求移入初始化 | 在首次写入与正式读取之间，是否仍有清零、复制、退映射或调度重分配？ | 将初始化移至首次写入前，按资源缩小重置范围，提交前比对预演与正式计划 |

这些检查分别产生可观测的失败信号。可以在同一模型的一个小配置上先验证信号，再改变图桶或增加后端，检查判断是否仍能复用。

## 如何验证系统贡献

[图外准备实验的 C 组](../experiments/2026-12-14-startup-prime.md)已经同时采用简单连续区间预留和独立异步池，和完整 Ember 的启动表现接近。接下来应检验同一套规则能否跨布局推导必要的恢复动作，避免逐项人工修补。[初始化副作用原型](../experiments/2026-12-23-init-effects.md)给出了第一组 CPU 验证和时间收益筛选。

**证据范围。** 本地 `25161ba` 与 h20 `0d2268b` 的 `ember/` 和 `runtime/` Git 树相同，两个目录均无未提交改动。计时来自各链接的历史版本，本次只复算记录和运行 CPU 检查。时间戳描述主机观测顺序，不能据此计算 GPU 内核重叠量。外部系统按论文和公开实现对照，未实际拼装。[简单预留](../experiments/2026-12-14-startup-counterfactual.md)及其与独立池的联合对照均已完成。当前证据支持这些冲突存在、Ember 已处理具体路径，尚不足以证明自动推导完整启动计划、机制首创或必须重写推理引擎。

[^image-load]: 本地原始数据见 `experiments/results/image-startup-20261215-bind/analysis.json`，计时定义见 `experiments/native_load_report.py#L22`。
[^prepared]: 本地探针结果见 `experiments/results/prepared-image-20261215/analysis.json#L331`，检查逻辑见 `experiments/prepared_image.py#L82`。
