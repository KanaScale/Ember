# 跨 rank Graph Template：可行性、收益与实施决策

日期：2026-11-29。基于现有 H20 / Qwen3-32B BF16 / 固定 SGLang TP4 归档与启动日志；本轮只运行 CPU 分析，未申请 GPU、未修改已验收归档。

后续实施状态：`feature/cross-rank-graph-template` 分支已实现语义模板核心和[双 GPU 受控验收](../experiments/history.md#2026-11-29-h20-rank-template-proof)，并完成 [Qwen3-32B TP4 capture-backed 归档桥接实验](../experiments/history.md#2026-11-29-h20-foundry-template-model)。真实模型输出/实际形状通过，但还原加启动由 36.18 s 增至 47.97 s，未取得吞吐收益；该展开路线停止性能优化。整模型语义资源绑定及减少非代表 rank capture 仍未完成。下文保留实施前的评估依据，不将阶段 C 的中间验收当作最终架构验收。

最新进展：[C++ Runtime 直接消费公共段与 rank 绑定](../experiments/2026-11-29-h20-direct-template-runtime.md)已完成真实 TP4 模型验收，没有再展开旧图。相对同源码普通加载，binary-only 归档减少 18.9%；启动观测小幅改善 0.214 s，但图解析阶段更慢，未形成稳定净性能收益证据。保留直接消费作为下一阶段基线，最终语义绑定与减少 capture 的验收门槛保持不变。

资源准备推进：[FlashInfer decode 语义准备实验](../experiments/2026-11-29-h20-semantic-decode-resources.md)已在真实模型消除每 rank 64 次初始计划，当前资源检查和完整输出通过，但启动 ABBA 未显示净收益。该接口只覆盖框架资源准备，不覆盖整个 Graph 的 kernel 参数 ABI；“至少一个非代表 rank 无完整 capture/节点归档生成绑定”的最终门槛尚未达到。停止该小优化的调参，下一项应从算子/编译器调用层获得参数来源。

## 1. 决策

**推进一个有边界的架构原型，目标是把 Graph 程序描述与 rank 的资源绑定分离；暂不投入大型跨进程构建服务，也不承诺启动倍速。**

现有证据支持“公共描述 + rank 绑定”可以表达这组图。新的离线分解已经逐项还原 4 rank × 64 张图的 JSON 与完整依赖边。但这还不是可运行的模板 LOAD，更不是“只捕获一个 rank”：目前绑定仍从全部 rank 的旧捕获提取。

真正值得进入 Ember 的增量应是：框架显式提供当前 rank 的资源、内核变体和参数，使 Runtime 能从同一份描述构建本地 Graph，逐步减少非代表 rank 对完整 capture 副作用的依赖。该方向需要端到端验证，不能以文件压缩或新的通信开关代替。

近期收益判断：**描述层复用有证据；当前负载的纯 LOAD 构图加速空间很小；减少 capture 和逐形状准备的收益尚待证明。** 将这三件事分别验收。

## 2. 已确认的技术前提

### 2.1 结构可以共享，绑定不能照搬

[前次完整结构审计](../experiments/2026-11-29-h20-tp4-rank-structure.md)已确认四 rank 同名 64 张图的节点序列、完整依赖边一致，包括 PDL 端口、边类型和重复边。每 rank 共 72,131 个节点、72,067 条边。

仍存在明确差异：embedding / all-gather 的内核二进制身份、通信与计算节点的参数字节、输出设备号。因此模板不是“rank 0 的图文件”，而是结构、属性与一组待绑定的位置。此次完整分解的差异位置统计为：

| 变化字段 | 跨 rank 变化位置的并集 |
| --- | ---: |
| kernel binary hash | 128 |
| kernel 参数 `value_hex` | 45,122 |
| 输出 device index | 64 |
| 合计 | 45,314 |

这个并集不同于逐 rank 差异次数之和。参数字节原样保留，没有按数值范围猜测指针、清零或改写。

**相同字节也可能需要绑定。** 例如各 rank 恰好使用相同虚拟地址，不代表该地址在其他布局或新进程中是一个永远有效的常量。因此差分只能证明可分解，不能自动生成完整的语义绑定协议。

### 2.2 必须明确相对 Foundry 的增量

实际 TP4 overlay 的 `foundry/graph.py` 已有 `save_graph_manifest`、`start_graph_builds` 等机制。已保存启动日志确认每个 rank 的 64 张图使用 **9 templates + 55 members**，并为成员构建本地 executable。现有能力是进程内、跨 shape 的模板复用。

候选增量是增加 rank 这一维：同一程序描述由多个 rank 绑定，且把需要的资源准备显式化。不能把 Foundry 已有模板分组、后台 pipeline 或原生参数更新重新命名为 Ember 贡献。跨 shape 分组和跨 rank 分组是两个维度，不假定全部 batch 或 TP2/TP4 能共用同一模板。

读取的 `pr_exact_20261118` C++ / 设计文档用于了解构建接口；其 Python 文件与 TP4 实际 overlay 哈希不同，**没有把这个源码快照当作已测二进制的等价源码**。本报告的成本数字来自实际旧实验日志，Python 计时语义来自实际 overlay。后续改 Runtime 前须另行固定可重建源码与二进制对应关系。

### 2.3 共享的是描述，各 rank 仍需本地实例

CUDA Graph Update 对内核所属 context、memcpy/memset 的设备和 context 有约束，不能用一次 Update 将已有执行对象变成另一个 rank/context 的执行对象。[NVIDIA CUDA Graph API 文档](https://docs.nvidia.com/cuda/archive/13.0.3/cuda-runtime-api/group__CUDART__GRAPH.html)

据此，本方案按各 rank 创建本地 Graph / executable 设计，共享不含本地 CUDA 句柄的描述。`cudaGraphClone` 也不应被当作跨进程 Graph 的导出/导入协议。仍须分别创建本地函数、event、allocator 布局和通信资源，不能预期直接省掉四分之三的 executable 显存或 GPU 工作。

## 3. 本轮新增的 CPU 证据

[`evaluate_rank_template.py`](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/evaluate_rank_template.py)读取现有归档，检查 binary/JSON 节点身份与完整 DAG，然后将同名图分解为公共记录和每 rank 的变动值。它覆盖所有 JSON 字段，并额外包含 binary 完整依赖边；逐 rank 还原后的规范化 JSON 字节完全一致。

| 同信息口径 | 原始独立描述 | 公共记录 + 绑定 |
| --- | ---: | ---: |
| 规范化 JSON + 完整依赖边 | 598,408,696 B（570.69 MiB） | 185,611,963 B（177.01 MiB） |
| 同名 rank 组联合 gzip | 36,957,241 B（35.25 MiB） | 5,883,085 B（5.61 MiB） |
| 同名 rank 组联合 zstd，`-3 --long=25` | 5,248,456 B（5.01 MiB） | 2,296,250 B（2.19 MiB） |

未压缩描述减少 **68.98%**；上述 gzip 口径减少 **84.08%**。其中公共 skeleton 与 slot 表约 136.59 MiB，四 rank 绑定合计约 40.43 MiB。按图分别压缩原描述的 gzip 结果约 36.96 MB，与组内直接联合 gzip 相近。

为避免 gzip 小窗口造成误判，追加一次 `zstd -3 --long=25` CPU 对照。普通联合压缩已把同信息描述降到 5.25 MB，模板再降到 2.30 MB，减少约 **56.25%**，但绝对只差 **2.95 MB**。这削弱了“为了节省存储而建设大型模板框架”的动机；不能只展示 69% 未压缩降幅。对照以同名图的四 rank 为组，没有探索全部 shape 的联合压缩或最优 codec，不声称优于所有普通压缩方案。[zstd 完整记录](../../experiments/results/h20-2026-11-29-rank-template-evaluation/factorization-zstd.json)

这些数字只评价描述表示。它没有重写或加载 `.cugraph`，没有移除旧 JSON/binary 双份表示，没有包含一个可部署格式的所有索引、兼容性和 kernel 包；不能拿 177 MiB 直接替代 832.57 MiB 的完整 archive，也不能把压缩比例换算成启动加速。没有测实际 LOAD 的 RSS 或反序列化峰值。

数据：[完整分解结果](../../experiments/results/h20-2026-11-29-rank-template-evaluation/factorization.json)。测试覆盖二进制身份和不透明参数保留、绑定数量/类型错误、对象 schema 变化；同时复用现有 DAG 的 PDL、损坏与环检查，六项 CPU 测试通过。

## 4. 预期收益：必须按关键路径计算

从两次已完成的 TP4 restored LOAD 中提取四 rank 的日志。原始行、日志哈希与分析结果在 [startup-costs-detailed.json](../../experiments/results/h20-2026-11-29-rank-template-evaluation/startup-costs-detailed.json)，入口为 [`analyze_rank_template_costs.py`](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/analyze_rank_template_costs.py)。没有把不同 rank 的墙钟时间相加。

| 已有阶段 | 8 个 rank 样本范围 | 对模板的含义 |
| --- | ---: | --- |
| Phase 1 解析 64 张图 | 10.1–10.6 ms | 即使完全消除，端到端也很小；不能用 JSON Python 解析时间替代已有 binary loader |
| Phase 2 构建 | 289.5–296.2 ms | 已有 9 模板；进一步共享描述不消除本地节点创建、参数绑定与实例化 |
| instantiate 线程 busy | 256.3–261.2 ms | 是日志记录的线程忙碌时间，不能直接等同纯 CUDA API 耗时，也不能与其他阶段相加 |
| Foundry restore 工作 | 0.304–0.312 s | 包括 builds 与其结束后的 allocator/output handover |
| LOAD 中框架 capture loop | 1.835–1.850 s | 这是初始化循环，不代表重新 GPU capture |
| 其中逐 shape 准备 | 1.832–1.846 s | warmup、metadata、buffer/pool 等，与后台构图重叠，不能与 restore 相加 |
| 完整热缓存首请求完成 | 中位数 35.059 s | 来自此前两次进程重启，不是本轮模板测速 |

若做一个极其乐观、仅消除 restore 本身且不影响其他阶段的估算，0.312 / 35.059 也只有 **0.89%**；实际构建与框架准备重叠，关键路径收益可能更低。这个比例是该局部阶段的成本参照，不能覆盖更改全局初始化带来的间接效应。

逐 shape 准备约占同一完整时间的 **5.3%**，但模板本身不等于能消除这部分：其中可能包含必要的通信、分配、metadata 与资源初始化。需要显式准备协议和关键路径测量，不能把 1.846 秒全部登记为预期收益。

| 收益方向 | 当前判断 | 后续必须测什么 |
| --- | --- | --- |
| archive 分发/描述内存 | 有明显冗余；普通压缩可能已覆盖一部分 | 相同信息下的强压缩 binary 基线、读入/解码、真实 RSS，不能只比较未压缩 JSON |
| LOAD 启动 | 纯结构构建收益预计有限，当前不值得重写大型构建器 | 每 rank 的 parse/bind/build/instantiate、等待和全组 Ready 关键路径 |
| SAVE / 初次建图 | 有减少重复记录与捕获的潜力，但没有量化收益 | 各 rank 实际 capture 次数、总 CPU/GPU 工作、并行墙钟及资源准备成本 |
| 稳态吞吐 | 默认预期与原生本地 Graph 相同，不以提高吞吐作为动机 | 禁止新增每 token 绑定/IPC；检查 TPOT、吞吐及切图回归 |
| 资源生命周期和可维护性 | 是主要架构假设 | 非代表 rank 是否能不依赖完整 capture 生成绑定，新增算子是否无需逐节点手工修补 |

四 rank 的 capture 本来可以并行。即便少做三个 rank 的记录，总工作下降也不等于墙钟变成四分之一。更不能用原生 capture 相对 Foundry LOAD 的已有差额，宣称跨 rank 模板的新增收益。

## 5. 原型应包含哪些架构边界

先只设计以下三个对象，不扩展模型、调度器或通用 Resource Manager：

| 对象 | 内容与责任 |
| --- | --- |
| `GraphTemplate` | 完整 DAG/PDL、节点类型、内核逻辑身份及变体约束、参数 ABI/尺寸、launch/cluster 属性、输出 schema、绑定位置和兼容性键；不含当前进程句柄 |
| `RankBinding` | rank/group 身份、本地内核二进制变体、逻辑资源 → 当前地址/范围、标量、event、输出 device；由框架提供语义、Runtime 验证和解析 |
| `DistributedGraphPlan` | 各 shape/算法的 template 选择、各 rank collective 顺序和契约、准备/绑定/Ready 的组内一致性；某 rank 失败则整组不进入服务 |

```mermaid
flowchart LR
    T[公共 GraphTemplate] --> V[校验完整结构与兼容性]
    B[各 rank 的当前资源与 RankBinding] --> V
    V --> L[各 rank 的本地 Graph 实例]
    L --> R[全组 Ready 后执行]
```

Framework 负责模型、资源所有权和通信准备；Foundry 继续负责 VMM、kernel binary 加载、CUDA 节点创建和实例化。可复用其已有进程内模板构建器，不再造底层 CUDA Graph Runtime。

必须保留的约束：

- 兼容性键不能仅用函数名或现有粗粒度 `topology_key`；完整 DAG、cluster 属性、内核变体及 ABI 必须可核对。TP4 的 38→39 算法边界不能靠参数差分强行合并。
- 所有地址类资源都需要语义，即使四 rank 的值相同。优先使用 `resource_id + offset + extent + owner/group`；无法解释的 opaque 字节可用于离线还原，但不能自动获得“可跨进程重新绑定”的资格。
- cuBLAS 的打包参数中存在尚未解释的差异；先按实际 ABI/资源来源核查，不能凭 64 位数值猜指针。若无法可靠绑定，就明确保留捕获要求，不能静默复制 rank 0。
- 通信 peer mapping、epoch、输入表注册继续使用当前进程资源。保存的 IPC/VMM 句柄不能成为模板常量。
- capture/warmup 可能需要所有 rank 参与 collective。不能只让 rank 0 运行 forward、其余 rank 什么也不做；必须设计等价参与方式，并保留 capture 对算法选择和注册的影响。
- 新版 C++ 源码不直接加载旧版通信归档。先有可重建的同版本基线，再在隔离环境扩展。

## 6. 实施顺序与停止条件

### A. 表示与成本评估——本轮完成

完成 TP4 全 256 图的离线分解/还原、强压缩对照和既有启动成本提取。该结果证明表示可行，不把分析脚本称为 Graph Template Runtime。

### B. CPU 语义绑定原型——下一项工作

先选 TP4 batch 1（push）与 39（pull）两张代表图，建立参数分类和资源依赖表；覆盖 embedding、GEMM、Attention、通信等节点，而非只处理 AllReduce。为模板、绑定、组内计划建立小型可验证的数据接口，并能报告未覆盖字段和来源。

通过条件：每个绑定有类型、大小、来源、所有者和恢复动作；错误 rank、缺失资源、不同二进制/ABI、PDL 变化会明确拒绝。输出应能指出哪些绑定可由当前初始化直接生成、哪些仍依赖旧捕获。**如果只得到任意 JSON patch 列表，不算完成这一步。**

完成一次完整分类后决定：若关键 opaque 参数仍必须逐节点手工猜测，停止该路径的免捕获承诺，记录具体缺口；不把相同问题换个 kernel 反复尝试。必要时选择具有明确参数接口的受控模型执行路径验证架构，而不是继续扩展 SGLang 私有补丁。

### C. 最小可执行模板——B 通过后再用 GPU

在隔离 Runtime 适配器中，从公共模板和 rank binding 生成各 rank 本地 Graph。第一轮限定现有模型/版本与少量 shape，先验证两个代表图，再覆盖 38/39、64→38 的真实切换。普通 Foundry 恢复、模板恢复与对应原生输出作为基线；核对完整 token/EOS、实际 shape、通信派发和图数量。GPU 前给出明确的超时、清理和释放方案。

第一轮允许从旧归档提取 binding 来检验运行路径，但必须标注“仍依赖全 rank capture”。这只是中间验收；最终架构验收要求至少一个非代表 rank 从显式资源准备生成绑定，不再读取其完整 Graph 节点归档，也不靠其完整模型 capture 获取同一信息。

### D. 价值验证——避免把重构当成收益

正确性通过后才做少量交替测量，计时全部在 h20。与已有 Foundry binary/template 路径比较，不使用逐图重建的弱基线。

- 若追求当前负载的启动优化，预先采用 **端到端减少至少 0.5 s，或关键图准备阶段减少至少 15%** 作为值得继续投入的工程门槛，并要求配对波动足够小；这是决策门槛，不是已实现或统计显著性的保证。
- 若启动收益不大，但确实消除了非代表 rank 的完整 capture，并以同一绑定接口覆盖多个算子家族，可继续作为架构机制研究；仍需第二个 TP 宽度/配置验证。TP2/TP4 不算两个独立通信子系统。
- 若最终仅为压缩归档、保存全部 rank 的原样参数，且没有强压缩/内存/分发或执行生命周期的增量收益，则采用普通压缩，不继续打造模板框架。
- 若新增绑定进入稳态执行、出现明显性能回退或需要大量私有算子特例，先否定当前设计，不扩大模型与 batch 矩阵掩盖问题。

## 7. 本轮边界与复现

本轮没有实现跨 rank CUDA 执行对象共享，没有减少实际 capture，没有测模板 LOAD 启动或吞吐。TP2 未运行本轮分解，其结构共享仍需单独核验。

在现有 archive 主机上、无需 GPU：

```bash
python -m experiments.evaluate_rank_template /path/to/tp4/archive \
  --output /new/path/factorization.json
python -m experiments.evaluate_rank_template /path/to/tp4/archive \
  --compression zstd --output /new/path/factorization-zstd.json
python -m experiments.analyze_rank_template_costs \
  /path/to/restored-load-0/server.log /path/to/restored-load-1/server.log \
  --output /new/path/startup-costs.json
python -m unittest tests.test_rank_template_evaluation tests.test_rank_archive_structure -v
```

评估耗时包括分解、验证和压缩，不能作为 LOAD 耗时。首次 gzip 分析约 146 秒，无 GPU 进程；原始输入未更改。大窗口压缩结果与最终判断已一起归档，本轮不继续扫描压缩算法或参数。
