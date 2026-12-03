# 共享 Graph Template → 各 rank 全模型绑定：缺口、推进与验收

日期：2026-11-30。状态：路线梳理完成，已通过[独立方案审查](reviewer-report.md)。本轮只做本地源码审计、外部 API 文档核对和文档维护；不恢复 GPU，不修改实现。以下阶段均为后续建议，不代表已获执行或 GPU 授权。

## 1. 要完成的目标与当前证据

目标是：对一个兼容的模型、TP 配置及 shape/算法族，从公共图结构和公共算子配方，加上每个 rank 当前进程的资源，构建完整本地 CUDA Graph/executable。非代表 rank 不需要自己的完整模型 capture，也不依赖此前为自己捕获的完整节点归档及其等价参数副本。

“一个模板”指同一兼容图在各 rank 之间共享；不要求 64 个 shape、push/pull 两种算法、不同 TP 宽度共用一个拓扑。每个 rank 仍有本地执行实例。“独立绑定”指本地资源解析与构图，不意味着可以跳过 peer exchange、collective 顺序和全组 Ready 协调。

当前证据分层：

- 已有指定版本模型证据：直接模板加载、六类算子调用级绑定（GEMM、clone、QK norm、RoPE、KV 写入、激活）、既有 Custom AllReduce 恢复。六类结果来自历史远端 summary，本轮未重新取回或复验。
- 已实现未 GPU 验证：一次遍历绑定器。`copy` 与 `linear` 适配器不可混用结果，详见 [checkpoint](../../../experiments/2026-11-30-operator-binding-checkpoint.md)。
- 尚未实现完整闭环：由单一代表模板直接生产各 rank 全模型绑定、完整生命周期及所有非代表 rank 的无旧归档路径。
- 尚无证明：上述新路径的实际模型净启动收益或稳态提升。既有 AllReduce 收益不记为模板收益。

建议分两级架构验收：M1 为至少一个非代表 rank、少量代表 shape 的全模型闭环；M2 为目标 TP4 的所有非代表 rank、全部 64 shape 与切换路径。M1 只证明最小可行性，不能对外表述为全部完成。

## 2. 缺口清单：不仅是剩余 kernel 参数

下表基于当前 dirty/未跟踪源码；详细定位见 [Runtime 审计](runtime-report.md) 与 [Integration 审计](integration-report.md)。

| 工作包 | 当前状态 / 隐藏依赖 | 需要交付的具体能力 | 主责与验收重点 |
| --- | --- | --- | --- |
| W1 模板生产与依赖清单 | `direct_template.create()` 仍从各 rank 完整图生成 rank 段，并复制辅助文件；候选仅擦除已覆盖参数 | 新生产入口只用代表结构、公共调用语义和显式资源/编译契约；所有字段、二进制、sidecar 有来源清单；旧全 rank 归档只允许作为隔离验证 oracle | Integration + Runtime；从生成到 LOAD 均不得消费目标非代表 rank 的旧节点/参数，不能改后缀绕过检查 |
| W2 Framework 显式资源准备 | 当前权重可命名，但激活/临时 buffer 仍借助原 capture 布局；固定 VMM 偏移只证明落在映射内 | 声明权重、KV、输入输出、临时张量、alias/stride、workspace 的逻辑身份、尺寸、生命周期和分配计划；当前 rank 物化并初始化 | Framework；资源来自当前声明，不能靠运行完整模型 capture 才发现；固定 VMM 可以保留，必须说明布局来源 |
| W3 完整计算调用配方 | 六类覆盖，RMSNorm/fused-add、attention/merge、embedding、all-gather、softcap 等仍不完整；不能按家族名单推算节点覆盖率 | 逐调用、逐字段建立有来源的配方，补算子 provider；attention 单独声明 plan、workspace、临时输出和 replay metadata | Framework + Runtime；未解释字段数量为零，in-place/alias 明确；每个实际节点都有责任方，未知类型拒绝 |
| W4 当前 rank 的函数与优化状态 | embedding/all-gather 有 rank 专属二进制；旧 binding 的函数身份仍来自归档 | 公共逻辑算子/编译规格映射到本 rank 编译缓存或当前模块；核对 binary、symbol、ABI、launch、cluster/PDL、tactic 及兼容身份 | Runtime + Integration；函数名相同不足以放行；不要求跨 rank 二进制相同，也不复制 rank 0 的函数身份 |
| W5 通信配方与注册 | TP4 pull 从 capture observation 取输入地址/次序，按旧 workspace 身份恢复；已合格的是原注册恢复路径 | 公共 collective 次序 + 当前 tensor/resource view → 本 rank 输入注册列表、表行及参数；重建 peer mapping、epoch/semaphore、push/pull workspace | Integration + Framework；表地址存在不等于内容正确；验证 peer 项、行覆盖、算法边界与失败撤销 |
| W6 完整图元数据 | 参数覆盖不等于重建输出 device/layout、事件、memset、所有依赖属性；声明式 `graph_template.py` 仍限 kernel | 将输出、事件 record/wait、memset 等纳入资源契约；保留完整 DAG、端口/类型/重复边、launch 属性；明确不支持节点 | Runtime；参数、函数、事件与输出均不透传旧 rank 状态；未知属性拒绝，格式改动有版本和 Python/C++ 一致性检查 |
| W7 构图与全组生命周期 | 一次遍历只支持唯一拓扑；现有 `validate_ready` 是数据一致性检查，不是分布式 barrier | 精确 call→nodes 映射、局部参数生成、实际 materialize/register/instantiate 完成后的组内 Ready 协议；失败超时、回滚和销毁顺序 | Runtime + Integration；不以枚举顺序猜 DAG；资源存活覆盖最后 replay；任一 rank 失败禁止整组服务 |
| W8 证明与成本观测 | 现有 `full_model_capture_calls=0` 为固定写入值；仅观察 LOAD 打开文件不足 | 全链路文件访问与产物 lineage、capture scope/调用栈、full-forward/lowering 计数、fallback 审计；服务器阶段计时与控制组 | Performance + Reviewer；证据不能由被测路径自行声明成功；准备/生成/注册成本不转移出计时边界 |

W2、W4、W5 是优先解除的高风险依赖；只继续增加容易算子的覆盖率，不能降低这三处不确定性。已有 attention 语义准备原型可复用，但它仍要求合格参考布局，且没有解释整个 attention 节点 ABI，不能当成 W2/W3 完成。

当前资源校验也有明确边界：call view 声明并检查 dtype/stride/extent，但资源字典本身没有完整 dtype/layout 一致性核对；generation 当前使用 PID，不能识别同进程释放后重建。新契约需要真实资源代次及 storage/view 合法关系。当前 `_owners` 通过进程常驻列表保活局部 graph、stream、tensor/model，也不能替代有界 teardown。

## 3. 建议的数据和生命周期契约

本节是设计提议，不是现成 API；先固定责任，再按任务包分配代码所有权。

| 逻辑对象 | 最小内容 | 提供方 → 消费方 |
| --- | --- | --- |
| 公共模板与调用配方 | 完整 DAG/边属性、call ID、逻辑算子、shape/算法族、ABI/variant 约束、资源引用、输出 schema、collective 次序、来源身份 | 代表 rank / 导出器 → 各 rank Runtime |
| 本地资源目录 | resource ID、owner/group/generation、dtype/layout/stride、extent/alias、实际地址、初始化状态、持有者与释放时机 | Framework / communicator → Runtime |
| 本地内核目录 | 逻辑算子到当前 binary/module/function 的映射、ABI、编译和 tactic 身份、launch 属性、生命周期 | 编译/算子适配器 → Runtime |
| 本地绑定结果 | 完整参数与非 kernel 字段、资源引用、函数身份、模板身份、节点覆盖和来源证明；本地 graph/exec 句柄不外传 | Runtime → Integration |
| 全组就绪记录 | rank 集合、模板与版本、shape/算法、collective 次序、group/generation、资源注册结果、实际实例化结果 | Integration 的各 rank → coordinator |

初始化顺序建议为：

```mermaid
flowchart TD
    T[公共模板与配方] --> K[核对版本 ABI 和兼容族]
    K --> R[各 rank 物化模型与临时资源]
    R --> F[解析本地函数和算子工作区]
    F --> C[交换通信资源并注册输入表]
    C --> B[完整本地绑定与实例化]
    B --> G[全组 Ready 验证与失败处理]
    G --> P[每请求更新 metadata 和 plan]
    P --> X[本地 Graph replay]
```

实际可重叠部分由依赖决定；上述是前置条件，不强制每阶段全局串行。可用地址与初始化完成必须分别记录。Attention 的静态 wrapper/实现选择、构图需要的规划状态和每请求 plan 必须分清：不能假定保存 `_plan_info` 可迁移，也不能假定所有 launch 标量随新 metadata 自动变化。通信注册完成与实例化的具体先后由后端约束定，但在 Ready 前两者必须可证实完成。

不把本轮变成通用 Resource Manager 或重建完整 TP 引擎。先在已有 SGLang/Foundry 固定基线上建立可复用的 Framework/Runtime 契约，随后评估接入 Ember 自有引擎；后者当前不是原生 TP4。

## 4. 阶段与明确出口

### S0：冻结事实、覆盖清单和证明协议（CPU）

- 输入：当前工作区、checkpoint、已有归档 fixture 和基线记录。
- 交付：源码/dirty 补丁/构建/overlay/归档身份表；按 shape、节点类型、调用族、参数字段、函数、输出、事件、sidecar 分类的覆盖和来源矩阵；完整成本边界与审计规则。
- 当前能做：本地 schema/源码核对。远端完整 summary、provenance 和版本身份仍是待取证项，后续单独只读取回，不需要启动 GPU。
- CPU 出口：每一类旧依赖都有替代 provider、所有者、生命周期和验证方法；原始数据未取回时不声称已经完成精确 64-shape 节点清点。
- 反证/停止：如果关键 ABI 只能靠猜指针或逐节点手改，保留失败原因，改调用/编译接口或缩小受控路径；不机械扩覆盖率。

### S1：先拆资源和元数据依赖，再补完整绑定（CPU 实现与验证，待继续授权）

- 前置：S0 的边界与格式契约经主 Agent 确认。
- 顺序：先确定 W2/W4/W5 provider；随后补 W3 的剩余算子与 W6；最后 W1/W7 整合。不同文件任务可并行，同一共享接口先定契约。
- 交付：代表模板生产入口、显式分配/初始化计划、计算和通信 provider、本地 kernel registry、非 kernel 绑定、Ready/失败状态机、来源验证器。
- CPU 出口：合成及已有 fixture 验证全字段覆盖、rank/owner/generation/ABI/variant 错误拒绝、alias/越界检查、缺 plan/表项拒绝、DAG/PDL 与事件次序保真；Python/C++ 格式往返与版本拒绝一致；模拟缺 rank、错误 collective 顺序及失败回滚。
- 旧归档禁用测试：新生产入口和 LOAD 依赖图无非代表旧节点输入；合成数据不代表真实模型全覆盖。测试应对资源映射做可控变更以排除硬编码，若阶段明确只支持固定 VMM，检查不匹配会拒绝，不能宣称任意地址重定位。
- 一次遍历：保留 `copy` 合格基线；对新算法检查唯一拓扑假设、node/call 匹配及完整边属性。非唯一时拒绝或采用有语义的映射，不按 CUDA 枚举顺序排序猜测。其性能优化不是架构闭环的前置必要条件。
- 边属性验收要区分调用内部子图与完整模型 DAG：局部 lowering 图省略了未参与的模型节点，不能强求它与全图边集合相等。验证 call 内部子图及跨 call 连接映射；如果 rank 特化改变拓扑，拆分兼容模板族或明确变体，不能继续只 patch 参数。
- 出口标签：仅“CPU 路径已实现/验证”，不写“模型通过”。

### S2：最小全模型无旧归档证明 M1（GPU，仍暂停）

- 启动前：明确恢复授权、核对并取回证据、成功预约；Performance 为唯一 GPU 负责人。若采用 `linear`，先用原六类覆盖做独立正确性门槛，失败则保留 `copy` 并重新判断成本，不把旧结果借给新代码。
- 范围：Qwen3-32B BF16 TP4 固定版本，至少 rank 1 不做完整模型 capture，不持有自己的完整节点/参数归档；先 batch 1（push）和 39（pull）。全部 rank 参与真实模型通信，目标 rank 走新全模型绑定；其余 rank 暂用合格路径时明确是混合阶段。
- 单一主变量：目标非代表 rank 的绑定来源由旧归档改为公共配方+当前资源；模型、输入、算法选择和 runtime 版本保持一致。若基线无法同版本建立，先解决该问题。
- 证据：新候选从干净目标目录生产，原非代表归档及派生全节点参数不可访问；生成器和服务所有子进程文件访问、capture scope、资源初始化、fallback、collective trace、Ready 记录齐备；受控完整 token/EOS/实际 shape 与合格参考一致。
- 代表 rank capture 中含 collective 时，其他 rank 必须按定义参与 eager/对应调用；不能让代表 rank 单独 forward 然后等待不存在的 peer。为资源准备所做的模型执行必须显式计数，不能把成本藏到预热。
- 出口：两个算法族的少量 shape 上达成 M1；不代表 64 shape、全部非代表 rank、净收益已经通过。

### S3：全部目标 rank、全部 shape 与生命周期验收 M2（GPU，仍暂停）

- 前置：M1 正确且审计没有旧归档旁路。
- 扩展：rank 1–3 均无完整 capture/旧节点归档；rank 0 导出共享模板后也通过相同绑定接口构建本地实例。覆盖 64 shape、38/39 边界、64→38 切换，以及 batch 8 的已知 cuBLAS memset 变化。
- 正确性：沿用受控参考入口，至少复现此前 308 请求、18,100 输出 token、26 EOS 的矩阵，并检查实际执行 shape/派发；计数相同本身不等于完整输出相同。分别报告 64 shape 构建覆盖与真实服务执行覆盖，缺少的 shape 用预先定义的受控输入补齐，不能靠构建成功代替执行。
- 生命周期：新进程重启，当前 communicator/generation 重建；未注册 peer、过期资源、错误 variant/ABI、缺 rank 与初始化失败可观察地阻止服务并清理本任务资源；验证最后 replay 完成后才销毁。若支持同进程重建/重绑，必须测试新 generation、旧绑定拒绝及资源回收；若首版不支持，入口明确拒绝并写入兼容边界，不以 PID 作为重建代次证明。
- 出口：生产→新进程 LOAD→服务全链路无目标非代表 rank 的旧节点依赖，所有节点/参数/辅助资源可追溯，全部目标 rank 模型验证通过。仅到这里才称“固定配置的各 rank 全模型绑定完成”。
- 扩展模型/TP 宽度另列后续任务，不能从这个固定配置外推。

### S4：实测净收益与是否继续投入（GPU，仍暂停）

- 前置：候选正确性已通过且实现冻结，Reviewer 核对原始证据。
- 对照：同版本、同算法的普通 Foundry binary/template LOAD 为主基线；既有直接模板路径用于定位增量；原生模型作参考。初次 SAVE/模板生产也单独比较全 rank capture 与代表模板生产，不把离线成本消失当作事实。
- h20 单调时钟记录：准备/编译、调用 lowering、通信注册、bind/build/instantiate、等待、全组 Ready、首请求完成；同时记录 GPU 同步或 CUDA event 区间。主指标为并行墙钟，rank 时长之和仅表示工作量。
- 性能程序先做小规模交替配对（例如 ABBA），分别报告准备成本、启动到 Ready/首请求、TTFT/TPOT/吞吐、显存/RSS 和实际算法；冷/热缓存、诊断开关、编译缓存、归档生成是否计入均一致并披露。审计运行与无诊断性能运行分别记录同一候选身份。
- 延用现有投入门槛：端到端至少节省 0.5 s，或预先指定关键图准备阶段至少减少 15%，且配对波动足够小；阶段达标不能冒充端到端达标。稳态回归容忍范围须在实验任务中根据基线波动预先固定，不看结果后改门槛。
- 若无净收益但 M2 成立，可将结论限定为架构机制，另议第二配置验证；若成本只是转移到 lowering/编译或出现明显稳态回退，停止当前性能路线。归档压缩与既有 AllReduce 收益单独归因。

## 5. 如何证明“无完整 capture”，避免换一种形式保留依赖

1. 同时审计模板生产、候选准备、各 rank 启动/LOAD；不能只在最后一步删 `.cugraph`。非代表 rank 的旧 `.erb` 全参数、复制节点 JSON、旧通信输入地址列表、旧输出/事件表都要按内容和来源判断。
2. 允许模型权重、公共结构、独立编译 binary/cache、声明式布局与当前资源。编译或布局材料若实际只能从该 rank 的完整 capture 提取，仍算未解除的依赖，必须列出。
3. 区分完整模型 forward capture、算子调用 lowering 的局部 capture、普通 eager 资源准备。局部库 capture 可作为受限后端手段，但必须记录范围、调用次数、生成节点和耗时；不能把完整模型算子串起来重新 capture 后只改名称。若执行工作几乎没有减少，只能报告减少了上层 capture 依赖，不能宣称减少 GPU 工作。
4. 被测代码写死的零值、仅 `materialized=0` 或“没有 fallback”日志均不足以证明。采用外部文件访问记录、CUDA/框架 capture 入口观测和禁用原归档的隔离运行，并核对派生材料 provenance。具体观测工具在 S0/S1 定义，覆盖所有子进程；不为观测破坏性能对照。
5. 覆盖分母使用同一版本、同一 shape 集合的实际全图清单；不能把六类 47,168 节点与其他旧记录总数直接相减，当成精确剩余工作量。

## 6. 分工与优先级

下一轮最值得启动的是 S0 收敛与 S1 的契约设计，不是一次发出七类算子的实现任务：

- Framework：W2 资源声明与 attention 计划边界，并给出剩余算子的语义输入输出；先解决分配/alias 与 plan 来源。
- Runtime：W4/W6 及绑定完整性；跟 Framework 对齐后实现 provider 消费端。一次遍历优化独立验证，不能占据全部主线。
- Integration：W1/W5/W7，明确公共模板生产、通信注册和全组 Ready 的流程；先找出所有旧 sidecar 依赖。
- Reviewer：在契约定稿、M1、M2、收益结论处分别核验原始证据和替代解释，不修改被审实现。
- Performance：先编制 W8 证明与服务器计时方案；仅在用户恢复 GPU 后管理预约、作业和清理。

通常只同时安排 2–3 个有独立写入边界的任务；具体文件所有权在实施任务包中分配。当前共用目录含重要未提交成果，不直接切新 worktree 假定它会继承。

停止规则：同一假设连续两次失败且无新信息即停；每个阶段出口复评继续/调整/放弃。高风险 provider 不成立时，不用更多低风险算子覆盖掩盖问题；必要时转向受控模型路径，但明确原 SGLang 全模型目标未完成。

## 7. 证据与核验边界

- 本地分支 `feature/cross-rank-graph-template`，HEAD `7d20f76c7e342db1acba2304c2a3660bff3409ce`；开始时 7 个跟踪修改、39 个未跟踪文件；本轮实现文件不变。
- [当前状态](../../status.md)、[接口契约](../../interfaces.md)、[可行性与已有停止结论](../../../strategy/cross-rank-graph-template-feasibility.md)、[通信恢复契约](../../../experiments/sglang-communication-resource-contract.md)、[attention 资源准备的负结果](../../../experiments/2026-11-29-h20-semantic-decode-resources.md)。
- [CUDA Graph API](https://docs.nvidia.com/cuda/archive/13.0.3/cuda-runtime-api/group__CUDART__GRAPH.html)：已核对 `cudaGraphExecUpdate` 的函数 context 约束，以及 `cudaGraphGetEdges` 的端口/边数据查询；这支持本地实例与完整边属性的设计边界，不证明本项目当前二进制能力。页面标题实际显示 Toolkit v13.0.2，不能仅从 URL 推定运行版本。
- [FlashInfer attention API](https://docs.flashinfer.ai/api/attention.html)：当前公开文档显示 0.7.6，`plan()` 创建辅助结构并先于 `run()`，且不能放在 CUDA Graph 内；只作生命周期设计交叉核对，不据此把当前远端已验收 fork 升级或假定内部 `_plan_info` ABI 相同。
- 本轮未运行模型、GPU、CPU 回归测试或远端取证；文档结论来自源码与历史记录。本轮完成的是路线梳理，不是 S1–S4 的实现或验收。
