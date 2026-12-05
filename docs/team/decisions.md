# 架构决策记录（精简 ADR）

每条记录区分已采纳、受限实现和待验证。新增/替代决定写明原因、代价、证据与替代关系，不修改历史事实。日常局部修复无需一条 ADR。

## ADR-001：主会话统一决策，专家临时参与

- 日期 / 状态：2026-11-30，历史采纳；已由 ADR-008 取代。依据当时用户提供的《多 Agent.md》《多 Agent.txt》及建设请求。
- 决策：主 Agent 维护全局上下文、契约和 canonical 项目文档；专家持有任务必需上下文、明确文件所有权，在报告阶段写文档并返回结构化摘要。研究和审查尽可能独立于实现。
- 原因：减少主会话实现负担，同时避免接口漂移与大段临时上下文回灌。
- 代价：需要任务包与报告；简单任务不强制拆分。隔离 worktree 不能代替接口协调，专家角色也不等于文件系统权限。
- 历史落实：原协作流程、任务模板和角色配置已封存于本地 `archives/multi-agent-team-2026-11-30.zip`；当前入口为[单会话说明](README.md)。

## ADR-002：Runtime 直接消费共享结构与本地绑定

- 日期 / 状态：2026-11-30 归纳；直接消费已实现，整模型免 capture 尚未完成。
- 决策：保留共享结构与 rank 参数分离，用当前进程资源语义生成参数；不以展开旧完整归档作为最终执行路径。
- 原因：单纯归档压缩不足以减少恢复开销；固定地址与完整旧参数不能表达资源生命周期。
- 代价：需显式 ABI、内核变体、workspace、attention plan、通信和事件契约；不能仅复制代表 rank 的参数。
- 证据：[直接模板实验](../experiments/2026-11-29-h20-direct-template-runtime.md)、[算子绑定 checkpoint](../experiments/2026-11-30-operator-binding-checkpoint.md)。验收仍以 [可行性门槛](../strategy/cross-rank-graph-template-feasibility.md) 为准。

## ADR-003：以同机正确性和端到端证据决定收益

- 日期 / 状态：2026-11-30 归纳，沿用用户此前明确要求。
- 决策：计时在服务器执行并落盘；先受控完整输出验收，再做相同配置的对照；分别记录归档/准备/绑定/恢复/首请求与稳态指标。多 rank 使用并行墙钟，避免把工作量求和当启动成本。
- 原因：SSH 转发的事件批量到达曾污染客户端 TTFT/TPOT；局部阶段缩短也可能被额外绑定成本抵消。
- 代价：每轮需要版本身份、阶段边界和原始证据；不能以少量噪声波动当收益。
- 证据：[同机计时记录](../experiments/2026-11-28-h20-sglang-clock-and-server-timing.md)。

## ADR-004：当前资源 provider 与 CPU 程序契约独立于已验收 GPU 路径

- 日期 / 状态：2026-11-30；三个 provider 和 CPU 集成机制已实现/CPU 验证；真实模型后端待接入，非 GPU 已验证能力。
- 问题：旧完整归档既携带参数，也隐含分配、函数和通信注册副作用；仅替换参数无法清除非代表 rank capture 依赖。
- 决定：用共同 `BindingScope` 固定资源代次，由 ResourceCatalog、KernelRegistry、CollectiveBinding 接收当前 provider 回执；整合到显式 CPU ProgramTemplate/BoundProgram，再经 backend 事务完成 materialize，最后全组核对模板和完整 collective 配方。CPU mode 与 CUDA mode 分开。
- 替代选项：不继续把旧 `.erb` 作为默认参数底稿，也不立即修改已验收 `.ert`/C++ reader 以假装后端已具备完整语义。已有路径保留为合格基线。
- 契约影响：generation 不采用 PID；同 scope 不代表不同 catalog 的资源等价；清理失败保留 ownership 并可重试；当前 opaque/未覆盖字段明确不支持。完整接口见 [interfaces](interfaces.md)。
- 代价：新增 provider 和 CPU 配方需要真实模型/Foundry 后端适配；回执不是外部观测，CPU 测试不证明实际 allocator/函数/IPC 有效。
- 验证 / 撤销条件：86 项 CPU 相关测试、独立审查通过；若真实 provider 仍只能从非代表完整 capture 导出所需状态，不能宣布闭环，需调整来源接口。事件/allocator/generator 及完整模型 ABI 尚待完善。
- 证据：[S0/S1 整合验收](tasks/2026-11-30-s0-s1-cpu-binding/integration-result.md)、[独立审查](tasks/2026-11-30-s0-s1-cpu-binding/reviewer-report.md)。

## ADR-005：代表图只供结构，原生 pull 注册使用整组生命周期

- 日期 / 状态：2026-11-30；契约已采纳，真实 Foundry/CUDA 接缝仍未实现或验证。
- 问题：member JSON 在 64 图中的 55 图省略依赖边，旧 `.ert` 仍携带目标 rank 捕获参数；固定 SGLang 原生注册没有现有 CPU `CollectiveBinding` 假定的逐事务撤销 API。
- 候选方案：继续从目标 rank 旧节点归档读取参数；把原生接口包装成有 rollback 的单次事务；或者显式使用代表二进制结构与当前资源，失败时整组废弃 communicator。
- 决定及理由：公共 DAG/PDL 和完整属性仅从合格代表 `.cugraph` v2 或等价显式生产者获取；目标 rank 参数、函数、输出与资源由当前 provider 生成。原生 TP4 pull 先采用新建 communicator 的整组一次性注册，预检所有 rank 后再进入原生 collective；任一方失败则整组 abort、drain/destroy 后重建，不复用部分表。当前 `CollectiveBinding` 逐事务协议不假冒原生能力。
- 契约影响：代表文件只作结构输入；未知 flag、缺边、属性不足、rank-local ABI 缺项一律拒绝。通信必须在 capture scope 退出后注册，且所有 rank 参加相容序列。CPU 组门禁不代替 transport/barrier/native cleanup。
- 代价：需新的 Foundry producer/backend 与当前函数、VMM、allocator/generator/output/attention provider；整组失败需重建 communicator，可能增加启动成本。
- 验证 / 撤销条件：先独立审查 CPU 切片；预约 GPU 后验单图受控输出、非代表 rank 不读自身节点归档且无完整 capture，再验全模型和同机净收益。若当前资源无法独立提供所需 ABI/布局，停该接缝并改显式资源或局部 lowering，不从旧归档静默兜底。
- 证据：[S1 契约](tasks/2026-11-30-s1-real-providers/s1-contract.md)、[Framework 审计](tasks/2026-11-30-s1-real-providers/framework-report.md)、[Runtime 审计](tasks/2026-11-30-s1-real-providers/runtime-report.md)、[Integration 审计](tasks/2026-11-30-s1-real-providers/integration-report.md)、[二进制结构审计](../../experiments/results/h20-2026-11-30-s0-binding-evidence/binary-topology-inventory.json)。
- 版本约束补充：服务器已验收 `foundry-operator-runtime-20261130b` 的 header 为 `.cugraph` v2、so SHA256 与 S0 provenance 一致；本地 `foundry-main-fixed` 快照已是 v3 only，generator 记录从 24 字节改为 48 字节。首个 graph 63 候选固定 v2 构建，不把 v2 oracle 交给 v3 reader；若以后迁移 v3，另做生产/读取及模型验收。见合格构建身份（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-foundry-v2-build.json`）。

## ADR-006：首个 graph 63 当前绑定固定合格 v2 单图内存入口

- 日期 / 状态：2026-11-30；接口决议，受限 11-section CPU producer 已通过合成图独立审查；真实 graph 63 的完整当前 provider、native 入口和 GPU 模型执行均未完成。
- 问题：合格 Foundry `.ert` 直接读取节视图可避开完整文件组装，但其参数、输出、generator、VMM 与函数身份仍取旧 rank 产物；现有 `start_graph_builds_impl(json_paths)` 有 `.ert`/`.cugraph` 查找和 JSON fallback，缺当前 provider 时不能作为新路径门禁。
- 候选方案：继续写目标 rank 历史 `.erb/.ert`；迁移本地 v3 only Foundry；从 CPU `BoundProgram` 重新实现全部图节点；或对合格 h20 `foundry-operator-runtime-20261130b` v2 新增严格单图当前内存入口。
- 决定及理由：首个候选选择固定合格 v2 构建。代表 `.cugraph` 仅提供 DAG/PDL、已核属性等公共结构；每个 rank 的 1,095 节点当前函数/ABI/参数、事件及 output/generator/VMM metadata 必须由其当次 live provider 显式提供。CPU producer 校验并构成拥有者持有的 11-section v2 内存视图；新的 native 单图入口在完整预检后复用 v2 prepare/build/finish 时序，禁止打开目标 rank 完整节点归档、`.erb/.ert` 或 JSON fallback。不得把 `BoundProgram` 当 Foundry 二进制协议。
- 契约影响：新入口须核对 section 范围、节点/边/属性、同一当前 binary 的 SHA256 与 Foundry CRC64、symbol/typed ABI/handle lease、参数完整字节消费、event、output storage、generator 和 VMM cursor；任何缺项在可返回错误的 preflight 中拒绝，不能让旧 hook 的 `abort()` 代替输入验证。首个单图仅允许实际 v2 callback 支持的 `Single=1` 一个 output；callback 借用 `from_blob` 内存，只读取 `data_ptr,sizes,strides,dtype,device_type,device_index,requires_grad`，producer 还须校验 `numel/element_size` 与存储边界并 pin owner 到 Python tensor 使用结束。通信 129 次 push 的整组 Ready 另须有真实 provider/transport 回执。
- 实施前约束：新 Python 调用分支必须绕开 `graph_ops.py` 的档案扫描和按文件名找 output spec；内存 adapter 持有完整 11 section directory/view、`num_nodes` 个逐节点当前 binary hash 并从 bytes 重算公共结构/PDL。验证须先复制 caller 输入到私有 owner，再只检查/发布该副本；跨语言 raw 输入复制期间由上层强 pin、禁止并发写。native builder 只能消费私有构造的不可改 validated handle，不接裸 `BinaryGraphFile`。同步首版将当前 OS 线程/TLS VMM region、CUDA device/context、非空 pool 及其 owner 与 `BindingScope` 绑定；generator 延后到模型准备后的 finish 注册，空 allocator 事件核当前 cursor 后跳过旧可 `abort()` replay。函数 lookup 必须是持 module lease/registry 稳定期的可返回错误接口；进程级函数属性高水位无法事务回滚。CUgraph/exec/event 用 RAII；Python/C++ bytes owner、GIL/释放线程、借出 output 最后引用期限分别明定。以上为[独立设计审查](tasks/2026-11-30-s1-v2-native-entry/reviewer-report.md)和[host 预检审查](tasks/2026-11-30-s1-v2-host-preflight/reviewer-report.md)的 P1 合同，尚未实现或编译。
- graph 63 通信边界：固定 fork 的 129 个 one-shot push 在 `use_graph=False` 分支，不产生 pull 式 graph-input peer table 行；不得为此图伪造 129 行注册。仍必须验证当前 symmetric push peer slabs、slot/epoch、owner 与四 rank Ready。含 pull 的 graph 25 另订注册合同。
- 代价：需要新增完整当前字段生产者、严格 C++ 入口及资源租约；现有内存 section view 只证明读取机制可用。单图适用范围收窄，后续 64 shape 与 graph 25 pull 独立扩展。CPU 检查可能带来启动成本，需同机量测。
- 验证 / 撤销条件：先 CPU 合成小图 round trip 与 graph 63 缺 provider 负例、独立审查；随后调度 GPU，验至少一个非代表 rank 无自身完整 capture/归档的受控单图输出，再扩全模型并比较并行墙钟和稳态。若当前 plan/activation/VMM 等只能由完整 capture 或目标旧归档取得，转 Framework 显式 provider/局部 lowering，不补旧字节兜底。
- 证据：合格 v2 构建身份（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-foundry-v2-build.json`）、生命周期补证（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-v2-lifecycle-supplement.json`）、[当前 producer 验收](tasks/2026-11-30-s1-graph63-current-producer/integration-result.md)、[push producer 验收](tasks/2026-11-30-s1-graph63-push-producer/integration-result.md)、[native 入口设计](tasks/2026-11-30-s1-v2-native-entry/runtime-report.md)、[Integration 审计](tasks/2026-11-30-s1-v2-native-entry/integration-report.md)及[独立 Reviewer 审查](tasks/2026-11-30-s1-v2-native-entry/reviewer-report.md)。不得把设计写成实现。

## ADR-007：graph 63 的真实 owner 租约先于 native Ready

- 日期 / 状态：2026-11-30；跨层合同决议，Framework manager、native lease 与 group gate 尚未实现，GPU 未验证。
- 问题：`graph63_static_owners` 仅是 Python 强引用；当前 catalog 的全量重查可发现部分已换代对象，却阻止不了权重原地写、memory saver、FlashInfer 同对象重置、通信关闭，或检查后到 CUDA replay 间的换代。TP 各 rank 独立拒绝还可能使另一个 rank 先进入 collective/写入。
- 决定：首个固定 graph 63 候选只在 **TP 全组于任何写入或 barrier 前取得一致 mutation verdict**、每 rank 同一控制锁持不可复用 group generation 与 rank nonce/epoch、所有可达结构性 mutation 入口被闭合前置 gate 时发布 `FrameworkOwnerLease`。checkpoint 裸 `load_weights` 必须在实际调用时 gate，不能让 post-hook 的 warning 捕获吞掉拒绝。正常 KV/req 值更新与 push counter 前进另有执行同步，不改资源代次。无法闭合的动态写入口在 active lease 下禁用，失败整组 abort，旧代次不复活。
- native/输出生命周期：C++ 强 lease 持当前函数/module、tensor、attention、push peer、event/generator/VMM、11-section bytes；同 OS 线程核 TLS region、current device/context 与非空 pool。受控 native replay 入口读取**实际** CUDA stream、提交图并记录同流完成事件；drain 拒新 replay 后等待全部已入队 stream，再销毁 exec/graph/event，最后关 module/peer/backing。借出 output 的存储活期延至最后 Python tensor 引用，且共享 logits 的**值时效**须由消费完成或复制策略独立保证。
- 代价：需侵入 scheduler、权重 callback、memory saver、pool/backend/communicator teardown 与 native replay；进程级函数属性副作用不能完全回滚。真实 pin 可能减少 tensor catalog 的逐节点全量扫描，但不会自动消除 `PushGroupReady.current_packed()` 对四 rank ×129 push 的反复全组重查；优化要等闭合 mutation gate 后设计批量冻结，并在 h20 测并行墙钟。
- 验证 / 撤销条件：先以 fake TP 验任一 rank pinned 时零写/零单侧 barrier、裸 callback 调用时拒绝、同地址/同名 group ABA、TLS/context/pool 错配、跨 stream drain、output 借用与 GC、失败清理。真实 GPU 验设备 storage/peer 生存期及同流完成；若固定 fork 无法封闭可达更新/teardown，改用明确禁用动态更新的独占实验进程或更强 Framework 生命周期控制，不能自称通用 pin。模型正确性与净收益另验。
- 证据：[Framework 来源审计](tasks/2026-11-30-s1-graph63-owner-pin/framework-report.md)、[Runtime 跨层审查](tasks/2026-11-30-s1-graph63-owner-pin/runtime-report.md)、[独立 Reviewer](tasks/2026-11-30-s1-graph63-owner-pin/reviewer-report.md)。

## ADR-008：改为单会话交接

- 日期 / 状态：2026-11-30，采纳；取代 ADR-001 的多 Agent 运行方式。
- 问题：多 Agent 交接反复增加协调和额度成本，用户未观察到明显效率收益。
- 决定：停止启动 Custom Agent/子 Agent，移除项目内角色配置和现行协作模板。按需开新会话，通过项目定位、当前状态、接口契约和任务证据续接。历史技术成果与证据保留；用户后续明确要求不再维护交接说明。
- 代价：同一会话承担研究、实现和审查；关键结论仍需核对原始证据和替代解释。新会话需先核实际 dirty 工作区。
- 验证：归档原文件并校验完整性，移除旧入口、更新文档链接；不改变技术代码或 GPU 实验暂停状态。
- 证据：[接手入口](README.md)、[当前状态](status.md)、本地归档 `archives/multi-agent-team-2026-11-30.zip`。

## ADR-009：当前图参数以显式准备阶段共同持有

- 日期 / 状态：2026-12-02；固定Qwen3-32B BF16 TP4、804bff74 Runtime全64图与308请求通过，净性能对照进行中。
- 问题：同一capture owner被逐节点反复扫描，分配区域切换重复触发GC与empty_cache；它们成为显式绑定的CPU成本，掩盖图生产本身的成本。
- 决定：Framework在同步、禁止结构性mutation的准备阶段持有资源。公共owner校验仅在当前阶段内按validator/身份/scope共享；每图重新开启校验阶段。全部图可共用一次区外分配阶段，保留原有退出GC/empty_cache和VMM恢复，再发布服务。Runtime继续校验结构、ABI、当前函数和参数，并持有图及资源。
- 代价 / 限制：延长临时对象存活、增大峰值内存；异常整worker退出。不能作为通用并发mutation支持，不能把阶段内缓存当replay存活凭证。不删除原有分配器恢复清理。
- 验证 / 撤销：CPU阶段隔离/异常退出验证；六边界及全64图逐图eager、最终切换、308请求均通过。若后续发现owner换代、cursor、输出或服务差异，回到已验证的每图准备模式，不沿用缓存继续执行。
- 证据：[全64图实验](../experiments/2026-12-02-all64-current-binding.md)，1824边界与1828全64图原始结果；110.066→74.084s仍为诊断启动，净收益另测。

## ADR-010：稳定描述复用，当前函数从活调用取得

- 日期 / 状态：2026-12-02；分支 `codex/rebuild-startup-preparation`。全64图及308请求通过；净启动70.035→57.406/57.209s，近邻capture控制组48.026s。
- 问题：CPU绑定把同一scope/variant当作每节点的新描述重复验证，重复解析调用配方和扫描VMM范围。一次新候选在全局push函数候选查询时SIGSEGV，暴露该接缝缺乏明确来源owner；底层失效成因尚未确定。
- 决定：稳定描述的语法校验按完整不可变值复用（有界缓存），调用来源只解析一次，VMM范围预编译为不可变索引；当前地址/参数/通信/owner继续绑定时检查。push函数由每rank当前comm的一次局部调用capture提供并持有，跨图复用此owner，不遍历全局候选表。各图push参数仍由当前通信gate生成。
- 替代方案：仅关闭校验不能建立明确的数据边界；继续重试全局函数查询没有新证据。本轮保持Runtime二进制不变，未引入跨进程地址/handle缓存。
- 边界 / 代价：稳定描述缓存不等于CUDA资源pin；当前push graph和comm workspace多保留到worker结束。固定独占worker中无动态模型变更；整组异常退出，不支持任意module卸载后的就地恢复。
- 验证 / 撤销：CPU错误scope/ABI、字段变化及随机区间等价；四rank64图逐图logits最大误差0，六次切换及308请求通过。若输出、owner或函数属性不一致，拒绝当前绑定并停止worker。性能仍与同配置capture/SAVE及旧current分别比较，不外推所有模型/批次。
- 证据：[准备描述实验](../experiments/2026-12-02-startup-prepared-descriptors.md)。

## ADR-011：一次消费当前调用记录，共享准备期模块 image

- 日期 / 状态：2026-12-02；`codex/rebuild-startup-preparation`，固定配置全64图及308请求通过。同口径current中位数57.308→49.028s；50ms精测仍比capture慢0.266/0.540s，未达到更快启动。
- 问题：当前调用已提供完整函数和参数，却逐节点经过多层Python描述、注册、查找再打包；同一通信owner和模块image跨节点/图反复处理。
- 决定：Runtime生产器直接消费带owner的当前调用批次，产出既有native ABI的不可变快照并保留来源。Framework对当前通信包做批量交付，在禁止module变更的准备阶段共享当前模块image；合格整份配方用根SHA覆盖身份，不再逐call重新生成JSON。结构摘要只在每图准备阶段复用。
- 替代方案：逐节点对象路径仍可关闭opt-in回退；细粒度view/call校验缓存实测无净收益，已撤销，没有继续扩大缓存。未改native二进制，也未使用旧rank参数或全局无owner函数候选。
- 代价 / 契约：源capture、参数快照、模块image与通信owner存活更明确；专用准备窗口禁止结构性mutation/module卸载，动态更新仍需另行协调，异常停止worker。
- 验证 / 撤销：CPU字节等价、scope/覆盖/ABI/根SHA/阶段退出负例；四rank64图、逐图logits、切换与308请求。任何输出差异停下，不把CPU计时相加当并行启动收益。
- 证据：[实验和全部候选结果](../experiments/2026-12-02-batch-current-binding.md)。

## ADR-012：由当前编译器产物物化函数并提供 norm ABI

- 日期 / 状态：2026-12-03；`codex/explicit-launch-descriptors`，原CuTe后端固定配置全64图及308请求通过。三组启动中位数候选47.024秒、原重建46.782秒，未取得额外启动收益；保留opt-in，按用户要求暂停。
- 问题：逐图通过局部capture取函数和参数，重复创建tensor view、warmup并回读节点；全局函数表扫描又缺少明确模块owner。
- 决定：Framework从当前CuTe编译对象的host IR核对compact ABI，按当前权重、activation、batch和epsilon生成参数；通过编译对象自身的`cuda_init`/`cuda_load_to_device`物化private CUDA library，再按该library获取kernel。Runtime继续消费带owner的当前记录；owner持有编译对象、library及Framework资源，随最终图存活。每rank跨64图复用两类norm函数准备，不需要norm局部capture或warmup执行。
- 替代方案：切换到FlashInfer CUDA norm并导出同源launch描述虽然逐图与该后端eager一致，但77个受控请求的token与原CuTe参考不同，因此没有采用。旧局部capture仍是默认路径，候选由`EMBER_CUTE_NORM_DESCRIPTOR=1`启用。
- 契约 / 代价：目前只识别compact tensor ABI与cluster=1；当前CuTe launch仍需匹配模板。资源/标量换代拒绝绑定，禁止准备期并发卸载模块；额外private library由显式owner持有并释放。不是任意模型或后端的通用导出协议。
- 验证 / 撤销：四rank各64图、逐图logits误差0、六边界与308请求；CPU覆盖library存活/失败清理及权重、epsilon、arena变化。输出或ABI不符立即停止，不以更换参考或换后端掩盖差异。净收益使用同GPU组、同原CuTe内核的交错对照评估。
- 证据：[norm执行描述与实验](../experiments/2026-12-03-explicit-norm-descriptors.md)。

## 新 ADR 的最小字段

编号、日期、状态、问题、候选方案、决定及理由、契约影响、代价、验证/撤销条件、证据链接。未决方案标记“提议”，不得写成已实现。

## ADR-013：可选压缩执行缓存与共享模板并存

- 日期 / 状态：2026-12-03；固定Qwen3-32B BF16 TP4、H20 GPU0–3已实验验证；是否作为默认部署模式未决定。
- 问题：已有完整archive的LOAD启动约35.8秒，而共享模板在线重建约46.5秒；逐图现场产出函数、参数与native图的成本无法由小型结构缓存抵消。用户允许SAVE准备提前执行，在线恢复时间优先。
- 候选决定：保留共享模板作为可移植来源和无缓存回退；可另行提前物化rank专属完整图，按固定版本/模型/拓扑打包压缩。服务启动时CPU解包与模型初始化并行，Runtime在第一次读取archive前等完整发布及包身份回执，随后走原Foundry LOAD。此模式不声称在线模板重建已加速。
- 代价：45.30MB压缩执行缓存比同codec共享模板assets 3.74MB大约12.11倍，解包后需约873MB磁盘。缓存随环境/模型变动重新物化；额外overlay readiness门只在显式启用时运行，异常或超时拒绝LOAD，不暗中退回未经验证的图。
- 验证：同GPU同版本交错对照中，压缩包恢复35.739秒、直接LOAD35.816秒，差在波动内；在线模板重建46.515秒。三组模型输出与参考一致，四rank各64图及LOAD通信guard通过。不能把该结果归为纯模板收益；若要求在线共享模板本身追平LOAD，仍需Framework导出完整typed调用/资源程序并取消大部分逐图局部capture。
- 证据：[压缩缓存实验](../experiments/2026-12-03-compact-archive-load.md)及[调用复用反例](../experiments/2026-12-03-current-call-reuse.md)。

## ADR-014：JIT 显式结构 ABI 已验收，维持 opt-in

- 日期 / 状态：2026-12-03；固定 Qwen3-32B BF16 TP4 的 QKNorm 切片已实现并验收，默认不启用；不继续按同一假设逐类扩张小 JIT 算子。
- 问题：现行在线模板重建逐图局部 capture 取得算子函数/参数，完整 archive LOAD 约快11秒。仅有小规模 norm 显式 ABI 不足以改变启动关键路径。
- 决定：在隔离 SGLang JIT 中增加同源描述模式，QKNorm 源码明确声明四个结构内资源槽和 K 偏移；Runtime 绑定当前 rank 地址、核对函数 ABI 后沿用批量 native 生产。保留为后端协议实例，不把它扩张为全算子契约或默认性能路径。
- 证据与撤销：单调用参数与真实 capture 节点逐字节一致；最终owner版本四rank64图、六边界、308请求输出通过。两组早期开/关差异方向相反；最终统一runner候选46.131秒、LOAD35.639秒，仍慢10.492秒，未证实可重复净收益。ABI/owner/输出失配即拒绝，保留原路径。原始结果见[显式JIT ABI实验](../experiments/2026-12-03-explicit-jit-abi.md)。
- 后续条件：先有大覆盖率 `mm`/`copy_` 后端直接导出完整函数/参数程序的可实现方案，并量化其编译成本与其余逐图lowering预算，再投入在线模板的全面改写；提前物化rank专属缓存属于另一部署模式。

## ADR-015：暂停在线跨 rank 模板重建研究

- 日期 / 状态：2026-12-04；用户决定暂时放弃，研究暂停。
- 问题与证据：SAVE可提前准备，恢复应与已有完整归档LOAD比较。最新在线模板重建45.710秒，LOAD35.974秒，差9.736秒；稳态吞吐基本持平。布局预编译/native参数直传相对原重建只减少0.411秒且两轮不稳定。归档体积优势未转化为当前优先的实际模型收益，继续后端ABI适配成本较高。详见[离线ABI实验](../experiments/2026-12-03-offline-abi-program.md)及[LOAD恢复对照](../experiments/2026-12-03-load-vs-rebuild-recovery.md)。
- 决定：暂停新增模板重建实现、调优和GPU实验，不继续以追平LOAD为由扩展完整离线ABI或消除局部capture。保留已有实现、默认关闭的开关和验证证据，不删除dirty成果、不切换默认执行路径。此前ADR中的后续实现建议不构成继续执行的授权。
- 目标与契约：Ember继续面向Framework + Runtime co-design带来的实际恢复/执行收益；以完整归档LOAD作为恢复基线。已有通信恢复、资源owner、当前参数契约仍可独立复用，模板不是其他优化的前置条件。磁盘归档缩小不等于运行时CPU/GPU内存降低。
- 恢复条件：用户明确重新开启该路径；若提出新方案，需有新的机制依据和可证伪收益预算，而不是重复现有打包/局部调优假设。当前未自动启动替代研究或新增GPU预约。

## ADR-016：原生多卡引擎将持久化/恢复纳入启动协议

- 日期 / 状态：2026-12-04；用户明确要求实现 Ember 多卡引擎。实现与实测范围见[报告](../experiments/native-engine-history.md#2026-12-04-native-tp-engine)，不恢复 ADR-015 暂停的在线模板研究。
- 问题：依赖 SGLang Engine/ModelRunner 的实验入口难以由 Ember 完整控制模型资源、初始化顺序、通信和图的生存期；单卡原型不能证明原生多卡恢复可用。
- 决定：复用 Ember 模型、调度、KV 和 GraphManager，新增 CPU coordinator 与每 GPU worker，attention/MLP 权重和 KV 分片，直接使用 PyTorch symmetric-memory collective。资源 → 当前通信 → native/SAVE/LOAD 图 → 全组 Ready 是显式协议。Framework 承担当前资源及通信所有权、归档全组提交/准入，Foundry 承担 VMM、模块与图恢复。
- 候选取舍：首版采用完整 rank 归档；无需在线重建模板即可建立独立进程 restore。没有重新实现全部算子，也不从零重写成熟服务栈。先复制 embedding/lm_head、逐 token prefill，限制单节点 TP2/TP4；高效 prefill、词表分片和通信融合待单独证明收益后扩展。
- 契约：固定源码/模型/容量/Runtime 的归档可恢复；LOAD 无 capture fallback。通信在当前进程重建、不能复用旧 IPC handle。全 rank Ready 后接请求，正常关闭排空请求并先销毁图再释放通信；rank 异常整组失败。调度器生成唯一有序执行计划，所有 rank 采样必须一致。
- 验证 / 撤销：CPU 真多进程 TP2/4 对未分片模型；GPU 逐 bucket logits/NaN、完整 token native→SAVE→独立 LOAD、分页/EOS、HTTP/SSE 与故障清理。独立 Transformers BF16 比较未通过原门槛，保留失败；独立 FP32 teacher-forcing 另验分片数学，不据此声称 BF16 bitwise 等价。任何 restore 身份/地址/输出失败拒绝服务。
- 成本与结论边界：checkpoint/归档完整 SHA 增加启动 I/O，LOAD 仍保留必要算子 warmup；通信与模型内核未经性能调优。原生生命周期已落地不等于已拿回 Foundry 性能收益，仍须与同配置基线独立测量，不能引用旧 SGLang 的性能排名。

## ADR-017：性能原型移除默认完整性扫描与逐步诊断

- 日期 / 状态：2026-12-04；用户要求优先性能、清理不必要防御代码。本决定替代ADR-016中的checkpoint/源码/归档全量SHA与每步全rank采样一致性要求。
- 决定：启动只读取模型config并核对执行配置/完整rank提交；根格式升级为`ember-tp-v2`，旧归档不自动转换。私有有序Pipe保证消息归属与顺序，删除重复序号/rank检查；仅rank0采样，保留所有rank的GPU完成回执。请求细粒度计时改为显式开启，通信静态约束由构造保证。
- 保留：恢复所需的实际Runtime构建、形状/地址约束、当前通信初始化、全组Ready、无LOAD capture fallback、请求排空与图/通信释放顺序。正确性诊断、源码/产物指纹与性能测量在实验中显式执行。
- 代价：服务启动不再自动发现checkpoint/归档内容损坏或任意Python源码变化，原型信任本地产物；执行实现/ABI变更由开发者重新SAVE，不额外建设自动兼容/校验策略系统。
- 验证：[清理实验](../experiments/native-engine-history.md#2026-12-04-native-engine-cleanup)。按用户限定25token输入、并发1，旧/新native各一轮；SAVE/LOAD另验输出与capture=0。单轮结果不证明稳定性能排名。

## ADR-018：以多机制优化组推进原生TP执行吞吐

- 日期 / 状态：2026-12-04；用户明确要求借鉴成熟框架、一次实现多项机制。固定32B TP4已验证，详见[报告](../experiments/native-engine-history.md#2026-12-04-native-throughput)。
- 决定：默认合并QKV/gate-up投影，加载直接填packed切片；CUDA BF16融合RMSNorm、SiLU乘法与RoPE。chunk128有界prefill与decode优先轮转复用当前模型/KV/通信。CPU/FP32数学路径保留，逐token与未融合配置用于诊断。
- 原生持久化原则：模型布局/容量/算子选择在资源声明阶段确定，融合内核warmup后进入decode capture/SAVE，LOAD恢复相同优化图且capture=0。prefill eager工作区在decode地址冻结后创建，使用同一owned stream；没有为适配恢复关闭融合，也未重启在线跨rank模板重建。
- 证据：独立CPU TP2/TP4与实际32B TP4图/eager、FP32参考预算、native/SAVE/LOAD完整输出通过。旧版与新chunk的2%差异门槛曾失败，保留该结果；新增独立FP32参考下两者均在同预算内，不称旧版logits等价。
- 收益与边界：一次性能请求/臂，吞吐34.938→102.566token/s，TTFT407.611→35.060ms，TPOT16.395→8.931ms；归因于整组改动，不拆分单机制贡献，不外推模型/并发或宣称超越SGLang。当前没有同forward混合batch、CPU/GPU overlap、词表分片或融合通信。

## ADR-019：原生decode执行与资源布局联合优化候选

- 后续验收：同日GPU0–3、固定32B TP4七bucket native/SAVE/LOAD已通过，LOAD capture=0、独立FP32误差预算通过。单轮吞吐比关闭高3.47%，仍比SGLang低13.74%，未达到追平目标；维持显式开关，不将CPU/GPU单次观察扩为通用排名。见[GPU实测](../experiments/native-engine-history.md#2026-12-04-fastpath-gpu)。下述待分配状态描述实现阶段。
- 日期 / 状态：2026-12-04；用户要求多机制推进。四组已实现、CPU已验收；GPU4–7无有效分配，CUDA/LOAD正确性及吞吐未验证，默认关闭。
- 问题：上轮同配置LOAD中Ember TPOT9.861ms、SGLang7.293ms。源码有重复完整词表投影、row归约两次拷贝、独立残差add/norm及每步临时CUDA输入，选择整组优化作主要变量。
- 决定：`decode_fastpath=True`联合启用词表分片、延迟残差融合、row GEMM直写对称区/≤64KiB one-shot、pinned输入打包。阈值待实际测量；未移植SGLang引擎，不升级合格Runtime。
- 原生持久化：开关与布局进入归档身份，资源及kernel选择在图前确定；当前gather/peer/signal表纳入地址核对；通信统一owned stream，输出独立于scratch。SAVE/LOAD采用同一候选，LOAD无capture fallback，关闭候选保持旧配置身份。不是重启ADR-015的模板重建。
- 代价与替代：embedding新增归约，logits仍全量gather；融合/归约改变BF16舍入，旧baseline保留。CPU/GPU overlap和分布式top1暂不加入，先判断现有四组是否缩小差距。
- 验证/撤销：CPU47项通过、1项缺Node跳过；真实Gloo TP2/4和未分片FP32数学通过。下一步真实32B TP4 native/SAVE/LOAD、独立FP32预算和七bucket恢复先验，再单轮比较旧Ember/新Ember/SGLang LOAD；失败保留、停止收益结论，未验证前不默认启用。见[候选报告](../experiments/native-engine-history.md#2026-12-04-decode-fastpath)。

## ADR-020：用当前通信参数表和短上下文融合追回decode开销

- 后续精度审计：第26token差异为BF16舍入后的并列argmax；同输入新算子对FP64总体更准，原归档32位置全logits恢复一致，未发现实现错误。65个不同decode前缀中新组top1与FP32一致62/65、旧64/65，平均KL略差；不声明严格质量无损，默认关闭。辅助BF16参考的整模型dtype转换混杂已修正并直接加载重验。见[精度审计](../experiments/2026-12-04-decode-accuracy-audit.md)。

- 日期 / 状态：2026-12-04；固定Qwen3-32B BF16 TP4已实现、验证并取得单轮收益，显式开启，默认关闭。详见[诊断与实验](../experiments/2026-12-04-decode-bottlenecks.md)。
- 问题与依据：Nsight显示两框架主要GEMM相同；Ember的one-shot通信比SGLang push每次约慢5μs，且QK norm/RoPE/KV写与attention计划/merge有额外开销。因此不盲目重写GEMM。
- 决定：`decode_fusion`在fastpath基础上启用QK norm/RoPE/KV写融合、直接slot表的短上下文attention、≤64KiB Lamport push。kernel/JIT复用固定SGLang包，框架仍独立。大消息及prefill保留现有路径。
- co-design契约：原push算法的peer/epoch地址由内嵌launch参数改成Ember拥有的固定device表；每次prepare从当前symm映射填表，LOAD无需capture或旧IPC handle。图销毁先于表/workspace释放。新配置进入归档身份，必须新SAVE。
- 代价与边界：BF16、context≤256，依赖固定SG kernel/JIT ABI；新旧完整输出非bitwise一致，teacher误差1.9016%仍在2%预算。LOAD比旧组增加0.704秒；没有默认升级或扩大通用性能结论。
- 验证 / 撤销：CPU/GPU边界、真实TP4 push连续replay、32B四rank七bucket native/SAVE/独立LOAD、独立FP32预算通过；LOAD capture=0。单轮TPOT8.703→7.199ms，对照SGLang7.307ms，基本追平；输出/资源绑定/预算失败即停止候选服务。新配置需另行验收，不能复用该性能结论。

## ADR-021：原生恢复接入已有Runtime预热、模板与初始化重叠

- 日期 / 状态：2026-12-04；用户明确要求实现三项，固定32B TP4新SAVE/LOAD正确性已验证。默认接入，无新计算开关，原decode_fusion依旧显式开启。端到端启动净收益未证明。
- 决定：runtime setup后提前调用GraphExec pool prewarm；SAVE启用同rank跨bucket模板（此次七exec六template）；LOAD预映射后在原warmup前start builds，warmup后顺序finish。不改变原GPU分配cursor轨迹、模型数学、通信资源归属，不恢复跨rank研究。
- 验证：CPU29项；四rank七bucket图/eager以及三种全词表teacher诊断同旧fusion精确一致，32token一致，LOAD capture=0。warmup后交接低于0.5ms，图准备约2.713s。build期间与warmup并发可能争用driver，最大rank build仍约83ms，未证实所有rank构建工作减少一半。
- 实验限制：单次启动24.189s包含实验快照source→source-v2绝对header路径变化触发的5.854s push JIT，不能和历史18.676s热缓存启动直接因果比较。稳态126.027token/s、TPOT7.131ms只作固定单轮数据。保留失败/编译日志，不重复测量或扣除成本。后续需固定源路径/缓存状态，报告实际全组Ready墙钟。详见[报告](../experiments/2026-12-04-decode-bottlenecks.md#实施验收与单轮结果)。


## ADR-022：将首次初始化前置与内存节点预热保留为有界候选

- 日期 / 状态：2026-12-04；实现及固定TP4正确性通过，局部build有收益，端到端无净收益，默认不升级。
- 决定：`restore_warmup_first`只调度首次bucket原warmup，避免把首个forward的lazy module/kernel工作放在恢复Driver API并发窗口；不删除/重复任何bucket，不把剩余CUDA warmup称为纯CPU。字段不改变归档执行身份。
- Runtime：固定输入SHA的私有构建为prewarm保留D2D/memset类型及依赖，使用当前预热线程私有有效scratch而非旧模型/IPC地址，instantiate后销毁、不replay。hook allocator region线程local默认关闭，主线程地址轨迹不受影响；二进制身份变化仍须新SAVE。其他节点及完整attrs不在补丁范围。
- 证据：同新Runtime/归档/JIT路径，各一轮；最慢build68.613→54.491ms，额外实例化显存4→0MB，图准备2.631→2.638s、启动18.874→18.973s。原build已经被warmup遮住，不能把局部收益等同关键路径收益；含TTFT吞吐负结果保留。
- 取舍：`TPConfig.restore_warmup_first=False`默认原调度，显式CLI可启用；不全局替换合格Foundry。最终31项CPU及真实TP4 LOAD七bucket/全logits/32token/capture=0通过，无精度变化。详见[报告](../experiments/2026-12-04-decode-bottlenecks.md#初始化前置与内存节点预热结果)。


## ADR-023：以模型中间值生命周期消除row归约输出clone

- 日期 / 状态：2026-12-04；候选实现及19项CPU、固定32B TP4四rank七bucket新旧SAVE/LOAD全logits精确一致。每rank减少512个memcpy，正式instantiate新增显存4→0MB；最慢rank构图85.756→111.128ms、启动18.783→19.072秒，未获时间收益，默认关闭。
- 决定：显式`borrow_reduce_output`只允许TP4 fastpath，row GEMM→原地multimem→add-norm→column GEMM在同一stream消费固定对称buffer，删去每层两次输出clone。embedding长期residual、最终gather独立输出不变，不删除原通信barrier，不替换计算或累加精度。
- 原生持久化：执行开关进入归档身份，新SAVE记录更小的真实DAG；LOAD沿用当前通信资源绑定和原完整rank恢复机制。未恢复跨rank模板研究，不用重写归档节点或删依赖伪造收益。
- 边界：借用输出只活到下一次通信buffer写入；该合同由当前ResidualBackbone消费次序保证，不推广任意模块。先验四rank七bucket全logits及复用检查，再比较每rank构图和墙钟启动；节点减少不等于端到端收益。见[实验与证据](../experiments/native-engine-history.md#2026-12-04-borrowed-allreduce)。

## ADR-024：在单图构建内复用完整kernel节点属性

- 日期 / 状态：2026-12-04；隔离Runtime已实现，四rank属性回读及真实模型SAVE/LOAD验证通过，显式开启，默认关闭。
- 决定：保留原属性解析与setter优先级，收集完整序列；同function/context/cluster和序列的后续节点调用`cuGraphKernelNodeCopyAttributes`。缓存仅属于正在构建的单个template，device-updatable节点排除；不是删默认属性，不改变函数参数、依赖边、Template数量或归档执行语义。
- 证据：每rank模板属性写入/复制12,308→5,532次；一次测量最慢rank build102.651→74.170ms，但其他rank仅约1ms改善，完整图准备及服务启动未变快。真实GPU属性回读48,160项、全图logits及输出一致；正式性能关闭审计。
- 边界：仅binary template构建；JSON/member保持原实现。不覆盖合格Runtime，补丁二进制需新SAVE。沿用full-rank档案，不恢复跨rank模板研究。见[实验](../experiments/native-engine-history.md#2026-12-04-restore-attributes)。

## ADR-025：在权重数据到达前完成原生图构建

- 日期 / 状态：2026-12-04；22项CPU及固定32B TP4真实模型验证通过，native构图改善，端到端无净收益，默认关闭。
- 决定：将TP权重storage/RoPE分配与checkpoint填充分离；`restore_before_weights`在模型/KV/通信/图输入地址准备后提交并等待native build，再填权重、warmup和finish。没有权重值也能构建，但必须填充并完成stream等待后才能执行模型；图交接和全组Ready边界保留。
- 证据：直接与H2D重叠的初版使构图变慢，已停止；最终独占构建窗口令各rank89–98→37–44ms，最慢−55.13%。Popen→Ready19.316→19.337s，未获端到端收益。完整logits/32token精确一致，LOAD capture=0；最终只启动/正确性诊断，不追加正式吞吐。
- 边界：开关进入归档身份，需要新SAVE，与first-warmup互斥；默认保持原准备路径。构图提前不等于减少启动关键路径，weight_load移入materialize后须单独说明计时范围。源码/失败证据均保留，不升级依赖或覆盖合格Runtime。见[专项实验](../experiments/native-engine-history.md#2026-12-04-restore-weight-overlap)。

## ADR-026：以初始化计划与CPU权重流水线建立原生恢复路径

- 日期 / 状态：2026-12-04；已实现、CPU与私有Runtime构建通过；随后按用户明确的本次临时使用授权完成固定32B TP4 GPU验收。默认关闭，不替换合格路径。
- 决定：固定TP4 decode_fusion先记录并重放warmup的真实分配事件，以显式workspace/模块/通信/KV准备替代LOAD七bucket decode forward。分配起止必须一致，不仅跳final cursor，不序列化旧peer或handle；保留prefill准备和完整组Ready。
- 流水线：CPU用有界双缓冲生产权重，Driver先构建最终exec，之后H2D消费；候选取消丢弃式exec池预热。Runtime增逐图future与异常传播，Framework按SAVE顺序交接输出并记录逐bucket时刻，数据到位前不能执行图。没有改变模型计算或控制组默认路径。
- 边界：新SAVE和私有Runtime必须成套；driver分配记录不是完整通用库状态快照，GPU验收尤其要检查持久workspace内容、通信计数、prefill首次成本及额外显存。未完成该验收前不宣称startup或吞吐收益。见[实现与验证记录](../experiments/native-engine-history.md#2026-12-04-restore-pipeline)。
- 单轮GPU结果：四rank七bucket完整logits及32token一致，零capture、候选零decode warmup forward。启动19.269→18.218s（−5.45%），最慢构图91.846→89.771ms；TPOT7.249→7.351ms，未获decode收益。大量初始化仍发生在prefill且计入Ready前，取消exec预热新增实例化显存4→20MiB/rank。GPU作业103秒结束并清空，不追加测量、不外推通用收益。
- 后续单变量消融：新增默认False的restore_pipeline_prewarm，保持同InitPlan/权重流水线/Runtime/归档，只恢复提前预热。最慢构图92.158→51.690ms，但启动18.298→18.460s，未复现44ms或取得额外启动净收益。正确性通过，保留可选开关、不升级默认、不追加轮次。见[消融报告](../experiments/native-engine-history.md#2026-12-04-pipeline-prewarm-ablation)。

## ADR-027：预热准备成果交接，正确性通过但不升级基线

- 日期 / 状态：2026-12-04；以预热流水线为基线，实现并验收restore_prepared，默认关闭，无整体净收益。
- 决定：Framework复用一次启动中已校验元数据；Runtime将预热解析的binary、完整参数及当前事件owner一次性转交正式LOAD。只复用当前context数据，不保存句柄跨进程，不并发访问同一图，不省略实际地址/配置约束。
- 修正：首轮临时图设备编号缺失导致函数属性设置错误，即使logits一致也不算合格；修复为make_prepared_restore(dev)显式绑定，补充无属性错误验收。首轮证据保留，不把其性能归给修复版。
- 结果：修复版完整TP4正确性及26CPU通过；重复metadata约20ms、正式参数prep已消除，但最慢构图48.980→48.646ms基本持平，启动17.966→18.568s。无新增正式吞吐测量。保留实验选项，继续使用原预热组，停止本切片重复测量；后续选题须面向剩余Driver实例化或秒级启动成本。详见[报告](../experiments/native-engine-history.md#2026-12-04-restore-prepared)。

## ADR-028：完整exec预热复用遇到memory mapping限制，停止当前候选

- 日期 / 状态：2026-12-04；实现、编译和27CPU通过，GPU候选恢复失败；默认关闭，不升级基线。
- 尝试：Runtime预热创建完整7图及exec，普通私有scratch承接memory节点；Framework用InitPlan/资源地址合同保证实际内存就绪，再更新exec内存指针。参数/属性/拓扑完整保留，不提前执行模型。
- 证据：前置完整exec创建成功，但exec的memcpy参数更新返回CUDA_ERROR_INVALID_VALUE；未记录失败graph/node编号，不能判定具体哪次copy。相同context和一维并不足以保证正式symm/VMM映射兼容，具体Driver约束尚未隔离。控制输出正确，候选未Ready，不能比较吞吐、不能宣称晚期构图0ms。
- 决定：保留原始失败、不追加同假设测量，停止scratch→正式地址的exec更新。后续优先评估完整CUgraph复用后用真实内存实例化，或Framework提前物化最终memory mappings；这两种替代设计尚未实现。见[报告](../experiments/native-engine-history.md#2026-12-04-restore-retained)。

## ADR-029：复用完整源CUgraph，真实内存绑定后首次实例化

- 日期 / 状态：2026-12-04；28CPU、隔离Runtime编译和固定32B TP4新SAVE/两个LOAD全部正确性通过，默认False。
- 决定：采用源图节点setter更新真实memory指针，避开已实例化exec跨allocation更新限制；前置只构建完整CUgraph、无instantiate/launch，主worker在原context完成真实绑定和首次instantiate，保留所有属性/依赖/owner。Framework继续提供InitPlan、当前资源地址与状态就绪合同，不提前执行模型。
- 证据：每rank完整7图/6882节点保留、591memory更新成功、晚期重建节点0/instantiate7；完整logits和32token精确一致，零capture/零decode warmup。本轮最慢native恢复80.555→52.079ms，启动18.065→17.864s；TPOT未改善。
- 判断：控制rank2明显慢于其他rank，其余rank无一致恢复提升；单轮35%降幅不能视作稳定机制收益，仍未低于历史约44ms。保留可用opt-in并停止本轮测量；接下来主要研究剩余35–45ms实例化，不能只靠计时前移宣称优化。见[实验](../experiments/native-engine-history.md#2026-12-04-restore-source-graph)。

## ADR-030：收敛原生恢复策略，退役实验开关

- 日期 / 状态：2026-12-04；51CPU（1项环境跳过）与清理后固定32B TP4新SAVE/LOAD正确性通过。
- 决定：保留InitPlan、CPU权重双缓冲、提前module/exec预热、逐图交接；自动应用于TP4 BF16 fused FlashInfer持久化。其他后端沿用通用warmup。删除7个restore用户参数和对应调度分支，内部能力选择不伪装成新的策略开关。
- 取舍：CUgraph复用正确性通过但单轮收益不一致，暂与准备缓存、失败exec保留、first-warmup/early-weight一起移出主线，不将“能运行”视为稳定优化。旧runner/overlay及清理前源码已逐字节归档，实验报告/数据继续保留。
- Runtime：采用合格v4，生产补丁入口runtime/native_restore/apply.py与合格3份源码一致，不叠加后续失败分支；Framework固定其预热/属性复制/逐图完成策略，防止旧消融环境改变路径。
- 兼容：新restore_protocol身份必须新SAVE，不回填旧记录。GPU回归全logits/32token一致、零capture/零decode warmup；单轮启动18.065s、最慢构图85.411ms，不宣称代码清理提速。见[清理与验收](../experiments/2026-12-04-restore-unified.md)。
## ADR-031：后端初始化合同、独立执行资源与动态 KV 调度

- 日期/状态：2026-12-04；已实现，最终60 CPU（1环境跳过）、Qwen3-32B TP4新SAVE/LOAD及动态KV压力验收通过。
- 决定：后端用版本化 `InitContract` 声明资源策略和依赖，用 `BoundInitPlan` 绑定当前 prepare/reset；Runtime只消费分配事件，不再解释固定Qwen3身份元组。新v2合同需新SAVE，LOAD不回退capture。
- 分层：ModelAdapter负责结构/分片，WeightPipeline消费通用分片迭代；Decode/PrefillExecutionPlan拥有执行输入和attention准备；GraphManager拥有capture/archive/restore/replay。通信地址通过resource provider绑定，删除TP GraphManager子类，不增加实验开关。
- 调度：固定物理KV按需增长页；decode优先、多个prefill共享token预算。压力时回收未选中请求并重算历史，已生成token保留且不重复采样；当前迭代页受保护。尚未增加prefix共享/COW、融合prefill或异步跨迭代调度。
- 验收：LOAD零capture/零decode warmup，完整logits和32token精确一致；16并发触发9次重算且输出等于串行参考，EOS与页回收通过。启动18.120s、125.344token/s为单轮观察，没有同期A/B，不宣称新增性能收益。证据见[基础边界报告](../experiments/2026-12-04-native-engine-boundaries.md)。


## ADR-032：页前缀共享/COW 与单 forward 的批量 prefill

- 日期/状态：2026-12-05；实现、66 CPU通过/1环境跳过、固定32B TP4 SAVE/LOAD及C8/C16数值/压力验收通过；单轮多请求吞吐有收益。
- 决定：固定KV storage下共享逻辑页，缓存只发布已完成KV；引用计数覆盖缓存/请求/COW copy pin，源页保活至所有rank复制完成。先逐出缓存再回收活动请求。Prefix不写入初始化归档，LOAD恢复执行能力后从空请求缓存开始。
- 执行：多chunk展平单forward，显式position/页表/采样行；不新增引擎实验开关。总token预算驱动通信预分配，v3执行协议要求新SAVE；统一恢复路径/Runtime不变。
- 精度：两次逐token检查停止后增加独立FP32审计。冷C8仍5/8序列分叉，完整teacher forcing NRMSE1.3482%（串行0.9988%）；FP32 argmax一致率95.70%（串行93.75%）。有限数据支持BF16近分数误差，不保证bitwise或通用任务质量，失败及变更的接受标准不隐藏。
- 收益/限制：旧Ember→新Ember冷474.487→743.595、热471.712→825.937 token/s；单轮25→32/C8，冷无命中，热命中192token。启动17.963→23.373s回退，communication_ready前出现约6s额外等待，原因未隔离；不宣称启动改善。保留COW与批量执行统一主线，后续考虑规模化prefix索引、长上下文/多模型和更大独立质量样本，而非恢复实验开关。见[完整记录](../experiments/2026-12-05-prefix-batched-prefill.md)。

## ADR-033：在权重授权等待期用独立小模型检验第二模型边界

- 日期/状态：2026-12-05；Llama结构适配已实现，83 CPU检查82通过/1环境跳过；实际8B checkpoint、BF16 GPU和SAVE/LOAD未验收。
- 同日验证更新：用户改用TinyLlama-1.1B；真实权重TP4通用SAVE/LOAD逐位一致、LOAD零capture，FP32压力调度通过。BF16最大logit误差1.296919超过原门槛1.0，原失败保留、不放宽阈值、未测吞吐；不将上述结果升级成完整模型验收，8B/llama3 RoPE仍无真实GPU证据。见[TinyLlama记录](../experiments/2026-12-05-tinyllama-gpu.md)。
- 决定：抽取dense模型/TP loader供Qwen3和Llama复用，差异显式为Q/K Norm和RoPE配置，不复制整套模型/GraphManager。保留Qwen3旧导入入口，无新增实验开关。
- 持久化边界：静态llama3频率在初始化生成固定FP32 storage，执行不替换地址；图生命周期不分叉。已有Qwen3融合decode假定Q/K Norm，Llama配置在启动worker前拒绝此组合，不虚报免forward InitPlan已通用。新增执行身份强制后续新SAVE。
- 请求语义：generation_config可声明多个EOS，在请求入场时冻结，所有完成路径复用同一结束条件。数值参考使用固定依赖随机HF模型与真实CPU gloo TP2/TP4，无需下载或访问受限权重。
- 证据：独立FP32 tolerance不变，显式因果mask隔离HF自动packed-position语义；初轮失败/脚本修复保留。旧新Qwen3受控CPU logits/KV逐位一致；不由CPU结论外推CUDA正确性。见[完整记录](../experiments/2026-12-05-second-model-cpu.md)。

## ADR-034：Llama TP 残差保留 FP32，以数值证据验收近分数分叉

- 日期/状态：2026-12-05；TinyLlama真实BF16 TP4通过新SAVE/LOAD及独立数值、多请求/EOS/回收验收，完成单轮吞吐。8B、llama3 RoPE及长上下文仍未有真实GPU资格。
- 依据：算子单变量消融未指向norm/RoPE/激活/attention实现错误；主要误差为跨层残差BF16反复舍入。只保留FP32残差比仅提高TP归约精度更有效，不需要FP32 GEMM或通信。
- 决定：LlamaConfig静态声明residual_in_fp32，TP ResidualBackbone用一次融合add-RMSNorm原位更新FP32残差、返回BF16激活；Qwen3计算路径不变，无用户开关。新执行身份dense-decoder-v2-fp32-llama-residual强制新SAVE；恢复生命周期/Runtime不分叉。
- 精度：原NRMSE≤2%/max_abs≤1.0不变，最终压力max_abs1.296919→0.328081。冷/热第6token的FP32分差0.024976在BF16中可舍入平分；22实际请求608位置独立FP32审计通过后，以该证据替代跨缓存序列字面相等假设，SAVE/LOAD仍逐位一致。不将诊断最优结果当最终kernel成绩。
- 性能：25→32/C1为571.47token/s，C8冷3334.24/热4038.21；每场景一次，包含prefill的API吞吐，无旧版合格吞吐或同期SGLang对照，不宣称修正带来净提速。详细失败、计时、来源见[完整记录](../experiments/2026-12-05-bf16-residual.md)。

## ADR-035：暂停进一步图恢复加速并收敛当前文档

- 日期/状态：2026-12-05；用户决定暂止图恢复加速，整理核心证据并将当前分支合并到本地 main。
- 决定：保留已验收原生 TP、统一恢复、动态 KV/prefix/batched prefill 和 TinyLlama 精度修复；不新增算法或恢复实验开关，不以整理为由重跑 GPU。
- 文档：保留 10 份本阶段核心报告；15 份中间记录及 5 份整理前快照进入有 SHA256 清单的文档 ZIP。当前状态/契约描述实际实现，暂停的绑定契约另存，ADR 与失败结论不删除。
- 证据：最新 TinyLlama 旧基线 API 启动 15.804526s、423.71 token/s，对照上一轮 Ember 11.756603s、571.47 token/s；非同期 A/B，不与 HTTP 启动混比。完整恢复窗口与 native build 分开记录，不引用历史最佳值充当当前保证。
- 边界：私有报告、原始本地/服务器证据留原位，不发布；合并不等于获得未测模型/负载资格，不自动继续已暂停研究。
