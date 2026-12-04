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
