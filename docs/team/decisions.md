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
- 证据：[S0/S1 整合验收](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s0-s1-cpu-binding/integration-result.md)、[独立审查](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s0-s1-cpu-binding/reviewer-report.md)。

## ADR-005：代表图只供结构，原生 pull 注册使用整组生命周期

- 日期 / 状态：2026-11-30；契约已采纳，真实 Foundry/CUDA 接缝仍未实现或验证。
- 问题：member JSON 在 64 图中的 55 图省略依赖边，旧 `.ert` 仍携带目标 rank 捕获参数；固定 SGLang 原生注册没有现有 CPU `CollectiveBinding` 假定的逐事务撤销 API。
- 候选方案：继续从目标 rank 旧节点归档读取参数；把原生接口包装成有 rollback 的单次事务；或者显式使用代表二进制结构与当前资源，失败时整组废弃 communicator。
- 决定及理由：公共 DAG/PDL 和完整属性仅从合格代表 `.cugraph` v2 或等价显式生产者获取；目标 rank 参数、函数、输出与资源由当前 provider 生成。原生 TP4 pull 先采用新建 communicator 的整组一次性注册，预检所有 rank 后再进入原生 collective；任一方失败则整组 abort、drain/destroy 后重建，不复用部分表。当前 `CollectiveBinding` 逐事务协议不假冒原生能力。
- 契约影响：代表文件只作结构输入；未知 flag、缺边、属性不足、rank-local ABI 缺项一律拒绝。通信必须在 capture scope 退出后注册，且所有 rank 参加相容序列。CPU 组门禁不代替 transport/barrier/native cleanup。
- 代价：需新的 Foundry producer/backend 与当前函数、VMM、allocator/generator/output/attention provider；整组失败需重建 communicator，可能增加启动成本。
- 验证 / 撤销条件：先独立审查 CPU 切片；预约 GPU 后验单图受控输出、非代表 rank 不读自身节点归档且无完整 capture，再验全模型和同机净收益。若当前资源无法独立提供所需 ABI/布局，停该接缝并改显式资源或局部 lowering，不从旧归档静默兜底。
- 证据：[S1 契约](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-real-providers/s1-contract.md)、[Framework 审计](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-real-providers/framework-report.md)、[Runtime 审计](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-real-providers/runtime-report.md)、[Integration 审计](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-real-providers/integration-report.md)、[二进制结构审计](../../experiments/results/h20-2026-11-30-s0-binding-evidence/binary-topology-inventory.json)。
- 版本约束补充：服务器已验收 `foundry-operator-runtime-20261130b` 的 header 为 `.cugraph` v2、so SHA256 与 S0 provenance 一致；本地 `foundry-main-fixed` 快照已是 v3 only，generator 记录从 24 字节改为 48 字节。首个 graph 63 候选固定 v2 构建，不把 v2 oracle 交给 v3 reader；若以后迁移 v3，另做生产/读取及模型验收。见合格构建身份（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-foundry-v2-build.json`）。

## ADR-006：首个 graph 63 当前绑定固定合格 v2 单图内存入口

- 日期 / 状态：2026-11-30；接口决议，受限 11-section CPU producer 已通过合成图独立审查；真实 graph 63 的完整当前 provider、native 入口和 GPU 模型执行均未完成。
- 问题：合格 Foundry `.ert` 直接读取节视图可避开完整文件组装，但其参数、输出、generator、VMM 与函数身份仍取旧 rank 产物；现有 `start_graph_builds_impl(json_paths)` 有 `.ert`/`.cugraph` 查找和 JSON fallback，缺当前 provider 时不能作为新路径门禁。
- 候选方案：继续写目标 rank 历史 `.erb/.ert`；迁移本地 v3 only Foundry；从 CPU `BoundProgram` 重新实现全部图节点；或对合格 h20 `foundry-operator-runtime-20261130b` v2 新增严格单图当前内存入口。
- 决定及理由：首个候选选择固定合格 v2 构建。代表 `.cugraph` 仅提供 DAG/PDL、已核属性等公共结构；每个 rank 的 1,095 节点当前函数/ABI/参数、事件及 output/generator/VMM metadata 必须由其当次 live provider 显式提供。CPU producer 校验并构成拥有者持有的 11-section v2 内存视图；新的 native 单图入口在完整预检后复用 v2 prepare/build/finish 时序，禁止打开目标 rank 完整节点归档、`.erb/.ert` 或 JSON fallback。不得把 `BoundProgram` 当 Foundry 二进制协议。
- 契约影响：新入口须核对 section 范围、节点/边/属性、同一当前 binary 的 SHA256 与 Foundry CRC64、symbol/typed ABI/handle lease、参数完整字节消费、event、output storage、generator 和 VMM cursor；任何缺项在可返回错误的 preflight 中拒绝，不能让旧 hook 的 `abort()` 代替输入验证。首个单图仅允许实际 v2 callback 支持的 `Single=1` 一个 output；callback 借用 `from_blob` 内存，只读取 `data_ptr,sizes,strides,dtype,device_type,device_index,requires_grad`，producer 还须校验 `numel/element_size` 与存储边界并 pin owner 到 Python tensor 使用结束。通信 129 次 push 的整组 Ready 另须有真实 provider/transport 回执。
- 实施前约束：新 Python 调用分支必须绕开 `graph_ops.py` 的档案扫描和按文件名找 output spec；内存 adapter 持有完整 11 section directory/view、`num_nodes` 个逐节点当前 binary hash 并从 bytes 重算公共结构/PDL。验证须先复制 caller 输入到私有 owner，再只检查/发布该副本；跨语言 raw 输入复制期间由上层强 pin、禁止并发写。native builder 只能消费私有构造的不可改 validated handle，不接裸 `BinaryGraphFile`。同步首版将当前 OS 线程/TLS VMM region、CUDA device/context、非空 pool 及其 owner 与 `BindingScope` 绑定；generator 延后到模型准备后的 finish 注册，空 allocator 事件核当前 cursor 后跳过旧可 `abort()` replay。函数 lookup 必须是持 module lease/registry 稳定期的可返回错误接口；进程级函数属性高水位无法事务回滚。CUgraph/exec/event 用 RAII；Python/C++ bytes owner、GIL/释放线程、借出 output 最后引用期限分别明定。以上为[独立设计审查](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-v2-native-entry/reviewer-report.md)和[host 预检审查](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-v2-host-preflight/reviewer-report.md)的 P1 合同，尚未实现或编译。
- graph 63 通信边界：固定 fork 的 129 个 one-shot push 在 `use_graph=False` 分支，不产生 pull 式 graph-input peer table 行；不得为此图伪造 129 行注册。仍必须验证当前 symmetric push peer slabs、slot/epoch、owner 与四 rank Ready。含 pull 的 graph 25 另订注册合同。
- 代价：需要新增完整当前字段生产者、严格 C++ 入口及资源租约；现有内存 section view 只证明读取机制可用。单图适用范围收窄，后续 64 shape 与 graph 25 pull 独立扩展。CPU 检查可能带来启动成本，需同机量测。
- 验证 / 撤销条件：先 CPU 合成小图 round trip 与 graph 63 缺 provider 负例、独立审查；随后调度 GPU，验至少一个非代表 rank 无自身完整 capture/归档的受控单图输出，再扩全模型并比较并行墙钟和稳态。若当前 plan/activation/VMM 等只能由完整 capture 或目标旧归档取得，转 Framework 显式 provider/局部 lowering，不补旧字节兜底。
- 证据：合格 v2 构建身份（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-foundry-v2-build.json`）、生命周期补证（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-v2-lifecycle-supplement.json`）、[当前 producer 验收](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-graph63-current-producer/integration-result.md)、[push producer 验收](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-graph63-push-producer/integration-result.md)、[native 入口设计](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-v2-native-entry/runtime-report.md)、[Integration 审计](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-v2-native-entry/integration-report.md)及[独立 Reviewer 审查](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-v2-native-entry/reviewer-report.md)。不得把设计写成实现。

## ADR-007：graph 63 的真实 owner 租约先于 native Ready

- 日期 / 状态：2026-11-30；跨层合同决议，Framework manager、native lease 与 group gate 尚未实现，GPU 未验证。
- 问题：`graph63_static_owners` 仅是 Python 强引用；当前 catalog 的全量重查可发现部分已换代对象，却阻止不了权重原地写、memory saver、FlashInfer 同对象重置、通信关闭，或检查后到 CUDA replay 间的换代。TP 各 rank 独立拒绝还可能使另一个 rank 先进入 collective/写入。
- 决定：首个固定 graph 63 候选只在 **TP 全组于任何写入或 barrier 前取得一致 mutation verdict**、每 rank 同一控制锁持不可复用 group generation 与 rank nonce/epoch、所有可达结构性 mutation 入口被闭合前置 gate 时发布 `FrameworkOwnerLease`。checkpoint 裸 `load_weights` 必须在实际调用时 gate，不能让 post-hook 的 warning 捕获吞掉拒绝。正常 KV/req 值更新与 push counter 前进另有执行同步，不改资源代次。无法闭合的动态写入口在 active lease 下禁用，失败整组 abort，旧代次不复活。
- native/输出生命周期：C++ 强 lease 持当前函数/module、tensor、attention、push peer、event/generator/VMM、11-section bytes；同 OS 线程核 TLS region、current device/context 与非空 pool。受控 native replay 入口读取**实际** CUDA stream、提交图并记录同流完成事件；drain 拒新 replay 后等待全部已入队 stream，再销毁 exec/graph/event，最后关 module/peer/backing。借出 output 的存储活期延至最后 Python tensor 引用，且共享 logits 的**值时效**须由消费完成或复制策略独立保证。
- 代价：需侵入 scheduler、权重 callback、memory saver、pool/backend/communicator teardown 与 native replay；进程级函数属性副作用不能完全回滚。真实 pin 可能减少 tensor catalog 的逐节点全量扫描，但不会自动消除 `PushGroupReady.current_packed()` 对四 rank ×129 push 的反复全组重查；优化要等闭合 mutation gate 后设计批量冻结，并在 h20 测并行墙钟。
- 验证 / 撤销条件：先以 fake TP 验任一 rank pinned 时零写/零单侧 barrier、裸 callback 调用时拒绝、同地址/同名 group ABA、TLS/context/pool 错配、跨 stream drain、output 借用与 GC、失败清理。真实 GPU 验设备 storage/peer 生存期及同流完成；若固定 fork 无法封闭可达更新/teardown，改用明确禁用动态更新的独占实验进程或更强 Framework 生命周期控制，不能自称通用 pin。模型正确性与净收益另验。
- 证据：[Framework 来源审计](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-graph63-owner-pin/framework-report.md)、[Runtime 跨层审查](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-graph63-owner-pin/runtime-report.md)、[独立 Reviewer](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-graph63-owner-pin/reviewer-report.md)。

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

## ADR-036：以资源使用合同规划 attention scratch

- 日期/状态：2026-12-05；用户授权实现统一资源生命周期方案，首个 attention workspace 切片已实现、通过真实模型 native/SAVE/LOAD 和性能/容量消融。
- 决定：分离无地址 `ResourceSpec/ResourceUse/OperationSpec`、CPU `ResourcePlan` 和当前 scope `BoundResourceSet`。复用既有 StorageSpec/ResourceCatalog，保守检查 alias、内容版本、依赖和重叠，保留强 owner、graph pin 与完成凭据；不把 descriptor 当作 CUDA 就绪证明。
- 执行：现有 worker 的串行完成域允许经后端审计的 float scratch 共槽，int metadata 不共享。opaque scratch 不声称写满所有字节，不导出内容版本。原生热路径不逐 token 查询注册表，初始化/恢复时序不改；权重、KV、通信未全面迁移。
- 资格：仅受控 TinyLlama TP4 形状、SM/Torch 与实际五份 FlashInfer 源码哈希匹配时自动共享，其余独占；无新 CLI 策略开关。完整 plan 与 digest 写入归档，增加 resource_schema 身份，必须新 SAVE、LOAD 不回退 capture。
- 证据：同 KV 五轮交错 A/B/C 中 schema 接入开销低于 0.31%，共享后每 rank 节省 896 MiB，吞吐基本不变；容量实验仅改变 KV blocks40→257，C16 冷吞吐提升60.80%、重算21→0，但不是整卡 OOM，也不是自动 KV 扩容。新代码单独补 native/SAVE/LOAD；首轮 JSON tuple/list 不一致导致 LOAD 误拒绝，已修复、保留失败并补 CPU 回归。见[完整报告](../experiments/2026-12-05-resource-schema.md)。

## ADR-037：统一绑定四类执行资源，保留实际分配与执行时序

- 日期/状态：2026-12-05；用户要求扩大 schema 应用，已实现并通过 TinyLlama TP4 单配置 SAVE/LOAD。
- 决定：权重/buffer、KV、通信 storage/handle、图输入/staging/int workspace 通过 `ExecutionResources` 进入既有 planner/runtime；真实 storage 归并别名，保留 shape/stride/offset 和内存位置，CPU staging 每进程重绑。
- 生命周期：图建立只依赖地址；权重消费与全组同步后发布内容/通信就绪。图引用同时保留 storage 和 rendezvous owner，图销毁后才归还租约；热路径不查询注册表。
- 持久化：完整合同和 digest 进入归档；身份升级 `execution-resources-v2`，新 SAVE。分配、恢复初始化及 KV 页算法继续由原模块执行。
- 证据：CPU 42 项通过，每 rank 239 个命名资源/203 个 storage；单次基线 LOAD、候选 SAVE/LOAD 的 logits/token 逐位相同、LOAD 零 capture、显存不变。范围和限制统一见[轻量记录末段](../experiments/2026-12-05-execution-resources.md)。

## ADR-038：用 schema 释放的预算自动配置 KV 容量

- 日期/状态：2026-12-05；用户要求推进实际优化，Qwen3-32B TP4 单配置实现、正确性与收益验证完成。
- 决定：新增 `KVCapacityPlan`，从同一 workspace schema 的独占/共享物理槽位差额取得预算，用 KV storage 声明计算页成本；`auto_kv_capacity` 将预算转为 blocks，最多覆盖配置的并发/上下文页需求，保留用户最低容量。直接重叠持久 KV 与 scratch 的地址不进入本轮方案。
- 持久化：worker 在 KV 分配前规划，将同一 workspace plan 交给执行层；coordinator 核各 rank 计划后配置 scheduler。完整预算与实际 geometry 纳入归档，地址在 capture 前固定，热路径不做预算计算。
- 证据：共槽节省896 MiB/rank，其中217 MiB自动转为KV，40→257 blocks；C16重算21→0、单次吞吐679.79→1131.12 token/s，allocated净减679 MiB/rank。CPU65项、两组SAVE/LOAD及BF16分叉定点审计通过；详见[记录末段的适用范围](../experiments/2026-12-05-auto-kv-capacity.md)。

## ADR-039：在统一资源主线上叠加模型激活生命周期

- 日期/状态：2026-12-05；用户要求无GPU期间继续建设，并明确累积优化。已实现，64项CPU通过，GPU待验。
- 决定：planner用生产/消费偏序规划transient复用；dense TP QKV、gate/up、SiLU通过out张量绑定固定arena，复用原graph lease、地址核对和归档合同。现有workspace/自动KV/fastpath保留，不另建优化分支。
- 度量：同时提供静态规划与按真实storage去重的资源账目。激活的独占声明总量不是旧分配器实际峰值，不产生可直接投入KV的预算信用。显式开启待验能力，后续同版本对照只切换arena。
- 证据与限制：[实现、CPU验证及GPU计划](../experiments/2026-12-05-activation-arena.md)；没有GPU收益结论，不恢复图启动加速。

## ADR-040：累计纳入每步输入、CPU页表与启动期host槽位

- 日期/状态：2026-12-05；用户要求继续实现、CPU验证，GPU后续统一测。累计76项CPU通过。
- 决定：同一arena入口增加固定step包，共享decode/prefill host/device槽位，以跨phase H2D event和原worker stream兑现生命周期；CPU页表固定容量，后端int计划状态独占。原图地址/租约/归档合同沿用，不增加独立优化分支。
- 启动期：权重host双缓冲接入schema；原拷贝/producer结束后主动释放引用，保存无地址合同与live bytes。该资源不归入模型图或KV预算。
- 证据与限制：[实现与CPU验证](../experiments/2026-12-05-step-resources.md)；固定整包上传存在字节数成本，待统一GPU测量；无新增GPU性能结论。

## ADR-041：累计arena正确性通过，无收益则不默认化

- 日期/状态：2026-12-06；Qwen3-32B BF16 TP4，GPU4–7，同版本两组各新SAVE/LOAD一次。
- 证据：图/eager、污染、跨组teacher/chunk logits与生成一致，LOAD零capture；每卡显存+18 MiB，allocated+6.997 MiB，吞吐+0.282%，进程启动慢0.288s。
- 决定：保留原workspace/自动KV收益及新合同实现，累计arena继续默认False。显式arena几乎成为额外常驻存储；未来选题优先证明能减少现有分配池实际占用，静态独占声明总量不作为可回收预算。停止本轮测量，不反复挑选单次性能。
- 范围：[完整结果](../experiments/2026-12-06-cumulative-schema-gpu.md)；未给fused/borrowed组合或权重host回收赋予GPU资格。

## ADR-042：以实际需求定容持久attention计划资源

- 日期/状态：2026-12-06；在原workspace/自动KV/fastpath基础上实现，78 CPU及Qwen3 TP4单次新SAVE/LOAD通过。
- 决定：合格后端和Qwen3签名下，初始化查询decode整数工作区需求并绑定精确storage；各bucket仍独占持久计划状态，沿用统一资源合同与图租约，无逐token查询、无新增开关。
- 证据：七份8 MiB→七份4591 B，allocated少55.969 MiB/rank、实际显存少60 MiB/rank；KV仍257页，所有固定logits与完整输出一致，LOAD零capture。作为合格形状默认行为保留。
- 范围与时间指标解释统一见[实验末段](../experiments/2026-12-06-compact-attention-workspace.md)；本轮确认显存收益。

## ADR-043：扩大资源生命周期优化，以模型净收益决定保留

- 日期/状态：2026-12-06；两条更大范围路径完成实现与GPU实验，均停止生产接入。
- 探索：通信、残差与归一化跨资源融合；attention整数规划固定为bucket状态，动态页表并入已有输入包。均沿用原schema、图租约与SAVE/LOAD，原workspace/自动KV/定容/fastpath保留。
- 结果：融合v2吞吐−6.36%；固定规划吞吐−0.63%、NVML不变；对应模型正确性通过。后续融合内核与one-shot检查没有明确收益。
- 决定：撤回本轮生产改动，不增加默认分支或实验开关；78份生产Python与此前定容快照逐文件一致，冻结原型、失败与收益数据保留。当前KV仅257 MiB/卡，更大显存选题转向长上下文物理KV提交/回收。

范围与证据：[融合实验](../experiments/2026-12-06-reduce-norm.md)、[固定规划实验](../experiments/2026-12-06-invariant-decode-plan.md)；新方向尚未实现，不把减少kernel/plan次数当作模型收益，不恢复图启动加速研究。

## ADR-044：图租约固定VA，KV引用决定物理驻留

- 日期/状态：2026-12-06；已实现，117 CPU与Qwen3-32B TP4/context4096新SAVE/LOAD通过。
- 决定：在既有KV、workspace、自动容量和持久化主线上增加`KVResidencyPlan`及CUDA VMM provider。图保留固定VA/owner，动态页组按请求、prefix及COW源pin引用提交/回收；跨迭代沿用原worker完成边界，逐token不扫描资源表。
- 账目：KV逻辑容量、虚拟跨度、物理resident bytes分别记录，不能把Torch allocated下降全部当真实物理回收。原workspace回收预算计算保持不变，新增Qwen3 context4096的相同后端资格供两组共同使用。
- 证据：C4/2048→32单次LOAD，请求后每卡少3972 MiB，trim后少4740 MiB，吞吐62.572→59.917 token/s。固定4096-token logits、完整生成、回收后再生成逐位一致，LOAD零capture。
- 取舍：显存收益明确，存在4.24%单次吞吐代价，因此保留显式`elastic_kv`选项，默认关闭；不改Foundry二进制，不另建执行分支。

范围与证据见[物理KV实验末段](../experiments/2026-12-06-elastic-kv.md)；粒度、碎片及映射成本尚可优化，当前结果不外推其他配置。

## ADR-045：连续物理slab摊薄KV映射成本

- 日期/状态：2026-12-06；在ADR-044上累积实现并保留，117 CPU及Qwen3-32B TP4新SAVE/LOAD通过。
- 决定：物理布局改为`[token,K/V,layer,head,dim]`，保持原逻辑Tensor接口；schema版本2声明目标32 MiB连续slab，按CUDA粒度和完整页对齐，每slab一次映射。保留原引用、prefix/COW、完成域、零初始化与图租约协议，不增加选项或执行分支。
- 证据：同768 MiB提交30.297→2.191 ms、回收22.396→1.688 ms。旧弹性→新弹性吞吐59.910→62.067 token/s（+3.60%）；同期常驻62.195。请求后/trim后每卡再少576/224 MiB，全模型受控输出一致，LOAD零capture。

范围、归档更新要求与单次测量边界见[映射成本实验末段](../experiments/2026-12-06-kv-mapping-cost.md)；保持显式`elastic_kv`，不以微观驱动提速替代模型净收益。

## ADR-046：在途prefill接入新发布的前缀KV

- 日期/状态：2026-12-06；已保留，120 CPU及Qwen3-32B TP4新SAVE/LOAD通过。
- 决定：chunk调度在prefix发布新节点后重新匹配未完成prefill的请求；仅前移进度，至少执行最后一个token。页替换先retain再drop，继续使用原prefix/COW、VMM驻留与worker完成协议；不新增执行分支或配置开关。
- 证据：同C4长相同prompt，实际prefill8192→3075 token，RPC45→17；吞吐62.239→122.094 token/s，请求后每卡再少192 MiB。CPU调度时间持平，完整输出与旧版及上一轮原SG一致，LOAD零capture。

范围与阶段计时说明见[修复实验末段](../experiments/2026-12-06-prefix-refresh.md)；尚未验证其他负载的GPU性能，跨框架数值引用上一轮，不作为同期重测结果。

## ADR-047：schema物理粒度驱动KV空闲页分配

- 日期/状态：2026-12-06；累计在ADR-044/045/046主线上保留，123 CPU与Qwen3-32B TP4新SAVE/LOAD通过。
- 决定：elastic路径按schema的blocks_per_group绑定位图空闲页池，先填活组空位，再开新组；保留固定VA、prefix/COW引用、worker完成域及原归档路径。合同版本3记录分配策略，无新用户开关。
- 证据：连续16波C4保留同2080缓存页，物理组104→66、NVML每卡少1216 MiB，四卡共少4.75 GiB；前缀命中、COW及输出均相同，无驱逐/重算。单次吞吐118.734→122.383 token/s，启动慢0.235s。

范围与证据见[紧凑分配实验末段](../experiments/2026-12-06-kv-packing.md)；+3.07%仅本次趋势，不外推其他负载；不移动已存活页，不恢复图启动优化，合同变化要求新SAVE。

## ADR-048：当轮前缀计算单生产者，完成后复用原KV

- 日期/状态：2026-12-06；在ADR-046/047等累计优化上保留，85 CPU及Qwen3-32B TP4/C4单轮新旧SAVE/LOAD通过。
- 决定：当轮按已完成页身份、处理位置与待算输入窗口识别同一内容，只允许一个选中生产者；消费者在下一迭代使用已有prefix刷新，最后token独立计算logits。只登记会发布内容的chunk，沿用原protected、COW pin、物理映射及worker完成域，无新配置或归档分支。
- 证据：prefill3075→2051 token，吞吐128.226→142.653 token/s（+11.25%）；prefill RPC少99.899ms，整批少100.952ms，decode基本不变、显存不变。跨版本输出一致，LOAD零capture。

范围与计时边界见[单轮实验末段](../experiments/2026-12-06-prefix-dedup.md)；只在当前已验证窗口去重，不外推任意公共前缀或其他负载的公平性与GPU收益。

## ADR-049：共同物理预算约束接纳，前缀回收对齐真实slab

- 日期/状态：2026-12-06；在ADR-044至048主线上累计实现，105 CPU及Qwen3-32B TP4/C64新旧SAVE/LOAD、跨版本完整输出通过。
- 决定：用schema区分固定VA容量、workspace节省和可用物理预算；准备后按最紧rank非KV占用绑定共同slab上限，分配器限制存活组数，调度按最大页需求及已完成共享页控制接纳。预算配置默认0，不新增执行引擎或恢复分支。
- 回收：缓存索引关联物理组、引用与访问年龄；组内未发布请求页、COW pin和组外后代都参与判定。只把实际能够释放整组的候选计为物理收益；目标回收保留其余prefix，无参数trim保持原清空语义。
- 归属：吞吐对照分别记录实际prefill与抢占；按组回收从同一缓存快照与LRU比较内容损失及CPU开销，避免把扩大KV预算的收益全部归给回收策略。
- 结果：LOAD冷批/再次访问吞吐+10.10%/+59.69%，抢占104/24→0/0，实际KV5024→7680 MiB/卡；目标回收释放6656 MiB/卡。组策略SAVE快照少逐出311节点、LOAD快照多23节点且CPU更慢，记录为已验证能力，不计稳定收益。

实测与适用范围见[预算与回收报告末段](../experiments/2026-12-06-memory-budget.md)；新配置需新SAVE，预算按准备时的非KV实占换算，当前结论不外推通用显存硬上限或任意负载收益。

## ADR-050：单次回收索引与跨组依赖范围

状态更新：2026-12-06按用户指定撤回，恢复ADR-049冻结实现；以下为历史决策与实验数据。

- 日期/状态：2026-12-06；累计在ADR-049上保留，111 CPU及Qwen3-32B TP4/C64新SAVE/LOAD、回收后完整输出通过。
- 决定：回收事务一次建立组引用、出边及候选堆，只更新受影响组；先去掉被更长兄弟边覆盖的终止叶，再按token损失/年龄选择组。无法直接释放时处理该组的跨组后代范围，避免逐叶LRU把大量前缀同时截短。索引事务结束即丢弃，不把动态pin校验放入每token常规路径。
- 边界：沿用请求/COW引用、未发布活页及group0约束，确定性序号仅属CPU缓存元数据；分配压力按实际所需页数批量回收，原预算、VMM、图地址与归档合同不变。
- 证据：当前缓存纯CPU旧组策略660.2→新35.5 ms；同1 GiB KV较LRU命中4896→9168 token，两种历史状态也更多。GPU实际prefill少3.39%，但LOAD吞吐低5.22%，调度重放decode RPC117→146；将回收收益和吞吐回退分别记录。

适用范围见[实验末段](../experiments/2026-12-06-prefix-reclaim.md)；策略是启发式，不保证任意请求分布下最优，当前不宣称吞吐收益，也不以追加重复测量消除不利结果。

## ADR-051：当轮小批decode复用prefill前向

状态更新：2026-12-06按用户指定撤回，恢复ADR-049冻结实现；以下为历史决策与实验数据。

- 日期/状态：2026-12-06；累计在ADR-050上保留，115 CPU、Qwen3-32B TP4/C64新旧SAVE/LOAD和完整输出通过。
- 决定：保留原调度与前缀回收；预算模式下，同轮存在prefill且decode不超过配置max_batch的四分之一，将其编码为单token chunk走原batched prefill。较大decode批与纯decode轮继续使用持久图，不等待未来请求凑批。
- 合同：原token容量、KV页表、复制pin和serial-worker完成域不变；一次前向后按原顺序完成decode与prefill。无模型kernel、持久化身份或用户开关变更；混入的decode单独计数。
- 验证：对照保持同240物理组与新回收策略；检查9168命中token、121904逻辑prefill token、完整输出、RPC次数及服务器端TTFT/TPOT。
- 结果：独立decode RPC146→73，prefill RPC647不变，命中及逻辑计算量不变；LOAD吞吐66.639→67.766（+1.69%）、SAVE−0.57%，KV峰值不变、NVML最多+2 MiB/卡。保留调用合并能力，记录为小幅趋势，未宣称稳定模型收益。

结果与资格见[混合执行报告末段](../experiments/2026-12-06-mixed-decode.md)；固定阈值及混合形状不外推其他模型/配置。


## ADR-052：恢复用户指定的预算接纳合格版本

- 日期/状态：2026-12-06；用户要求回退并优先确保吞吐不下降。已恢复ADR-049对应的`memory-budget-20261206/source-v3.tar.gz`，81份生产源码及全部190份快照文件逐字节一致。
- 决定：保留物理预算接纳、首版按组回收、在途去重及更早累积优化；撤回ADR-050/051生产接入。历史源码、原始实验与退役测试保留，不建立长期并行实现。
- 验证：服务器105 CPU通过；同一原合格归档、Runtime、Qwen3-32B TP4/C64配置，原冻结源与回退源各一次LOAD核验输出、资源及吞吐。

最新结果与计时边界见[回退记录](../experiments/2026-12-06-budget-rollback.md)；源码身份保证恢复原执行逻辑，单轮时间仍受运行波动影响。

## ADR-053：KV内容生产合同消除动态提交清零

- 日期/状态：2026-12-06；在ADR-052指定基线上累计实现并保留，86 CPU、新SAVE/LOAD及Qwen3-32B TP4/C64完整输出通过。
- 决定：schema版本4声明有效KV由模型写入或COW复制生产，读取受页表和末页有效长度约束。动态物理组不再整组清零，常驻group0继续零初始化；弹性KV恢复内容为`discard`，诊断显式清零保留。
- 验证：新SAVE污染245个非padding组为NaN后仍与原输出一致；LOAD累计清零7840→32 MiB/卡，冷批吞吐63.537→63.775 token/s，物理KV7680 MiB/卡、预算240组、调度执行量及实际显存不变。再次访问没有新增commit，计时变化不归因本改动。
- 范围：只改三份生产文件，不改变已恢复的调度/回收策略，不修改Runtime分配器；新合同使用新SAVE归档。

实测与适用范围见[初始化精简报告末段](../experiments/2026-12-06-kv-initialization.md)；本轮确认删除多余工作与未观察到吞吐回退，不将单轮趋势当作稳定提速，不把显存账目差额当作可直接回收量。

## ADR-054：共享串行图临时池，以吞吐门槛筛选显存优化

- 日期/状态：2026-12-06；在ADR-053上保留图池共享，90 CPU、新SAVE/LOAD、28图logits及完整生成通过。
- 决定：schema声明跨bucket串行完成域和logits至下一次执行前的内容生命周期；SAVE共用capture pool，归档后以保留graph owner的视图借用输出，释放原allocator Tensor占用。LOAD恢复原地址，所有图释放租约后关闭owner。
- 结果：同Qwen3-32B TP4/C64、240物理KV组，实际显存两次均少114 MiB/卡；图池版首次及复核吞吐均高于本轮基线，prefill量、命中、抢占和输出相同。
- 撤回：后续浮点工作区定容再省118 MiB/卡、数值通过，但两次对照均降低冷批吞吐，复核为−3.43%。恢复图池单项冻结源码`graph-memory-20261206/source-v1.tar.gz`，原型与数据保留，停止该定容路径。

证据与适用范围见[共享图内存报告末段](../experiments/2026-12-06-graph-memory.md)；不将中间高吞吐值作为稳定收益，也不以新增显存收益掩盖吞吐回退。

## ADR-055：prefill借用图池未获足够物理收益，撤回

- 日期/状态：2026-12-06；在ADR-054上实现三版并完成模型验证，全部撤回，82份生产源码恢复为ADR-054冻结版。
- 实现：schema声明串行临时内容；prefill借用整段inactive图存储，LOAD恢复地址，持久计划在池外分配。另试warmup共池及连续虚拟段合并。
- 证据：最终每卡借用64 MiB、无额外segment分配，但原常规池物理占用基本保留，NVML仅少2 MiB；冷批63.512→62.928、再次访问201.200→195.113 token/s。60 CPU、新SAVE/LOAD、28图logits与完整输出通过。
- 决定：保留退役原型和证据，不增加默认执行路径。重新启动此方向前，先证明可释放的物理backing及其所有权；不将借用量、allocator账目或准备期低值代替请求期显存收益。

证据与计时边界见[实验末段](../experiments/2026-12-06-prefill-graph-memory.md)；单轮性能变化的底层原因未隔离，按用户吞吐优先要求撤回，原图恢复加速研究继续暂停。

## ADR-056：词表并行greedy结果合同，单次LOAD记录

- 日期/状态：2026-12-06；用户要求接入已有的词表并行greedy优化，仅做一次简单运行，不设性能对照组。累计在ADR-054保留主线上实现。
- 决定：各rank沿用局部词表GEMM，先求局部最大值，再通过原TP通信汇集FP32候选，按rank顺序选择全局token ID。schema持久化输出、有效词表、并列规则与完成域；诊断完整logits走独立CPU/Gloo汇集，生成使用4 KiB候选buffer。
- 验证：56 CPU；新SAVE/LOAD各28图输出等于完整logits argmax；Qwen3-32B TP4/C64、2048→32的全部输出匹配既有正确性样本，LOAD零capture。
- 单次LOAD：吞吐60.753 token/s、请求后24353 MiB/卡、进程启动18.775s。保留接入，收益状态为未作对照；fastpath归档身份更新为`dense-decoder-v3-vocab-greedy`。

- 后续统一预热/诊断顺序，两组LOAD各一次：吞吐65.680→63.107 token/s（−3.92%），prefill26.473→27.546s、decode1.894→1.956s，NVML少98 MiB/卡。生产实现保持原样；输出与执行序列相同，82.1%新增耗时来自无词表投影的prefill。见[分段对照](../experiments/2026-12-06-vocab-greedy-matched.md)。

来源与边界见[单次实验末段](../experiments/2026-12-06-vocab-greedy.md)及[统一口径对照末段](../experiments/2026-12-06-vocab-greedy-matched.md)；单轮仍不能判定稳定回退，当前不宣称提速或无吞吐回退，算法采用词表并行top1，schema提供合同及持久化接入。

## ADR-057：融合greedy候选归约，保留输出合同与小通信buffer

- 日期/状态：2026-12-06；在ADR-056上累计修复并保留。B1输出路径原候选27.07µs慢于完整logits17.47µs，反向阶段诊断显示主干差异不稳定。
- 决定：局部max、ID生成和候选写出融合一个kernel，汇集后的全局选择融合一个kernel；保留4 KiB对称buffer、CPU参考、原图输出租约与完整logits诊断。GPU边界语义保持一致。
- 合同：`model_output`版本2、`cuda_reduction=fused-candidate-and-select-v1`，fastpath身份`dense-decoder-v4-fused-vocab-greedy`，已完成新SAVE。
- 验证：25 CPU、GPU边界、TP4输出微基准、新SAVE及三个LOAD各28图和完整输出通过。B1融合输出12.06µs；模型吞吐完整logits/原greedy/融合版66.394/65.767/67.015 token/s，融合版少100 MiB/卡。

证据与边界见[融合修复记录末段](../experiments/2026-12-06-greedy-fused.md)；单轮模型趋势不等同稳定收益，也不把全部整批差异归因于融合。LOAD启动本轮相对完整logits多0.388s，启动优化仍暂停。

## ADR-058：物理核放置与 norm 后端预绑定

- 日期/状态：2026-12-06；在ADR-057上累计保留。诊断发现rank之间SMT争用，norm每次prefill重复选择后端257次。
- 决定：按调用方cpuset和GPU NUMA选择不同物理核，Ready前绑定执行线程；norm后端、PDL和设备能力在准备时绑定，热路径直接调用原kernel。GPU资源和原Runtime路径保持一致。
- 合同：`norm_dispatch`版本1持久化后端选择及源码hash，纳入execution digest；fastpath身份`dense-decoder-v5-prepared-norm`，新SAVE通过。CPU放置是运行时属性，排除出GPU归档身份，提供`--no-worker-cpu-affinity`。
- 验证：42 CPU通过、1跳过；GPU norm逐位一致，新SAVE及三LOAD各28图与完整输出通过。三组LOAD各一次，基线/仅绑核/累计版65.617/64.968/66.750 token/s，累计+1.73%、prefill少0.689s、显存不变；同192 token形状P99从65.67降至36.72ms。

证据与边界见[主机长尾记录末段](../experiments/2026-12-06-prefill-host.md)；绑核在正式组没有独立吞吐收益，不能独占CPU或消除所有外部干扰。累计版80 token长尾补充诊断未复现，仍需区分趋势与稳定收益；decode与启动本轮较基线增加，原图启动加速研究继续暂停。

## ADR-059：prefill行投影输出借用，保留decode策略

- 日期/状态：2026-12-06；在ADR-058上累计实现并保留，仅3份生产文件增量。
- 决定：prefill作用域临时启用原通信输出借用；独立embedding残差保活，行结果在下次collective前由norm与后续投影消费。退出恢复原decode策略，无新增同步。
- 合同：`prefill_row_output`版本1记录storage/范围、内容生命周期、消费者及完成域，进入原execution digest；新SAVE通过，fastpath模型身份不变。
- 结果：Qwen3-32B TP4/C64两组LOAD各一次，吞吐69.373→69.643 token/s（+0.39%），prefill少64.4ms，NVML均24351 MiB/卡。32 CPU、TP4错位覆盖检查、新SAVE与两LOAD各28图及完整输出通过。

证据与边界见[免复制记录末段](../experiments/2026-12-06-prefill-borrow.md)；本轮没有实际显存节省，微小吞吐趋势不等于稳定收益或通用无回退。候选仍出现prefill长尾，未宣称尾延迟改善；图启动加速研究继续暂停。

## ADR-060：核心算子的公开调用方资源交由 schema 管理

- 日期/状态：2026-12-06；用户暂停ADR-059进一步调优并保留，第一阶段在原主线上累计实现。
- 决定：扩展原arena和生命周期规划，绑定投影/SiLU/norm/paged attention公开out，关联原workspace和StepResources元数据；原计算后端及算法保留。准备时规划与绑定，热路径仅取视图并调用。
- 合同：`operator_resources`版本1、arena版本2进入原execution digest和图租约；入口`--operator-resources`，开启需新SAVE，关闭时保持原归档配置身份。
- 验证：58 CPU及元数据补充后21项复验通过；Qwen3-32B TP4/C64新SAVE/LOAD各28图、NaN污染、地址稳定及完整输出通过，LOAD零capture。385逻辑输出在每rank复用3槽、7.125 MiB。

- 后续同配置LOAD开关各一次，实际少4 MiB/卡，吞吐+0.36%、启动少0.194s；输出与执行量相同，生产未改、默认状态保留。见[对照记录](../experiments/2026-12-06-operator-resource-load.md)。

本阶段默认关闭，7.125 MiB为规划容量而非实际显存收益；单轮小幅趋势不证明稳定提速或通用无回退。RoPE输出、后端私有存储和局部logits保留原所有者，GPU资格限所测配置；详见[实现与证据](../experiments/2026-12-06-operator-resources.md)。

## ADR-061：保持计算容量的cuBLAS/attention工作区共享

- 日期/状态：2026-12-06；在ADR-060基础上累计实现，显式入口默认关闭。
- 审计：初始化默认stream与执行stream各持有独占32 MiB cuBLAS段，Ready和请求后保留；执行stream与128 MiB attention scratch串行使用。
- 决定：在原schema共槽，在首次GEMM前通过离线原生绑定库接管执行stream缓存，保留原32/128 MiB容量、算法与Foundry v4。统一合同、图租约和新SAVE/LOAD，热路径不新增操作；初始化默认stream不变。
- 验证：47 CPU及修正关闭协议后12项复验，GPU覆盖/解绑、新SAVE与两LOAD通过。Qwen3-32B TP4/C64各一次LOAD，实际少32 MiB/卡，吞吐−0.09%、启动少0.484s，完整输出、工作量及KV一致。

单轮吞吐尚未取得严格无回退结论，保留默认关闭，不重测挑优；证据、关闭阶段失败修正及后端范围见[实验记录](../experiments/2026-12-06-blas-workspace.md)。


## ADR-062：schema规划不可变权重的紧凑物理布局

- 日期/状态：2026-12-06；在ADR-061与既有主线上累计实现，显式入口默认关闭。
- 依据：Qwen3-32B TP4大矩阵逐个分配有约226 MiB/rank取整空间；常驻权重采用不同非重叠视图，共用连续根分配。
- 决定：meta阶段规划和绑定，原loader直接填入；保留权重精度、形状、tied别名及原计算。统一合同、计账和图租约，需新SAVE，热路径无新增操作。
- 验证：44 CPU及补充后3项复验通过；单GPU rank0两组各一次加载，实际权重分配段少226 MiB、总reserved净少224 MiB，参数容量及每参数抽样一致。完整LOAD单轮任务已准备。

- 2026-12-07补齐同配置LOAD各一次：实际NVML少224 MiB/卡，吞吐+1.74%，启动少0.099s；新SAVE和两LOAD完整输出、28图及同执行量通过，生产源码未改。

默认关闭；单轮性能趋势不等同稳定提速，总耗时差的一部分来自RPC之外。配置、原始证据与边界见[LOAD对照](../experiments/2026-12-07-weight-layout-load.md)。

## ADR-063：非采样prefill与后继CPU调度流水化

- 日期/状态：2026-12-07；按用户授权在现有累计实现上接入，当时默认关闭，后续由ADR-064改为默认启用。
- 决定：有序Pipe在非采样prefill接收时返回队列回执，coordinator提前推进逻辑进度和后继调度；worker前向末尾记录event，下一命令在VMM/attention/共享存储操作前drain。采样结果真实完成后才发布，最终采样轮仍即时排出KV释放。
- 合同：单个当前执行命令与一个后继计划，GPU计算仍串行；沿用原共享资源及图地址，主机开关不进入归档身份，Runtime v4不变。关闭/诊断/错误仍走原整组协议。
- 验证：76 CPU，新SAVE及同版本开关两LOAD各一次；Qwen3-32B TP4/C64吞吐+7.40%，显存不变，完整输出与执行量一致，LOAD零capture；首版延后空闲KV释放的问题已修正并重验。

该轮仅实现非采样prefill的主机/GPU流水，decode设备token直连随后由ADR-064接入；单轮趋势及完整证据见[实验记录](../experiments/2026-12-07-schedule-overlap.md)。资源schema与图恢复方向继续暂停。

## ADR-064：默认流水与跨prefill保留的decode设备token引用

- 日期/状态：2026-12-07；用户要求移除prefill开关、默认启用，并在同配置验证decode增量收益，已完成。
- 决定：fastpath greedy decode以两组设备token槽连接相邻图输入，CPU用`DeviceToken(slot,ticket)`提前调度；结果收集不废弃设备引用，直到槽位代次覆盖。未决请求不被抢占重算，CPU实际输出与EOS在真实完成后发布；已知上限不额外提交，提前EOS的已接收后继结果丢弃。
- 执行/恢复：worker event保护VMM、后端计划、输入与输出复用，空闲和关闭排空。relay为进程本地执行资源，在Ready前分配、不进图归档；Runtime v4与归档身份不变，不增加产品开关。
- 验证：95 CPU、新SAVE及两组各一次LOAD、完整输出/28图/零capture、EOS与缓存复用通过。同Qwen3-32B TP4/C64，在默认prefill流水上吞吐+1.45%，显存及执行量相同；首版设备引用未跨prefill保留的结果单独冻结。

固定配置单轮趋势，GPU计算仍串行；当前范围及证据见[decode流水记录](../experiments/2026-12-07-decode-relay.md)。

## ADR-065：prefill行投影两块计算/通信流水，验证后默认关闭

- 日期/状态：2026-12-07；用户要求实现此前五项中的第2项，首版实现与实验完成，未取得净收益。
- 决定：行数≥128时按两块在原计算流GEMM、专用通信流multimem归约；原TP buffer分区，块完成event和末尾join维持共享存储及signal顺序。原BLAS/attention同流，decode计算及设备token流水保留。方案进入现有合同，开启需新SAVE，不修改Runtime二进制。
- 验证：98 CPU、TP4分块偏移、新SAVE/两LOAD完整输出/28图/零capture、EOS/复用通过；同源码开关各一次LOAD，Qwen3-32B TP4/C64吞吐77.106→72.374（−6.14%）、显存不变。局部时间线确有重叠，但单项调用也变慢。
- 结论：保留`prefill_tp_pipeline`默认关闭的实验实现，停止本轮调参；原默认prefill主机流水及decode直连保持开启。

固定配置单轮结果，不推论其他粒度/原生提交方案；证据及边界见[实验记录](../experiments/2026-12-07-tp-row-pipeline.md)。

2026-12-07后续决定：用户要求撤回ADR-065无收益实现。生产代码、配置/CLI及活动测试已移除，冻结源码和实验记录保留；两项此前默认流水不受影响。

## ADR-066：SAVE 预备 prefill MLP 段，LOAD 统一恢复

- 日期/状态：2026-12-07；按用户要求实现第3项首版，已通过GPU正确性，暂无明确收益。
- 决定：把每层128/192行的MLP算子序列作为段图，和decode共用GraphManager、Foundry归档、共享图池及资源租约。LOAD直接交接图，请求期消费原tp:buffer；只对MLP独立行padding，动态attention/KV仍在原路径，128行以下eager。
- 验证：108 CPU、新SAVE/两LOAD完整输出、原28个decode图、零LOAD capture、EOS/复用通过；每rank恢复128段图并重放41920次。同Qwen3-32B TP4/C64开关各一次LOAD，77.037→76.809 token/s（−0.30%），启动多0.392s，每卡多14 MiB。
- 结论：保留`prefill_segments`默认关闭的实验入口；原默认prefill主机流水及decode直连继续开启，前轮GEMM/TP两块实现已撤回。

单轮无明确收益，覆盖范围和额外padding工作量见[记录](../experiments/2026-12-07-prefill-segments.md)。

2026-12-07后续决定：按用户要求撤回ADR-066的MLP段图生产实现、配置/CLI与活动测试，冻结源码和实验记录保留；90份生产源码回到此前合格基线。

## ADR-067：不同请求的 prefill/decode 独立提交与统一完成

- 日期/状态：2026-12-07；撤回MLP段图后按用户要求继续其他候选，已实现并取得单轮正向趋势。
- 决定：原decode图与独立prefill stream/通信/activation/step存储并行提交，ready event位于COW/VMM更新之后、decode之前；末尾join汇入原worker完成协议。同迭代合并一次RPC，沿用设备token ticket与延迟EOS处理。原资源plan复用，开启需新SAVE，无新Runtime分支。
- 验证：99 CPU、新SAVE/两LOAD完整输出/28图/零capture、EOS/复用通过；Qwen3-32B TP4/C64各一次，75.582→78.449 token/s（+3.79%），每卡多174 MiB。保留`prefill_decode_overlap`默认关闭的显式入口，作为下一项实验累计基线。

单轮及收益归因边界见[记录](../experiments/2026-12-07-prefill-decode-overlap.md)，未把全部收益归于GPU kernel重叠。

## ADR-068：通用 non-fused 加载复用有界权重流水

- 日期/状态：2026-12-07；在ADR-067上继续尝试第5项，已实现并取得单轮启动正向趋势。
- 决定：沿用现有WeightPipeline与资源合同，分配最终参数存储后启动CPU生产者，双64 MiB host槽与主线程H2D重叠；全部权重完成后才进入原图物化，Ready前释放staging。原fused InitPlan不变，不修改图恢复算法。
- 验证：103 CPU、新SAVE/两LOAD完整输出/28图/零capture、EOS/复用通过。两组均开启prefill/decode并发，仅切换加载；启动19.278→18.834s（−2.31%），吞吐/显存持平。保留`overlap_weight_loading`默认关闭的显式入口，需要新SAVE。

单轮启动差额尚未证明稳定，未覆盖按层首次推理流水；证据见[记录](../experiments/2026-12-07-weight-load-overlap.md)。

## ADR-069：完整非采样 prefill 持久化与双槽规划

- 日期/状态：2026-12-07；按用户要求保留worker准备流水、继续下一项优化，已实现并取得单轮正向趋势。
- 决定：MLP段图失败后，尝试把常见非采样prefill的整个模型执行变为一次重放；128×1、192×2各两规划槽，固定FA3元数据地址，每轮只更新内容。沿用GraphManager与原归档/资源合同；私有prefill图池保持既有decode并发，图销毁先于资源释放。
- 取舍：首版64+64形状因auto选择FA2而被准备检查拒绝，排除该形状并保留原执行；采样及其他形状同样保持eager，不改chunk或GEMM行数。所有此前累计能力继续开启。
- 验证：118 CPU，新SAVE及两LOAD完整输出、28个decode图、零LOAD capture、EOS/复用通过；同Qwen3-32B TP4/C64各一次LOAD，78.075→81.500 token/s（+4.39%），整批少1.103s，每卡多78 MiB、启动多0.311s。保留`prefill_graphs`默认关闭，需新SAVE。

适用说明：单轮正向趋势，整段重放与固定元数据的贡献尚未拆分；未恢复图恢复加速或资源schema研究。证据及边界见[记录](../experiments/2026-12-07-prefill-graphs.md)。


## ADR-070：整段 prefill 图累计覆盖 FA2 页尾

- 日期/状态：2026-12-07；用户接受整段图收益及显存成本，继续累计优化，已实现并取得单轮小幅正向趋势。
- 决定：CPU回放确认剩余eager以80×5短查询为主；原整段图加入16×1、32×2、64×4、80×5双槽FA2图，不改变chunk、调度或GEMM行数，复用既有SAVE/LOAD、独立prefill资源与准备流水。
- 验证：119 CPU、新SAVE及两LOAD完整输出/28个decode图/零capture/EOS和复用通过；同配置吞吐81.268→82.334 token/s（+1.31%），整批少0.326s，每卡多118 MiB。新增122次重放，保留`prefill_tail_graphs`默认关闭，需要新SAVE。

适用说明：固定配置单轮；FA2图模式包含tile/merge布局变化，不把全部收益归因CPU提交消除。证据及下一步边界见[记录](../experiments/2026-12-07-prefill-tail-graphs.md)。


## ADR-071：优先缩短持久化 prefill 图内部的准备路径

- 日期/状态：2026-12-07；用户要求参考失败反思选择最高优先级并实施，已实现并取得单轮正向趋势。
- 依据：GEMM分块与MLP段图无净收益，准备流水/整段图有效，页尾图累计覆盖93.59%的prefill token；本轮转向单GPU相邻算子融合，保留已合格的GEMM和通信协议。
- 决定：paged prefill的Q/K整理、归一化、RoPE及KV写从7个kernel合为1个，保留BF16 norm边界，适配VMM token stride；准备时绑定，沿用原图池、资源合同及SAVE/LOAD，decode与参考路径保持。
- 验证：131 CPU、局部GPU默认BF16容差、新SAVE及两LOAD完整token/28个decode图/零capture/EOS和复用通过；同配置吞吐82.386→85.102 token/s（+3.30%），整批少0.793s，每卡少16 MiB，启动持平。保留`prefill_qkv_fusion`默认关闭，需要新SAVE。

适用说明：固定配置单轮；Q/K中间值有少量舍入差异，未宣称逐位等价；局部event时间包含主机间隙，不代替模型指标。证据见[记录](../experiments/2026-12-07-prefill-qkv-fusion.md)。


## ADR-072：根据采样语义裁剪 prefill 末层无消费者计算

- 日期/状态：2026-12-07；用户要求在QKV准备融合上继续优化，已实现并取得单轮小幅吞吐趋势。
- 决定：非采样prefill只需保留各层KV，末层写完KV后提前结束。保留packed GEMM形状及K/V算术，融合准备仅启动K/V head；混合采样仍完整执行。由Framework选择边界，原SAVE捕获裁剪图、LOAD恢复，沿用同一资源与完成协议。
- 验证：133 CPU、局部GPU backing逐位、新SAVE及两LOAD完整token/28个decode图/零capture/EOS通过。同配置吞吐85.150→86.046 token/s（+1.05%），整批少0.251s，每卡少2 MiB，但启动多0.471s；保留`prefill_kv_only`默认关闭，需要新SAVE。

适用说明：固定配置单轮，启动回退未归因；局部GPU KV与全模型token检查是不同证据，不宣称全模型GPU KV逐位验证。记录见[实验](../experiments/2026-12-07-prefill-kv-only.md)。


## ADR-073：按decode就绪状态联合选择合批预算与持久化执行形状

- 日期/状态：2026-12-07；用户授权实现并各一次LOAD比较吞吐及decode等待，已验证并保留。
- 决定：没有ready decode时将prefill预算扩至4个完整chunk，有decode恢复原预算；不引入凑批等待。较大图与容量由Framework统一声明，SAVE准备、LOAD绑定，复用现有流水及完成协议。
- 验证：144 CPU、新SAVE及两LOAD完整输出/28图/零capture/EOS通过。吞吐85.827→98.344 token/s（+14.58%）、整批少3.037s，每卡多110 MiB、启动多0.642s。token间隔平均+0.317ms、P95 +8.023ms，P99/最大值下降；保留`coalesce_prefill`默认关闭，开启需新SAVE。

适用说明：固定配置单轮，token发布间隔包含执行与调度，并非纯GPU排队；P95有代价，收益不能全归因kernel重叠。证据见[记录](../experiments/2026-12-07-prefill-coalescing.md)。


## ADR-074：把首 token 采样纳入原有设备 relay 与调度流水

- 日期/状态：2026-12-07；用户要求保留合批并继续优化，已实现、验证并保留。
- 决定：采样prefill采用提前回执和设备future，联合decode/prefill样本共用ticket不同槽行；复用原完成/EOS/资源边界，不新增图或归档合同。
- 验证：148 CPU及两LOAD完整输出/28图/零capture/EOS通过，批次与图执行量相同。吞吐98.143→101.035 token/s（+2.95%），显存不变、启动多0.446s；token间隔平均44.072→35.193ms、P95 87.983→51.155ms。保留`prefill_token_relay`默认关闭，原归档可复用。

适用说明：单配置单轮，P50间隔略升；间隔改善包含发布时机变化，不能等同GPU排队缩短。证据见[记录](../experiments/2026-12-07-prefill-token-relay.md)。


## ADR-075：不保留本次连续 prefill 深度两批队列

- 日期/状态：2026-12-07；用户授权减少逐批主机等待，完成实现与两组单次LOAD，已撤回无收益增量。
- 结果：152 CPU及两LOAD正确性通过，吞吐100.965→99.662 token/s（−1.29%）、显存不变，decode P95 51.446→58.164ms。96次排队被启用，222次遇到KV映射边界，主机同步仍472次。
- 决定：保留合批和首token流水合格主线，冻结本次队列源码/测试/证据；继续此方向前需定位映射与槽位复用的实际关键路径，不直接扩大队列深度。

适用说明：固定配置单轮，无收益针对本次双槽与映射边界；同步计数不等于耗时，不能据此否定其他GPU流水设计。见[实验](../experiments/2026-12-07-prefill-queue.md)。


## ADR-076：不保留改变chunk切分的接纳期KV预分配

- 日期/状态：2026-12-07；用户要求继续探索流水，完成请求接纳预备及两组单次LOAD，已撤回。
- 结果：160 CPU及两LOAD正确性通过，吞吐101.098→93.134 token/s（−7.88%）、decode P95 51.089→590.754ms；KV更新244→4次，但代表rank主机累计只少0.073s，未命中图的prefill批次53→85。
- 决定：保留合批/首token流水主线，冻结本次候选及测试；资源准备前移须联合检验调度形状和图覆盖，不以映射次数改善替代模型收益。

适用说明：固定配置单轮，多项执行形态同时变化，尚未单独分离回退贡献；不否定保持执行形状的资源预备。见[实验](../experiments/2026-12-07-kv-admission-preparation.md)。


## ADR-077：不保留本次补齐采样 prefill 图

- 日期/状态：2026-12-07；已实现、新SAVE及各一次LOAD验证，撤回无收益增量。
- 结果：152 CPU及GPU正确性通过；两采样图每rank命中36次，旧图/调度保持。吞吐101.420→100.800 token/s（−0.61%），decode平均/P95/P99略升，每卡多6 MiB。
- 决定：保留首token流水主线及冻结实验；继续前先分离padding计算与剩余提交关键路径，不以图命中增加替代模型吞吐收益。

适用说明：固定配置单轮；尚未分离padding与已有流水隐藏提交开销的贡献。见[实验](../experiments/2026-12-07-sampling-prefill-graphs.md)。


## ADR-078：持久化 Tensor Core decode 与固定容量动态 split

- 日期/状态：2026-12-08；已实现、新SAVE及两场景各一次LOAD验证，有收益并保留。
- 决定：合格执行签名自动选择FA2 Tensor Core decode，动态split使用固定padded容量和原workspace；query indptr及后端策略进入原ExecutionResources合同，需新SAVE。沿用原图生命周期，不增加CLI开关。
- 结果：短单请求吞吐+3.12%、热前缀C16 +17.00%，稳定间隔分别少2.67%/13.74%，显存不变；33 CPU、跨长度重放、完整输出及零LOAD capture通过。关闭split的首版记录保留，最终使用动态split版。

适用说明：固定Qwen3-32B/TP4/H20配置每组一次，短请求尾部小幅增加、启动多0.088–0.394s；其他执行签名不扩展资格。原始证据与最终归档见[实验](../experiments/2026-12-08-tensor-core-decode.md)。

## ADR-079：共享准备kernel与按消费者缩小decode上传

- 日期/状态：2026-12-08；已实现、完整SAVE/LOAD验证，有收益并保留。
- 决定：合格paged decode复用prefill Q/K norm、RoPE与strided KV写kernel，新增执行合同并新SAVE；输入包仅上传被读取的前四字段，固定资源布局及完成event保持。
- 结果：相对TC基线短请求/C16吞吐+6.09%/+8.92%，显存少6 MiB/卡；同机SG整批领先2.40%/23.50%，稳定decode短请求慢2.06%、C16均值基本持平。LOAD输出一致、零capture，94份最终源码冻结。

适用说明：固定配置单轮；紧凑上传版C16出现一次跨请求共同停顿，稳定P99升至18.932ms，未归因，下一步优先定位；不以整体吞吐宣称纯decode及尾延迟全面领先。证据见[实验](../experiments/2026-12-08-decode-prepare.md)。

## ADR-080：以页表替代decode的完整槽列表

- 日期/状态：2026-12-08；已验证，有C16吞吐与发布延迟收益并保留；固定FA2 planner候选撤回。
- 决定：paged attention直接消费scheduler已持有的页号，不展开/传输context token槽；图、设备包、逻辑分配/COW及prefill形状保持，复用原归档。
- 结果：短请求吞吐持平，C16 +1.25%；调度3.944→0.082ms、发布到客户端4.868→0.487ms，显存不变。57 CPU和全部LOAD输出/零capture通过。
- 定位：约第32token的同类停顿对应KV映射更新8.56–10.50ms；后续优先预算内物理准备，不能重复提前逻辑页申请的失败路径。

适用说明：单轮；C16稳定P99下降但全段P99上升，共同停顿尚未消除；固定planner局部正确但整批无收益，已撤回。见[实验](../experiments/2026-12-08-decode-gap.md)。

## ADR-081：预算内预映射物理组，保持逻辑页懒分配

- 日期/状态：2026-12-08；CPU及LOAD验证，有尾延迟收益并保留。
- 决定：进入decode时预览64token需求、最多4个后续物理组，通过原tracker/VMM边界提前提交；不提前逻辑分配或改变prefill形状。实际引用优先于预留，idle/trim归还未使用backing，原物理上限保持；复用既有归档，无新增开关。
- 结果：C16吞吐+3.49%，稳定P99 17.191→10.333ms、全段P99 19.452→10.554ms，显存不变；短请求持平。稳定段映射1→0/每rank，53 CPU、输出/零capture/EOS/trim通过。

适用说明：固定配置单轮，64token/4组前瞻不能消除所有负载的中途映射；全段最大22.929ms仍在入场阶段，见[实验](../experiments/2026-12-08-kv-lookahead.md)。

## ADR-082 并行拓扑、图内计划和调度策略分离

2026-12-13 采纳。DP 只负责副本隔离和路由，TP 与 EP 在每个副本内决定张量、专家与 KV 归属。新增调度优化按能力条件注册，避免三套入口分别开启。模型构造和权重读取共用分片范围，通信和注意力按同一布局准备。

图内选择在 SAVE 确定，由工作组提交版本化执行计划。LOAD 直接绑定分组与通信参数，保留后端资格校验。运行期策略可在同一归档上更改。历史归档仍需原配置和环境。新计划版本变化需要明确兼容处理或重新 SAVE。见[执行契约](interfaces.md#并行执行计划)和[验收记录](../experiments/2026-12-13-architecture.md)。

## ADR-083 启动计划按资源能力绑定

2026-12-13 采纳。用[同一份启动计划](../../ember/execution/startup.py)区分 SAVE 能确定的静态对象与 LOAD 才能确定的设备、地址和库路径。原生传输的接入条件是存储已经绑定、数据类型及目标布局受支持。按 rank 持久化文件范围和目标视图，不持久化进程地址。DP 共享原 checkpoint 的文件页，EP 在填充中转缓冲时合并 up / gate 块。

[验证记录](../experiments/2026-12-13-startup-integration.md)保留了两项取舍。专家预热留在 decode 捕获池外，避免改变图布局及把首次编译推迟到请求。完整模型副本按需映射，撤回增加端到端启动时间的全量预映射。

## ADR-084 只在 LOAD 期间跨副本汇集权重

2026-12-13 采纳。相同权重索引允许 DP4 的每个 TP1 副本只读四分之一原始权重。用临时 CUDA VMM 缓冲区做 AllGather，汇集结果直接落到已有模型存储。Ready 前结束跨副本同步并释放映射，服务期继续由各副本独立调度。无需重新 SAVE。

[实验记录](../experiments/2026-12-13-dp-nvlink.md)对比了完整加载、NCCL 原地汇集和直接对端读取。NCCL 原型的建组与销毁代价较高，请求期每卡还多用约 212 MiB，最终保留直接读取方案。

2026-12-13 更新。符合条件的 DP4 LOAD 默认用 NVLink 汇集。新库直接用索引读取分片，在 H2D 期间填充另一主机槽，消除大文件解除映射的尾部等待。meta 模型仅建立形状，CUDA 初始化与主机依赖准备重叠。控制面保持各副本独立 tokenizer，版本号按普通字符串传递，避免反序列化时导入 PyTorch。图恢复和全组 Ready 提交条件保持原样。见[启动关键路径](../experiments/2026-12-13-dp-ready.md)。

## ADR-085 按归档能力绑定启动准备

2026-12-13 采纳。主机导入和索引读取由统一 LOAD 计划选择，跨副本权重汇集只负责相同索引的 DP 副本。TP4 与 EP4 的权重分片不满足全量汇集条件。保留原 worker 线程的设备分配、通信映射和全组提交顺序，避免 Runtime 的线程局部状态导致地址漂移。EP 的后台导入没有缩短 Ready，撤回该分支。证据见[TP、EP 与 DP 启动对照](../experiments/2026-12-13-shared-ready.md)。

### EP4 归档图外 prefill 算子

2026-12-13 采纳。复用 FlashInfer 动态库和 CuTe 对象归档，保留现场完整预热和原 decode 图生命周期。缩短层数和替换硬件查询没有稳定的额外端到端收益，均已撤回。见[EP4 预热实验](../experiments/2026-12-13-ep-prefill-init.md)。

## ADR-086 在设备绑定前加载 TP 主机模块

2026-12-13 采纳。TP4 在 CUDA 初始化窗口内准备 exact CuTe、通信和注意力模块。只裁剪通信导入没有缩短 Ready，撤回该路径。保留原设备绑定和图交接顺序。EP4 已验证的图外预处理改为按模型和后端自动选择。见[启动与稳态对照](../experiments/2026-12-13-tp-comm-ready.md)。

## ADR-087 TP2 接入统一初始化与调度

2026-12-13 采纳。原 TP2 的归档配置不允许权重重叠，因此用这一已有配置项区分是否支持新的非融合 InitPlan。TP2 沿用原始参数切片、统一索引和执行计划，继续独立绑定两卡归约。新工作区布局需要重新 SAVE，已验证旧归档仍能恢复。见[TP2 启动和稳态](../experiments/2026-12-13-tp2-ready.md)。

## ADR-088 TP2 首请求准备与注意力策略

2026-12-13 采纳。复用已有注意力签名与后端校验，按归档恢复 SIMT 或 Tensor Core。图外算子在图构建窗口中使用预留工作区，避免读取未传完的权重或移动恢复分配游标。保留现有混合前向预算。见[TP2 延迟对照](../experiments/2026-12-13-tp2-latency.md)。

## ADR-089 跨并行配置共享优化选择

2026-12-13 采纳。按局部几何、数据归属、资源生命周期和通信后端选择优化。SAVE 固化图和布局决策，LOAD 绑定当前进程与设备。全量副本优先开始权重传输，小型工作区在地址恢复结束后预热。保留共享槽、后端版本及通信拓扑的校验。已有归档继续按原身份恢复。见[跨配置验收](../experiments/2026-12-13-parallel-capabilities.md)。

## ADR-090 功能依赖按执行路径激活

2026-12-16 采纳[功能扩展原则](project.md#功能扩展与启动成本)。首版 [LoRA](interfaces.md#功能依赖与-lora)在准备时确定目标投影，重用基础模型的分片和权重地址。融合算子与执行镜像能直接读取相同的权重，关闭路径无逐层分支。按副本切换会丢弃前缀缓存并重读旧投影，以免低精度加减引入累积误差。动态混批需要单独规划请求归属、KV 身份和算子资源。当前已完成 CPU 验证，GPU 效果待测。

## ADR-091 分开规划量化存储与图文输入

2026-12-16 采纳。量化用投影分片轴和实际元素字节编译读取计划，存储格式与分块算子版本进入图身份。图文模型离线拆分，语言端只保留固定视觉槽与编码器身份。图文切换在空闲时清除旧前缀并写入固定地址。关闭路径不引入可选后端。见[接口](interfaces.md#量化部署)和[受控验证](../experiments/2026-12-16-quantization-vision.md)。

## ADR-092 按请求持有视觉行

2026-12-17 采纳。SAVE 保留每副本图像总容量。图文请求从编码开始持有连续行区间，提交时由有序队列更新对应行，完成时释放。切换前清除前缀缓存，已在途请求继续持有自身 KV 页，允许图文请求共同解码。该策略会丢弃可复用的文本前缀。副本共享一个按需启动的 CPU 编码进程，线程数由部署环境决定。见[实测](../experiments/2026-12-17-precision-llava.md)。

## ADR-093 保留贪心图，按请求选择额外输出

2026-12-17 采纳。已有归档的输出合同为贪心 token。需要分数的请求复用调度、权重、投影和 KV 页，在同批采用同步前向，按词表分片回传给控制端完成采样。约束状态归请求所有，整批共享编译器缓存。投机解码只写入已获授权的私有页，逐步发布目标模型确认的 token。普通贪心部署继续使用原图、设备接力与混合前向。对照见[逐阶段验证](../experiments/2026-12-17-service-stages.md)。启用额外输出时会增加回传和调度开销。

## ADR-094 让适配器布局和部署内容独立

2026-12-17 受限采纳。按 [P15](../experiments/2026-12-17-lora-graph.md) 的解码形状统一捕获，SAVE 只将槽位容量和投影布局纳入归档身份，LOAD 绑定实际因子，运行时按行选择。这样切换兼容的适配器组合无需重新捕获，也能继续用设备传递 token。预留空间与槽位数、最大秩和目标投影数量有关，纯文本部署可沿用普通归档。

## ADR-095 高秩 LoRA 按批形状选择执行

2026-12-17 受限采纳。[全层验证](../experiments/2026-12-17-lora-scale.md)发现手写并行归约可改变贪心结果。保留 cuBLAS 收缩与按行展开，在 SAVE 中记录额外图的行数上限。纯文本仍重放基础图，运行中部署新因子只写空槽。变更前按别名检查在途请求，准备失败撤回已写入的空槽，卸载时只回收该别名的前缀。

## ADR-096 解码图保留可选词表分片

2026-12-17 受限采纳。[P17–P19](../experiments/2026-12-17-scored-decode.md)在 SAVE 时为每个 rank 的分片词表头绑定一个所有解码桶共享的输出区。普通贪心直接消费原图 ID，额外输出在同一串行执行域中读取已计算的分数。约束编译、投机候选和请求状态独立按需启用。普通归档保持原有身份，分数图增加显式资源和兼容性约束。

## ADR-097 分开保存计算精度、缓存布局和注意力范围

2026-12-17 受限采纳。[P20–P22](../experiments/2026-12-17-precision-plan.md) 的 W8A8 和 FP8 KV 分别影响数值与资源占用，由 SAVE 显式选择，LOAD 按归档绑定。分层窗口改变可见历史，优先采用模型声明，实验覆盖必须显式指定并写入身份。共享逻辑页寿命由全局层决定，各组保留独立调度信息。默认稠密执行不导入分层规划器和 MLA。

## ADR-098 分离 MLA 模型维度与设备布局

2026-12-17 受限采纳。[P23–P25](../experiments/2026-12-17-mla.md) 将逻辑旋转宽度和实际存储宽度分别写入资源合同，保留模型原有注意力缩放。预填充按局部头数对齐查询分块，解码保留真实头数。图外预填充复用现有静态启动器，SAVE 保存与图一致的内核，LOAD 校验并绑定。旧归档根据已有兼容性记录选择原路径。

## ADR-099 以适配器声明和实际算子确定启动计划

2026-12-17 受限采纳。[P26–P28](../experiments/2026-12-17-portable-startup.md) 由可信适配器声明隐藏层归一化语义、镜像格式和串行预填充能力，SAVE 根据执行条件和真实权重别名编译。LOAD 使用归档选项，原生读取库与进程重叠策略留到本地绑定。预填充图只产生隐藏状态，页表和采样行按请求确定。报告同时给出就绪、首 token 和首请求完成时间，避免把推迟到请求中的工作计作收益。

## ADR-100 双平面分页存储与独立物理容量

2026-12-17 受限采纳。[P29–P30](../experiments/2026-12-17-elastic-mla.md) 以每层两种存储宽度和 CUDA 映射粒度求共同的最小页组。一个虚拟地址区间内为两种数据各保留一段，页号和引用计数共用。调度器按映射组限制在途请求与缓存前缀，空闲缩容在下一批请求前通知所有 rank。采用显式弹性归档，保留固定布局选择。

## ADR-102 模型声明与通用机制继承

2026-12-18 用户确定，已采纳。新增模型只声明自身的计算特征、资源需求和能力约束，由框架自动继承适用的启动优化、调度、采样、缓存和持久化机制。 能力按实际执行约束派生，专用算子只承担差异。新模型不得重建调度、资源或图生命周期。见[建设原则](project.md#功能扩展与启动成本)。

## ADR-101 按需传输与副本服务

2026-12-17 受限采纳。[P31–P35](../experiments/2026-12-17-kv-service.md) 共享逻辑页与模型身份契约，接收端自行分配页。模型加载不扫描传输后端，不分配主机缓存。仅在整页复用后写回，避免为一次性前缀付出复制开销。路由只估算命中，页归属由本组调度器确认。以完整 TP 组为扩缩容和恢复单位。分离部署在当前长输出负载下降速，保留显式选择。

## ADR-103 按运行职责组织 Python 包

2026-12-18 采纳。包根保留轻量声明和模块入口，命令行、服务、引擎与 rank 执行各自负责参数解析、协议、调度和设备生命周期。TP、EP 与 DP 复用工作组和执行计划，诊断按需加载。单次探针和暂停研究保存在本地。移除旧转发模块后，调用方按[迁移表](interfaces.md#分布式执行入口)更新导入。见[源码导航](project.md#源码导航)与[LOAD 对照](../experiments/2026-12-18-package-layout.md)。
