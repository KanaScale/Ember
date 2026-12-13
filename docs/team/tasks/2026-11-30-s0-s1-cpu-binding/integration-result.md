# S0/S1 本轮整合验收

日期：2026-11-30。结论：接受 S0 原始取证与清点、S1 三个优先契约及 CPU 集成机制；**S1 全阶段仍部分完成**，未接通真实模型 provider 与 Foundry 后端，GPU 暂停保持。

## 已实现与验证

| 交付 | 能力 | 验证边界 |
| --- | --- | --- |
| [binding_identity.py](../../../../ember/bindings/binding_identity.py) | 当前 rank/group/generation/device/context/compatibility 身份 | 资源重建必须由调用方产生新 generation，不能用 PID 冒充代次 |
| [resource_manifest.py](../../../../ember/resources/resource_manifest.py) | 声明 storage/alias DAG，provider 分配初始化，dtype/stride/extent/对齐校验，错误回滚与释放重试 | 当前 provider 回执，不独立证明 GPU 初始化；真实 VMM/model provider 尚缺 |
| [kernel_registry.py](../../../../ember/research/kernel_registry.py) | 当前函数/模块 lease，rank variant/ABI/compiler/属性匹配，拒绝错误 context，接已有 KernelSpec/RankBinding | 函数由 loader 提供；没有 CUDA loader，不用旧 hash 自动充当当前函数 |
| [collective_binding.py](../../../../ember/bindings/collective_binding.py) | 公共输入输出配方生成当前注册列表，严格回执和失败撤销，固定 TP4 BF16 push/pull 参数生成 | 注入 registrar；真实 IPC/可见性由 provider 负责。pull 与真实 fixture 104 字节一致；push 76 字节语义字段一致，末尾 4 字节 padding 置零 |
| [binding_pipeline.py](../../../../ember/research/binding_pipeline.py) | 单份 CPU 公共程序读写；计算、通信参数、memset/memcpy、逻辑 event、输出及完整边元数据解析；backend 事务、全组一致性 gate | `ember-cpu-binding-program` 是独立 CPU 配方格式，**不是 `.ert`，不供当前 Foundry C++ reader 执行**；无 CUDA event/graph 创建 |
| [binding_provenance.py](../../../../ember/bindings/binding_provenance.py) | 来源 DAG、遗漏/未知/非代表 capture 拒绝、模板身份绑定 | 声明层验证，不是外部 I/O/capture 观测 |
| [S0 证据](s0-evidence.md) | 取回历史 summary/provenance/release，固定实际源码/包身份，清点 4×64 图 | 新 CPU 取证，不是重新 GPU/逐 token 验收 |

CPU 集成以同一模板为四 rank 生成不同当前地址、不同 rank 函数和不同通信参数；测试覆盖正例以及缺 rank、旧资源、不同 collective 配方、同 scope 不同 catalog、pull launch 超 semaphore 容量、错误事件依赖、未知/缺来源、错误格式/identity 和失败回滚重试。

cpu-validation.json（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/cpu-validation.json`） 记录命令与退出码：86 项相关测试通过（原有 30 项基线，加本轮 56 项）。之后 S0 审计增加 binary identity 字段，单独重跑该 1 项通过；实现集成无进一步行为改动。没有把 CPU backend 的 `mode=cpu-test` 当成 CUDA Ready；全组 gate 也不替代网络 barrier、超时与组内 abort。

## 独立审查与修复

见 [Reviewer 报告](reviewer-report.md)。五项 P2 已复现、修复并复核：函数 lease 清理失败丢失所有权；部分通信注册撤销失败不能重试；全组未比完整 collective 配方；同 scope 不同资源目录混用；backend rollback/destroy 失败的状态和重试问题。取消路径包含 BaseException，失败清理保持所有权，成功释放不重复执行。

角色报告：[Framework](framework-report.md)、[Runtime](runtime-report.md)、[Integration](integration-report.md)。所有角色仅改白名单；共享接口由主 Agent 定义并整合。原有七个跟踪文件的 diff 统计未变，旧 GPU binder/直接模板/Runtime 默认路径未改。

## S1 的剩余工作及接续

1. **真实模型资源提供方**：把模型权重、KV、激活/临时空间和 alias/分配生命周期接入 ResourceCatalog；声明式布局不能由目标非代表 rank 的旧 `region_layout.json` 兜底。当前 CPU provider 只是可运行协议。
2. **当前编译函数与通信适配**：实现固定 fork 的 compiler/module loader 与原生 registrar，核对 all-gather 的 rank×shape 多变体和实际 launch 属性；CPU packing 不能取代原生 peer 注册。
3. **完整调用和优化状态**：补未覆盖 24,963 节点对应的算子/初始化语义、attention plan/workspace、allocator events、generator/warmup/tactic；不能清零未知字段。准确列表以 S0 为准。
4. **Foundry 生产与后端**：将完整语义计划落成当前 Runtime 可消费的公共结构/本地绑定与辅助元数据，补 Python/C++ 一致性及版本拒绝；旧 create() 仍依赖全 rank 归档。本轮新 CPU 格式不能算这项完成。
5. **独立观测和实际生命周期**：补候选生产/LOAD 的所有子进程访问、capture 观测及真实 backend/Ready/abort；当前来源 DAG、回执、mode 只是可信 provider 接缝，不是模型证明。

以上仍属于 S1 的未完成工程，不需要为 CPU 设计/实现解除 GPU 暂停；S2 模型验收必须另获恢复授权并成功预约。当前已验证的成果限于三个优先契约及 CPU 集成机制；真实模型全量配方与当前资源提供方尚缺，不能仅用更多合成测试将整个 S1 标为完成，也不能对这套 CPU 机制宣称模型净收益。
