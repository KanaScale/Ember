# S1：真实资源提供方与可执行生产路径

- 状态：进行中。用户授权继续按 S0–S4 路线推进；需要 GPU 时可以尝试申请。GPU 作业必须先按 gpu-scheduler 成功预约。
- 主 Agent：当前 Chief Architect；专家：Framework、Runtime、Foundry Integration 按有界任务临时调用；Reviewer 独立审查。各 Custom Agent 使用注册角色配置中的模型与推理强度。
- 工作位置：`D:\Ember`，`feature/cross-rank-graph-template`，HEAD `7d20f76` 加大量原有 dirty/未跟踪成果；服务器 `/home/kanascale/Ember` 也有 dirty/未跟踪成果。不得 reset/clean/覆盖同步。
- 必读：`AGENTS.md`、`docs/team/{project,status,interfaces}.md`、`docs/team/tasks/2026-11-30-full-model-binding-plan/plan.md`、`docs/team/tasks/2026-11-30-s0-s1-cpu-binding/{contracts,s0-evidence,integration-result}.md`；实际任务指定源码与固定 fork。
- 目标：把 CPU 契约逐步接到固定 SGLang/Foundry 基线真实资源与编译/通信生命周期；建立无需目标非代表 rank 完整节点归档的生产与 LOAD 路径。所有尚缺的模型调用/元数据都要显式暴露，不得宣称 CPU mock 已实现全模型。
- 本轮边界：先调查真实 API 和可复用实现，固定接缝与最小可证伪切片；CPU 实现和有意义测试。GPU 正确性须在候选、证据和预约具备后运行，先正确性再性能。
- 验证：CPU 源码/fixture/格式/错误路径；GPU 使用 Qwen3-32B BF16 TP4 的受控输出，独立审查后评价。计时在 h20 同机脚本中收集，并包含所有准备/绑定成本。
- 实验假设：本轮先确认真实 provider 能在目标 rank 无完整 capture/节点归档条件下给出完整资源；主要变量为来源。若只能靠旧归档得到 ABI/plan/函数，则停该子路径，改资源接口，不能重复试探。
- 停止条件：同假设两次无新信息失败即停；版本不符或资源身份不明则不跑 GPU；真实 CUDA 路径的 compile/CPU 测试不算模型验收。
- 主 Agent 独占 canonical 文档、任务文件与集成文件；专家只写各自白名单及报告。所有专家并非单独占用工作区，不得撤销他人改动或继续委派。
- 交接清理：GPU 负责人唯一；异常/取消/结束后清理本任务作业与预约。当前无新 GPU 预约。

## 首轮有界子任务

1. Framework：只读审计固定 fork 的 `model_runner`、FlashInfer backend、权重/KV/VMM 资源入口，定位从 `ResourceCatalog` 得到真实当前资源所需的具体代码位置、顺序和缺失项。仅写 `framework-report.md`。不得修改生产代码、SSH/GPU；给可实现的最小切片和反证。
2. Foundry Integration：只读审计固定 fork communicator/当前 overlay/Foundry 初始化，定位 `CollectiveBinding` 的真实 registrar 接缝与 full capture observation 替代条件；对单代表 rank template SAVE 时其他 rank 参与的要求给出证据。仅写 `integration-report.md`。不得修改生产代码、SSH/GPU。
3. Runtime：待上两份结果与主 Agent 契约更新后，限定可写实现文件，设计当前函数 loader 与 Foundry producer/backend 接缝，先做 CPU 负例和格式可行性验证。首次只读报告，后续单独授权实现。

## 本轮验收与接续

[主 Agent 整合结果](integration-result.md)已记录：首轮三专家源码审计、三个限定 CPU 实现切片、当前 binary 身份工具、四张代表图只读 CPU 样本及 torch CPU API smoke；[独立 Reviewer](reviewer-report.md)接受限定 CPU 范围，换代绕过问题已修复。真实 Foundry producer/backend、模型 provider 全覆盖及 CUDA 输出仍缺，S1 全阶段部分完成，S2/M1 未开始。

下一个有界任务：固定一个 decode bucket，按每节点/辅助资源列当前 provider 覆盖与缺项，补实际模型初始化完成点、owner pin/epoch、attention plan/暂存布局、VMM/allocator/generator/output 和函数 ABI；再实现单图 rank-local producer 与原生组注册。缺项拒绝 CPU gate 后才申请 GPU 验单图受控输出。性能测量必须包括 guarded catalog 的全量重查成本。
