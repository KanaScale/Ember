# S1 graph 63：当前资源、push Ready 与 v2 producer 接缝

- 状态：CPU push gate 经修复及独立审查通过；Framework/Runtime 为只读合同，真实 provider/native/GPU 接续于下一任务。
- 主 Agent：当前会话。执行：全新 Framework、Runtime、Foundry Integration 专家实例；独立 Reviewer 后续新建。旧专家会话已停止复用，采用当前 `.codex/agents/*.toml` 的注册角色设置。
- 目标贡献：把 [graph 63 覆盖矩阵](../2026-11-30-s1-graph63-coverage/coverage.md)中三处首要接缝变成可执行的下一轮合同/CPU 实现，最终指向非代表 rank 不读自身完整节点归档、不做完整 capture 的单图模型输出。此任务本身不宣称模型完成。
- 工作区：`D:\Ember`，`feature/cross-rank-graph-template`，HEAD `7d20f76c7e342db1acba2304c2a3660bff3409ce`，大量既有 dirty/未跟踪成果；不得 reset/clean/覆盖同步。服务器 `/home/kanascale/Ember` 的合格 v2 build 与模型环境维持原状。
- 必读：`AGENTS.md`、`docs/team/{project,status,interfaces,decisions}.md`、[S1 契约](../2026-11-30-s1-real-providers/s1-contract.md)、[graph 63 覆盖](../2026-11-30-s1-graph63-coverage/coverage.md)及各自指定源码。旧 rank 0 oracle 只供离线对照，不是目标 rank 生产输入。
- 集成身份：SGLang fork `b8eab207d843333be3a5a6739678dd59fe47e89a`；h20 合格 `foundry-operator-runtime-20261130b` 的 `.cugraph` v2 header、so SHA256 与 CRC64 算法见 只读身份（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-foundry-v2-build.json`）。本地 `foundry-main-fixed` 是 v3 only，不自动升级或当作 v2 reader。
- 本轮新取证：合格 v2 构建的 `BinaryGraphFormat.h`、`BinaryGraphIO.cpp`、`CUDAGraphParallel.cpp`、`hook.cpp` 与原本地 `direct-template-source` 哈希不同，差异为 direct `.ert` reader patch；本地 `experiments/direct_template_reader.inc` 与服务器 `EmberDirectTemplate.inc` SHA256 相同。合格源码、`CUDAGraph.h`、Python `graph.py`/SGLang `graph_ops.py` 已只读取回到 `experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-v2-source/` 并逐文件核哈希。Runtime 接缝以这份实际构建源为准，不把 parent 快照当已安装 binary。
- 现有复用：`CurrentTensorResources`、`RepresentativeGraphStructure`、`CollectiveBinding`、`GroupRegistration`（后者仅含 pull）、旧六类调用绑定、固定 SGLang symm workspace 初始化。真实模型 accessor、attention plan/VMM/output/generator、v2 新 producer 仍缺。

## 三个有界子任务与所有权

1. **Framework 只读合同**：核对固定 SGLang fork 中 model runner、Qwen3 权重/KV、decode buffer、FlashInfer wrapper/plan 的实际对象路径与初始化点。给 graph 63 的 385+embedding 权重、64 对 KV、输入/output 的当前 accessor 设计，说明 owner pin/epoch 如何既防换代又避免每个 view 全量重查；列出必须用 GPU smoke 证明的 API 和不能靠旧图推断的项目。只写 `docs/team/tasks/2026-11-30-s1-graph63-live-bridge/framework-report.md`；不改代码、不 SSH/GPU。
2. **Runtime 只读合同**：核对 h20 合格 v2 源的本地对应材料/现有 reader 及 `BoundProgram`，选择单图新生产/构图的最小接口（直接本地构图或新严格 section 格式），列出 v2 当前函数、参数、事件、output、allocator/generator 的逐字段输入和错误路径；指出最先可实现的 CPU 负例与版本拒绝。只写 `runtime-report.md`；不改代码、不 SSH/GPU。若缺实际合格构建源码，将身份标未知并给主 Agent只读补取清单。
3. **Integration CPU 实现**：仅针对 graph 63 的 push-only TP4 建立 one-use 全组 preflight/Ready gate。输入四 rank 已准备的本地 `CollectiveBinding`、当前 `CommunicatorResources` 和 provider 对 workspace finalized/peer visible/local epoch 初始可启动状态的显式回执；比较相同 group/generation/compatibility、129 次 call_id/顺序/size、完整 rank 集合、每 rank 当前 pack 参数，且拒绝 pull row/任何 graph table 注册。Ready 要求四 rank 的本地图物化回执并保留 `cpu-test` 与 `cuda` mode 区别；任一缺项 abort，关闭前要求调用者已 drain、销毁图与关闭 communicator。只允许新文件 `ember/push_group_ready.py`、`tests/test_push_group_ready.py` 及 `foundry-integration-report.md`。不得修改 `CollectiveBinding`/`GroupRegistration`、固定 fork、overlay 或 canonical 文档。CPU 回执不能冒充真实 native workspace 观测；不 SSH/GPU。

各专家不继续委派，不提交/发布。共同工作区并非隔离：只改白名单，不能撤销他人改动；跨文件/接口建议先向主 Agent 提出。报告阶段只写自己的报告文档，最终返回简短结构化摘要。

## 验收、预算和停止

- CPU：Integration 用标准库 unittest 覆盖四 rank 正例，以及一 rank stale/缺 workspace 回执、序列错位、缺 rank、pull 混入、table 非空、部分物化、owner 失效和关闭重试；主 Agent 整合相关回归。Framework/Runtime 报告需给可证伪、具体源码路径，不把设计写成现成能力。
- GPU：本阶段尚无新可执行单图候选，不预订卡。后续实验由唯一 Performance 负责人按 `gpu-scheduler` 查询/预约、清理；事先写唯一变量、版本/构建、受控完整输出、捕获/文件访问和 h20 同机计时边界。
- 预算：每专家一轮有界调查或实现与一次必要修复；同一假设两次无新信息失败即停。Integration 不实现真实 transport/native 注册；若 current workspace owner 无法给可靠回执，fail closed 并报告，不伪造布尔成功。
- 复评：三份结果后由新 Reviewer 独立核验；主 Agent 决定下一步实际模型资源导出、v2 producer 或改接口。若 attention plan/VMM/output 只能从目标 rank 完整 capture/自身归档取得，停止该接缝，转显式 Framework provider 或受控局部 lowering。
- 清理：本阶段仅本地 CPU/源码，无 GPU 作业；用户暂停时保留未提交工作成果，不清理他人内容。

## 主 Agent 验收记录

`PushGroupReady` 的 CPU gate 已由 Integration 实现。Reviewer 复现两个 P1：prepared recipe operands 与旧 `_calls` 脱节，以及公开 mode 将 `cpu-test` 提升为 `cuda`。Integration 已修复当前 recipe/prepared call 一致性、pack 指针、完整 recipe 指纹和初始 mode/template 身份；Reviewer 对原复现和 22 项相关 CPU 测试复核通过，主 Agent 同命令重跑 22 项通过。回执仍为调用方声明，不代表 native peer/epoch、图物化或跨进程 barrier。合格 h20 v2 源已哈希取证。[集成记录](integration-result.md)。
