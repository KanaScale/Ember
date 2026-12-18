# Ember 工作复盘：回到兼容性收益

日期：2026-11-30。范围：本轮跨 rank Graph Template 的 S0/S1、graph 63 接缝及协作方式，并对照 Ember 的整体目标复评。依据为[研究定位核心共识](../strategy/Ember_研究定位与Co-design核心共识.md)、已保存的源码审计、CPU/模型实验记录和[当前状态](status.md)；本文是过程判断，**没有新增 GPU 或模型验证**。工作区仍有重要未提交、未跟踪成果，不能按 HEAD 评估本轮产出。

## 1. 对照目标：我把候选路径误升为项目目标

**Ember 的最终目标**是通过 Framework + Runtime co-design，找回 Foundry 在与现有推理框架集成时因兼容性限制而被迫舍弃的优化收益，并用实际模型对照证明增量与代价。跨 rank Graph Template 是可能解锁重复 Capture/Graph 复用收益的一条路径；“非代表 rank 无完整 capture、完成全模型绑定”只是这条路径自身的验收门槛，不是 Ember 整体的完成定义。我上一版复盘将后者写成“最终门槛”，即使项目文档早已说明两者区别，仍把候选路径误升为主目标。这是比局部任务排序更根本的方向偏离。

[原阶段方案](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-full-model-binding-plan/plan.md)的 S0–S4 只规划了跨 rank 模板。当前 S0 取证和多项 S1 CPU 子契约有成果，S2–S4 均未到达；这不等于 Ember 在恢复被舍弃优化方面没有成果，也不意味着必须先完成 S2–S4 才能研究其他收益。

| 本轮模板工作 | 已得到的证据 | 不能推出的结论 |
| --- | --- | --- |
| 六类算子调用绑定 | 指定旧版本 TP4、64 shape 的完整输出已验收；[checkpoint](../experiments/2026-11-30-operator-binding-checkpoint.md)明确剩余旧归档依赖 | 证明调用级方法有用，不证明全模型免 capture；当前一次遍历改动尚未 GPU 验收 |
| S0/S1 资源、函数、通信契约及 CPU 集成 | 来源清点、错误拒绝和组门禁有 CPU 测试与审查；见[整合验收](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s0-s1-cpu-binding/integration-result.md) | 当前模型资源提供者和 Foundry/CUDA 后端未连通 |
| graph 63 固定单图 | 1,095 节点的旧结构已清点；旧 trace 仅解释 705 节点，390 节点缺调用线索；见[覆盖矩阵](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-graph63-coverage/coverage.md) | **全部节点仍缺目标 rank 的完整当前绑定**；CPU push gate、v2 section 往返和静态准备都不是执行证明 |
| v2 host preflight、首次 FlashInfer plan | 前者的私有句柄通过 11 项 CPU 测试；后者修订候选通过 13 项 CPU 测试 | native builder、当前函数 registrar、真实 owner/首用零化和停用门禁仍缺；候选未进 GPU smoke |

此前已有更直接贴近项目目标的证据：固定 TP4 集成中恢复 Custom AllReduce 后，LOAD 相对 Symm 的相邻吞吐优势为 2.6%–12.8%，但高并发仍未完全追平原生 Custom，见[通信恢复实验](../experiments/2026-11-29-h20-sglang-tp4-pull.md)。这证明指定配置下可以找回一部分兼容性损失，不能自动归因于跨 rank 模板或推广到 Ember 整体。相反，[FlashInfer 资源准备实验](../experiments/2026-11-29-h20-semantic-decode-resources.md)虽消除了每 rank 64 次初始 plan，却没有显示净启动收益；该局部优化已停止调参。这些结果本应先形成“损失、根因、恢复机制、净收益”的对照，再决定下一条路线。

我的偏离先发生在**选题层**：把 Graph Template 既有投入当成继续投入的充分理由，没有定期与通信恢复、编译/初始化、启动关键路径等候选 co-design 机会比较。随后又发生在**路径内部**：把“每一层设计得可审查”不断推进成新任务，而没有足够早地要求真实 graph 63 的纵向可行性回执。安全的资源身份、ABI、错误返回和生命周期确实必要，审查也发现过 P1 问题；但当前资源来源尚不能覆盖一张完整图时，继续细化私有句柄和首次 plan 控制流，容易让 CPU 通过项掩盖项目层面的收益问题。

## 2. 解题方式：严谨性有价值，协调与切片过重

做对的部分：坚持版本/哈希与 dirty overlay 核对，区分设计、CPU 验证和 GPU/模型证明；旧性能结果没有归给新代码。对 v2 预检、首次 plan 等切片的独立审查找出了真实绕过和异常路径，并完成修复。用户暂停后取消了未开始的 GPU 预约，没有把 CPU 预检称为 smoke 通过；见[暂停记录](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-graph63-static-gpu-smoke/pause-record.md)。

低效的部分：任务被拆成许多设计、实现、复核、再接线的小包，角色报告和交接反复消耗上下文；用户已明确反馈多 Agent 没有可感知的效率提升而额度成本明显增加。这里没有可靠的 token/工时对照，不能虚构量化效率损失，但这个反馈足以停止该协作方式。技术上，我也过多使用 fake/合成测试确认局部控制流，未及时把“真实资源能否在无完整 forward/capture 下提供”设为下一步的硬出口。例如[首次 plan 候选](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-first-plan-cpu-provider/reviewer-report.md)已修两项 P1，真实 owner 和 float workspace 首用零化仍缺；继续写更多同层 fake 测试，边际信息有限。

这不是同一 GPU 假设被重复实验：暂停后没有新 GPU 运行。问题更接近**未经项目层面的收益选择，就在一条复杂路径上反复细分接口**。今后每个切片都要说明它对应哪项已观察到的兼容性损失、如何恢复、如何隔离净收益；答不上来就先搁置。一次遍历绑定器目前只编译、未验 GPU，不应因容易继续优化而占据主线。

## 3. 对整体规划的修正建议

先建立一份简短的**兼容性收益账本**，每项只写：现有集成中哪项优化被关闭/削弱的直接证据、原因是否真是 Foundry 与框架的生命周期冲突、可实施的 Framework/Runtime 分工、已测损失或恢复收益、额外成本及下一项可证伪实验。研究设想与已观察损失分列。已有证据至少给出以下判断：

| 候选方向 | 现有证据 | 当前决策 |
| --- | --- | --- |
| Custom AllReduce 恢复 | 固定 TP4 的 LOAD 已恢复高性能通信，较 Symm 有受控吞吐优势；高并发尚未完全追平原生 Custom | 这是已验证的局部收益；先核残余差额是否确由兼容性造成，不自动重复同一实验 |
| FlashInfer 初始 plan 减少 | 实际消除 64 次/rank 初始计划，但 ABBA 未显示净启动收益 | 停止该局部调参；保留资源生命周期经验 |
| 跨 rank Graph Template | 描述共享、局部绑定和 CPU 契约有进展；全模型免 capture 与净收益仍无证据 | 作为独立候选保留，不因既有投入自动排第一；若选中，先过来源可行性与早期成本门禁 |
| 编译/初始化路径、启动关键路径 | [核心共识](../strategy/Ember_研究定位与Co-design核心共识.md)提出可能的兼容性损失 | 目前主要是研究假设；先找同版本基线、配置或调用证据，再决定是否实施 |

下一阶段按“定位损失 → 证明根因 → 最小 co-design 改动 → 模型正确性 → 同版本对照及消融”的顺序，选择**一项**最有证据、潜在收益和可控成本的机会。Native 框架、现有框架 + Foundry、Native Ember、Ember + Foundry，以及关闭特定 co-design 的消融，应按所选问题配置；不把框架实现差异误当 Foundry 兼容性收益。启动、稳态、离线 Capture、归档和资源成本分开报告，不能用一个局部计数代表实际收益。

若比较后决定继续跨 rank 模板，原 M1/M2 正确性门槛仍有效，但应先复用[graph 63 覆盖矩阵](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-graph63-coverage/coverage.md)验证最难的当前资源来源，再集成单图纵向候选；模型正确后尽早做同机成本判断，再决定是否扩 pull 和 64 shape。其[可行性评估](../strategy/cross-rank-graph-template-feasibility.md)显示既有 restore 仅约 0.3 秒、逐 shape 准备与构图重叠，而旧六类绑定每 rank 约 15 秒：这些是不同版本和边界的风险信号，不能直接相减；它们足以要求早期净成本门禁。若关键资源只能从目标 rank 完整 capture/旧归档取得，或新增成本抵消收益，就停止该接缝，不让模板路径吞掉整个项目。

## 4. 近期执行约束

GPU 继续暂停。暂停期间先用已有实验和源码完成上述小型收益账本与候选比较，不为任何一路线继续堆接口或 fake 测试。选定路线后，每项工作写明版本、被恢复的优化、单一主要问题、可否证出口和停止条件；若连续两轮只增加设计而不能改变关键可行性或收益判断，就停止该切片。单会话接续，不再启动多 Agent。
