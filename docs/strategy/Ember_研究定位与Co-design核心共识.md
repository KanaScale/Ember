# Ember 研究定位与 Co-design 核心共识

> 根据两轮关键讨论整理：**Ember 为什么不应仅被视为方案 A 的实现工具，以及 Ember × Foundry Co-design 究竟希望恢复什么收益。**
>
> 本文是对话纪要与观点整理，不是已验证的性能结论或实施方案。涉及潜在加速的判断均需后续实验验证。

## 一、讨论背景

Ember 最初源于 **方案 A：Inter-Rank Graph Sharing** 在 Foundry + vLLM / SGLang 集成环境中实现困难的现实问题。但方案 A 的推进揭示了更具一般性的矛盾：

- **Foundry** 的目标是让 CUDA Graph 能够被 **Persistence & Restore**，并复用捕获结果，减少重复初始化或 Capture 工作。
- **当前主流推理框架** 的模型执行、内存、编译、通信、调度及 CUDA Graph 生命周期，主要围绕正常推理与运行时 Capture 构建，而不是从一开始就为跨进程 SAVE / LOAD 设计。
- 因此 Foundry 在集成时，不仅需要大量 Hooks / Patches / Workarounds，还可能为了保证可恢复性，**关闭部分已有优化、绕开某些执行路径，或无法启用本可实现的 Graph 复用方式**。

这促成了 Ember 的新定位：**将 CUDA Graph Persistence & Restore 作为推理框架的原生设计约束，通过 Framework–Runtime Co-design，尽可能消除集成成本并恢复被兼容性问题限制的性能收益。**

---

## 二、第一次问答：Ember 不只是方案 A 的实现工具

### 2.1 用户提出的关键纠正

用户强调，Ember 虽然最初是因为方案 A 难以实现而提出，但方案 A 暴露的是一个更深层的系统问题：

> Foundry 的 CUDA Graph Persistence & Restore 机制与当前推理框架难以完美兼容，导致很多方面存在不必要的性能退化。如果设计一种全新的推理框架，让 CUDA Graph Persistence & Restore 成为 Native 的设计，再通过 Co-design，可能在 Foundry 现有集成成果的基础上取得更充分的性能收益。

**这否定了一个过窄的项目理解：**“先验证方案 A → 开发 Ember 实现方案 A → 再做一些附属优化”。

更准确的关系是：

- **方案 A 是研究动机之一、也是一条重要的优化方向，但不是 Ember 唯一的研究问题。**
- **更根本的研究对象，是推理框架与 CUDA Graph Persistence Runtime 的架构不匹配。**
- Ember 不是给 Foundry 再加一层适配代码，而是尝试从系统设计层面消除必须适配、妥协的原因。

### 2.2 对 Ember 定位的修正

**项目定位：**

> **Ember: A CUDA Graph Persistence-Native LLM Inference Engine**
>
> 一种将 CUDA Graph Persistence & Restore 视为原生能力的 LLM 推理框架，与 Foundry 协同设计模型执行、内存、通信、编译、调度、初始化和图恢复机制。

传统集成与 Co-design 的差异：

```text
传统集成：
  vLLM / SGLang 既有执行机制
               ↓
      Hooks / Patches / 限制配置
               ↓
         Foundry SAVE / LOAD

Ember × Foundry Co-design：
  Ember ModelRunner / Memory / Communication / Scheduler
               ↕ 共同定义状态、接口与生命周期
  Foundry VMM / Graph Persistence / Restore / Template
               ↓
       原生可持久化的推理执行系统
```

核心变化不是简单减少 Hook 数量，而是**框架与 Runtime 共同决定什么状态必须稳定、何时初始化、哪些 Graph 可共享、哪些操作可恢复、哪些优化可以保留**。

### 2.3 第一轮讨论中识别的优化空间

| 方向 | 现有集成的约束或问题 | Ember × Foundry 的协同机会 | 评价维度 |
| --- | --- | --- | --- |
| **冷启动** | Graph Restore、权重加载、CUDA Module 加载、通信初始化的依赖分散；简单重叠可能造成 Driver 争用 | 共同规划初始化依赖与资源，尝试更有效的 Restore / Loading 流水线 | Startup-to-ready、各阶段关键路径 |
| **离线 Graph 准备** | 不同 Rank 独立 Capture；多种形状存在重复结构 | 跨 Rank、跨 Batch Size 的 Template 复用，减少重复 Capture / 存储 | SAVE GPU 工作量、Archive Size、Capture 数量 |
| **运行时执行** | 为 SAVE/LOAD 兼容性可能改变编译、通信或 Graph 路径 | 保留高性能 Kernel / Collective，降低 Graph 外执行路径的退化 | TPOT、TTFT、吞吐 |
| **编译与 Kernel 管理** | LOAD 的编译策略与原生路径可能不一致 | 显式区分已恢复的 Graph 与未捕获的 Forward；复用编译和 Kernel 初始化成果 | Compile 开销、回归幅度 |
| **Graph 调度与复用** | Scheduler 不天然围绕 Graph Persistence 规划 | Graph-aware Scheduling 与 Template 分组协同 | Graph 命中率、Padding 开销、尾延迟 |

**第一轮回答提出的实施计划修正：**不再让全部开发阶段服务于方案 A，而应把启动优化、Graph 复用和跨 Rank Sharing 视为相对独立的研究方向；方案 A 的最小实验仍应尽早开展，但它的失败不必直接否定 Ember 整体价值。

**第一轮回答提出的评估原则：**建立 Native vLLM、vLLM + Foundry、Native Ember、Ember + Foundry 等对照组，以区分框架本身的性能差异、Foundry 增益与 Co-design 可能产生的增量收益。

---

## 三、第二次问答：Ember 的关键是「找回」被兼容性约束舍弃的收益

### 3.1 用户进一步明确了研究目标

在第一次回答中，助手强调 Persistence 原生化未必让所有指标同时改善，例如固定地址可能占用更多显存、Graph-friendly Batch 可能引入 Padding 等。

用户对此作出进一步澄清：

> **“这一点我知道，我的意思是通过 co-design，将 foundry 因框架不兼容而被迫舍弃的收益拿回来。”**

这句话是整个研究定位中最关键的修正。

**用户并不是主张 Ember 必须让所有性能指标无条件提高，也不是主要追求一种全新框架相对 vLLM 的普遍领先。** 真正的目标是研究：

1. Foundry 具备某些优化能力，但在现有框架中**为了可恢复性不得不禁用或回避原本高性能的机制**。
2. 另一些优化由于框架执行状态不透明、生命周期不可控而**无法完整落地或发挥潜力**。
3. **Ember 通过从设计之初就与 Foundry 协作，消除这些限制，让相关收益重新变得可实现。**

### 3.2 两层收益：Performance Recovery 与 Optimization Unlocking

这是第二轮讨论形成的两个核心概念。

#### A. Performance Recovery（性能恢复）

**恢复现有推理框架与 Foundry 集成时，因为兼容性约束而丢失的性能。**

示例：

- Custom AllReduce 因 Capture 结束后的 IPC Buffer 注册状态难以在 LOAD 重建而被禁用；Ember 将通信状态显式化，争取在 SAVE/LOAD 下仍保留高性能 Collective。
- Foundry LOAD 对未捕获 Forward 的编译策略可能与 Native vLLM 不一致；Ember 从原生生命周期中区分 Replay 与需编译执行路径，避免 TPOT/TTFT 回归。
- 一些 Warmup、Kernel 初始化或通信优化为了保证 SAVE/LOAD 一致性而被跳过或限制；Ember 设计可恢复的初始化机制，尝试保留对应性能优化。

**研究的重点不是宣称某种 Kernel 一定更快，而是验证“原本可用的优化，是否因为 Foundry 兼容性约束而在 LOAD 路径失效；Co-design 能否将其保留下来”。**

#### B. Optimization Unlocking（优化解锁）

**让现有框架架构难以充分实现的 Foundry 优化成为可能。**

示例：

- 方案 A：Single-Rank Capture → Multi-Rank Restore，减少重复 Capture 和跨 Rank Graph 存储。
- 更灵活的 Graph Template 复用，以及对 Rank-specific Pointer、Communication State 的显式重绑定。
- 由框架与 Runtime 共同规划 Graph Restore、CUDA Module / Kernel 初始化、权重加载和通信初始化，探索更好的冷启动关键路径。

这类收益通常属于**能力解锁或资源成本优化**，不应自动等同于 TPOT 提升；需要分别验证它们节省的是线上启动延迟、离线准备成本、存储成本还是运行时开销。

### 3.3 关键实例与对应 Co-design 思路

| 被限制的优化 / 潜力 | 兼容性障碍 | Ember 的设计响应 | 预期找回的收益 |
| --- | --- | --- | --- |
| Custom AllReduce | Capture 后 IPC 注册、RankData / Peer Pointer 状态未被 Graph 自动保存 | 显式通信生命周期与 Rank-local State Reconstruction | 在持久化路径中重新启用高性能 Collective |
| TorchDynamo / `torch.compile` | 已恢复 Graph 与 Uncaptured Forward 被统一处理，造成执行路径差异 | 区分 Replay 和 Uncaptured Forward 的编译策略 | 消除由于编译路径不一致带来的运行时回归 |
| 完整初始化优化 | 隐式 Warmup / Lazy Initialization 带来 SAVE/LOAD 不对称 | 显式 Prepare → Capture → Finalize → Restore → Replay | 避免为可恢复性牺牲既有优化 |
| Inter-Rank Graph Sharing（方案 A） | 不同 Rank 的 Graph、通信状态与指针耦合 | Rank-independent Template + Rank-specific Binding | 减少重复 Capture、Archive 和准备资源 |
| Graph Build 与 Weight Load 的重叠 | 简单并发可能争用 CUDA Driver，反而变慢 | 联合规划工作依赖和资源占用 | 尝试进一步缩短启动关键路径 |
| Graph Template 与 Batch 执行 | 上层调度与 Graph 结构复用脱节 | Scheduler 与 Template Manager 协同 | 降低图准备/管理开销，改善 Graph 利用率 |

注意：表中“障碍”归纳自此前讨论；“设计响应”是研究设想；“预期收益”尚不能当作实测结果。

---

## 四、两轮问答之后形成的统一认识

### 4.1 问题定义

现有框架与 Foundry 存在**架构层面的不匹配**。这不仅意味着工程适配困难，更可能形成一个从 Foundry 的理论优化能力到实际集成收益之间的 **Compatibility-induced Performance Gap（兼容性导致的性能收益缺口）**。

### 4.2 Ember 的核心假设

> **如果 LLM 推理框架从最初就将 CUDA Graph Persistence & Restore 作为原生设计能力，那么框架与 Foundry 的 Co-design 可以减少为兼容性而不得不禁用、绕过或简化的优化，并进一步解锁被现有架构限制的 Graph 复用能力。**

该假设包括两个有区别的结果：

```text
                Foundry 的潜在优化能力
                          │
               现有框架的兼容性约束
                          │
                实际集成收益受到限制
                          │
                  Ember × Foundry
                          │
           ┌──────────────┴──────────────┐
           │                             │
    Performance Recovery          Optimization Unlocking
      找回已舍弃的优化                解锁未充分实现的优化
           └──────────────┬──────────────┘
                          │
                验证可量化的增量收益
```

### 4.3 方案 A 在项目中的位置

- 方案 A **不是 Ember 的唯一终点**，而是“Optimization Unlocking”的代表性研究案例。
- 即使方案 A 需要调整或遇到技术瓶颈，Performance Recovery 仍可能独立构成有价值的研究成果。
- 反之，如果仅实现方案 A，却仍然需要禁用高性能 AllReduce、关闭编译或放弃其他优化，那么 Ember 的整体 Co-design 目标尚未充分达成。

### 4.4 不应混淆的三件事

1. **框架实现速度 ≠ Co-design 收益。** Ember 自身可能因为实现更简单而更快或更慢；这不能直接说明 Foundry 的兼容性收益已经找回。
2. **功能兼容 ≠ 性能恢复。** SAVE/LOAD 可以正确执行，还需要确认之前被迫关闭的优化是否真正重新启用，且负载下表现符合预期。
3. **方案 A 成功 ≠ 全面系统优化完成。** 跨 Rank Sharing 主要可能改善离线 Capture 和资源重复，并不直接证明 TTFT / TPOT 的改善。

---

## 五、对后续研究和评估方式的直接启发

围绕每一个候选 Co-design 机制，建议采用一致的论证闭环：

1. **定位损失（Identify）。** 找出 Foundry + 现有框架中哪些优化被禁用、退化或难以利用，并给出代码、配置或可重复现象作为证据。
2. **定位根因（Explain）。** 证明损失源自 Persistence / Restore 与原有框架架构之间的接口或生命周期冲突，而非模型、硬件或调参差异。
3. **设计协同（Co-design）。** 明确 Ember 和 Foundry 各自承担什么状态管理、执行时序及恢复职责。
4. **恢复或解锁（Recover / Unlock）。** 在 Ember + Foundry 中实际启用该优化，并通过正确性和可恢复性检验。
5. **隔离收益（Measure）。** 设计与 Native 和既有集成路径可比的实验，量化恢复的收益及其代价。

建议保留以下对照关系：

| 对照组 | 用途 |
| --- | --- |
| Native vLLM / SGLang | 原有框架无 Foundry 时的性能参考 |
| vLLM / SGLang + Foundry | 测量既有集成收益与被禁用的优化 |
| Native Ember | 隔离 Ember 自身实现带来的差异 |
| Ember + Foundry | 验证 Co-design 的实际效果 |
| Ember + Foundry（关闭特定 Co-design） | 用消融实验定位每项机制的增量收益 |

关注指标应与收益类型对应：**启动时间、Compile / Warmup / Graph Restore 分项耗时、TPOT、TTFT、吞吐、离线 Capture 工作量、Archive 大小、显存占用及正确性**。跨框架比较需尽量控制模型、Kernel、通信后端、批处理与请求分布。

---

## 六、适合写入项目提案的核心表述

### 简明版本

**Ember 不是为实现方案 A 而重新构建 vLLM，而是探索 CUDA Graph Persistence-Native 的推理框架设计。通过 Ember 与 Foundry 的 Co-design，消除现有推理框架在 SAVE/LOAD 兼容性上被迫牺牲的优化收益，并解锁跨 Rank Graph Sharing 等现有架构难以充分支持的能力。**

### 研究问题版本

> **现有 LLM 推理框架并非围绕 CUDA Graph Persistence & Restore 构建，这种架构不匹配在多大程度上限制了 Foundry 的优化收益？能否通过 Persistence-Native Framework–Runtime Co-design，恢复被兼容性约束舍弃的性能，并实现更充分的 Graph 复用？**

### 一句话总结

> **方案 A 让我们发现问题；Ember 试图解决的问题，是 Foundry 的优化潜力为什么在既有推理框架中无法被完整释放。**

---

## 七、讨论结论与边界

这两轮讨论形成的是**项目定位与研究假设上的共识**，不是已经得到实验证实的性能承诺。

- **已形成的定位：** Ember 应以 CUDA Graph Persistence & Restore Native 和 Framework–Runtime Co-design 为核心，不被方案 A 的工程实现目标所限定。
- **已形成的主线：** Performance Recovery（找回被舍弃的优化）与 Optimization Unlocking（解锁被限制的能力）。
- **仍需回答的实证问题：** 兼容性损失具体有多大、哪些损失能够通过 Co-design 消除、优化收益来自哪里，以及 Ember 自身新增的系统成本是否抵消部分收益。

**对后续实施计划的影响：** 应先建立一份“兼容性约束 → 被牺牲优化 → Co-design 机制 → 可测量收益”的研究矩阵，再以此反推 Ember 的架构模块、开发优先级和各阶段 Go / Pivot / Stop 关卡，而不再仅按照方案 A 的实现链路来组织整个项目。
