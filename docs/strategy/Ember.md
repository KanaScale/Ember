# Ember

## 一、项目认知

搭建一个新的推理框架 Ember 这个想法的出发点，是为了实现方案 A 中 的跨 Rank Graph Template

但由此引出的 Ember \+ Foundry co\-design 却不仅限于此，还可以在更多方面进行全面适配，实现更大程度的加速

核心是 CUDA Graph Persistence \& Restore Native

这个设计理念很像 AI Native 的思想

所以至少目前，我觉得 Ember 还是很 promising 的



Ember 的目标不是实现方案 A（Inter\-Rank Graph Sharing），而是更深入的课题：

通过 Framework \+ Runtime co\-design，把 foundry 因推理框架不兼容而被迫舍弃的收益拿回来

这样一来可优化空间就很大了



需要确认一个选择题：

- A\. 以实现方案 A （Inter\-Rank Graph Sharing）为目标

    - 可能不需要实现 Ember，只修改 vLLM 的某些执行逻辑即可

    - 风险较低

- B\. 以实现 Framework \+ Runtime co\-design 为目标

    - 需要搭建新的推理框架 Ember

    - 有更广泛的优化机会

    - 难度更高，周期更长，风险也更高

## 二、idea

- 借鉴已实现的 跨 BatchSize Graph Template

- 大幅改写 vLLM 的执行逻辑，而非只是 patch

    - 为权重、KV cache、输入和通信缓冲区分配稳定地址

    - 提前加载内核并初始化通信，再让图恢复与权重数据加载重叠

    - 设计明确的 API 便于收集零散的 rank\-specific 信息

- 搭建一个新的推理框架 Ember，在设计上就适配 foundry



## 三、验证方式

- 修改 vLLM 的核心执行逻辑，先跑通方案 A，拿到加速比，确定研究价值

    - 可能更容易实现（也可能反而更难）

- 直接开始搭建 Ember，做好推理框架 \+ Foundry 的 co\-design

    - 工程复杂度高（但借助 Agent 也未必）

    - 可能需要借鉴/照搬 vLLM/SGLang 的某些机制

        - 比如 Continuous Batching、chunked prefill

        - 否则性能在推理框架的层面就弱，无法比较加速效果

    - 真正的难点在于和成熟框架的性能持平

        - 可能需要多维度的测试

## 四、预期

假设已经实现了 Ember，它会在哪些方面体现出推理框架 \+ Foundry 的 co\-design？

| Co-design 维度 | Ember 提供什么 | Foundry 提供什么 |
| ---- | ---- | ---- |
| 1. 内存布局 | 确定性的内存分配顺序、固定缓冲区及生命周期 | VMM 地址管理、SAVE/LOAD 地址恢复 |
| 2. 初始化时序 | 显式区分 Module、Weight、Communication 和 Runtime 初始化 | 并行恢复 Graph、提前加载 CUDA Module |
| 3. Rank State | 显式导出 Rank-specific Pointer、通信状态和模型分片信息 | 根据 Rank State 重建 Graph 参数 |
| 4. Graph Topology | 保证不同 Rank 采用兼容的 Kernel 与执行路径 | 单个 Template 支持多个 Rank 实例化 |
| 5. 通信机制 | 提供可替换的通信节点及可重建的 Collective State | 将离线 Dummy Communication 替换为真实通信 |
| 6. Graph 生命周期 | 显式控制 Capture、Finalize、Restore、Replay 阶段 | 精确记录和恢复 Capture 生命周期中的状态 |
| 7. Batch Scheduling | Graph-aware Batch 分组、固定输入形状、Padding | 不同 Batch Size 共享 Graph Template |
| 8. Kernel 管理 | 确定性的 Kernel Selection、JIT 编译和 Warmup | CUDA Module/Fatbin 持久化与恢复 |
| 9. 状态正确性 | 提供 Graph 依赖的状态及初始化约束 | 验证恢复状态并拒绝不兼容的 Graph |
| 10. 性能协同 | 将模型加载、运行时准备拆成可独立调度的阶段 | 并行 Graph 构建、减少重复 Capture 和编译 |


## 五、已有的工作/结论

- Foundry 曾报告说：把 start\_graph\_builds\(\) 提到权重加载前，结果两者争用 CUDA driver，整体反而更慢。

    - 但 foundry 的实验是将图构建整体前移，如果 Ember 能做到将 图构建 和 权重加载 的过程融合，统一构造流水线，大概率有加速效果

[https://github\.com/foundry\-org/foundry/blob/main/docs/vllm/hooks\.md](https://github.com/foundry-org/foundry/blob/main/docs/vllm/hooks.md)



## 六、规划

### 阶段一：价值判断

- 深入了解 foundry 已有的工作，寻找 foundry 因推理框架不兼容而被迫舍弃收益的例子。

- 做源码级分析，罗列可以进行 co\-design 的点，并评估优化空间大小

- 如果这种兼容问题只是个例，那就不必搭建 Ember





