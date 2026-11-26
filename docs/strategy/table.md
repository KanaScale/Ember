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
