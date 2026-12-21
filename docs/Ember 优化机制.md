## Ember 启动时间优化机制

Ember 通过 Framework + Runtime Co-design，围绕离线预处理、跨阶段重叠执行与流水化、运行时资源复用及架构依赖解耦，对模型启动全过程进行优化。

### 一、离线预处理与执行状态持久化

- **CUDA Graph 持久化与恢复（Graph Persistence & Restore）**\
  通过 Foundry 在 SAVE 阶段捕获并持久化 CUDA Graph 及其执行依赖，LOAD 时跨进程恢复执行图，消除在线图捕获开销。
- **执行镜像持久化（Execution Image）**\
  将模型结构解析、执行顺序、权重布局和资源规划前移至 SAVE 阶段，LOAD 时直接绑定执行环境，跳过完整模型构造。
- **初始化状态持久化（InitPlan）**\
  由 Framework 声明后端初始化依赖，Foundry 记录模型预热产生的显存分配事件，LOAD 时直接恢复所需状态，消除模型预热前向。
- **资源离线预规划（Resource Preplanning）**\
  基于统一资源 Schema，提前完成激活张量、算子工作区、通信缓冲区等资源的生命周期分析与存储规划，LOAD 时直接复用已有布局和绑定计划。
- **权重索引与传输预规划（Weight Index & Transfer Plan）**\
  在 SAVE 阶段确定各 GPU 所需的权重分片、文件读取范围、目标存储偏移及传输顺序，减少 LOAD 阶段的权重解析、切分与重排开销。
- **算子提前编译（Ahead-of-Time Compilation）**\
  在 SAVE 阶段预编译 Attention、RMSNorm、RoPE、MoE 等适用算子并保存二进制产物，LOAD 时直接加载和绑定，减少在线 JIT 编译及算子初始化开销。

### 二、跨阶段重叠执行与流水化（Overlap & Pipeline）

- **启动全过程重叠执行（Startup Overlap）**\
  打破传统启动流程中不必要的串行依赖，使 Worker 创建、Python 模块导入、CUDA 上下文初始化、分词器加载、权重传输和通信准备尽可能重叠执行。
- **原生异步权重加载（Native Weight Loading）**\
  通过 C++ 原生加载器、多线程读取、锁页内存双缓冲及异步 H2D 传输，将权重读取、数据准备与 GPU 传输组织为流水线。
- **CUDA 上下文提前初始化（Early CUDA Initialization）**\
  在完整 Worker 和 PyTorch 模块导入前，通过原生线程提前启动 CUDA 主上下文初始化，利用设备初始化窗口隐藏主机侧依赖加载与准备开销。
- **地址就绪与数据就绪解耦（Deferred Synchronization）**\
  权重地址确定后即可开展资源绑定和执行图恢复，将权重同步延后至实际计算需要数据时，使权重传输与执行环境恢复并行推进。
- **异步图恢复与逐图交接（Parallel Restore & Per-Graph Handover）**\
  由 Foundry 在后台并行恢复执行图，按图发布就绪状态，同时推进图外算子初始化与资源绑定，减少全局同步和串行等待。
- **多卡协同权重加载（Distributed Weight Loading）**\
  在适用的 DP 部署中，各 GPU 分别从主机加载不同权重分片，再通过 NVLink AllGather 补齐完整权重，减少重复的主机读取与 H2D 传输。

### 三、常驻运行时与分级资源复用（Resident Runtime）

- **常驻 Worker（Resident Worker）**\
  将 GPU Worker 与模型生命周期解耦，提前完成进程创建、依赖导入和 CUDA 上下文初始化，避免模型上线时重复执行通用初始化工作。
- **执行图驻留（Graph Residency）**\
  在常驻 Worker 的基础上进一步保留已恢复的 CUDA Graph 实例及必要执行资源，模型卸载时释放权重与 KV Cache 物理页，再次加载时直接复用执行图。
- **无权重预恢复（Prepared Execution Image）**\
  在实际模型激活之前提前恢复执行镜像、资源布局及执行图，暂不加载模型权重，待收到激活请求后再完成权重传输与最终绑定。

### 四、架构依赖解耦与按需加载

- **模块依赖解耦（Dependency Decoupling）**\
  针对现有推理框架中复杂的模块耦合与传递依赖，从架构设计之初隔离模型、算子、调度、通信和服务模块，避免非必要依赖进入启动路径。
- **功能按需加载（Lazy Loading）**\
  根据当前模型和实际启用的功能加载相应模块，避免普通 Dense 模型推理时引入 MoE、LoRA、多模态、量化等无关功能的初始化开销。
- **轻量级控制进程（Lightweight Coordinator）**\
  分离 CPU 控制端与 GPU 执行端的职责，避免控制进程导入 PyTorch 等重量级计算依赖，使其能够尽早完成 Worker 派发与调度准备。
- **统一启动计划（StartupPlan）**\
  根据模型计算特征、并行拓扑、后端能力及 SAVE 归档，统一选择适用的启动优化策略，自动确定依赖预加载、权重传输及各阶段重叠执行方式。

---

**核心设计思想：将可预处理的工作离线化，将必须在线完成的工作并行化、流水化，将可重复利用的运行时资源常驻化，并从架构层面消除非必要的初始化开销。**
