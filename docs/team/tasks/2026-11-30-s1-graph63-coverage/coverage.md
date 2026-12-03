# graph 63 单图来源与实施门槛

状态：主 Agent 整合的**离线覆盖矩阵**；代表 rank 0 的旧图只作 oracle。当前尚无从本图公共结构给非代表 rank 生产可执行 CUDA Graph 的路径，也没有该路径的输出或收益证据。专家原始审计见 [Framework](framework-report.md)、[Runtime](runtime-report.md)、[Integration](integration-report.md)。

## 固定对象和版本

- Qwen3-32B BF16 TP4，`graph_63_FULL_t1_r1_UX_pcN`，batch 1，push 算法。三个本地 oracle 文件由 h20 只读取回，SHA256 分别与 S0 inventory/真实 parser 样本吻合；它们含历史 rank 0 地址/参数，不能成为目标 rank LOAD 输入。
- `.cugraph` v2：1,095 节点（1,094 kernel + 1 event-record）、1,094 完整边，其中 834 条 PDL。旧调用 trace 有 513 个调用，只给 705 个唯一节点提供语义线索；余 390 个无当前调用配方。**705 不是当前 provider 已物化节点数；全部 1,095 节点仍缺目标 rank 完整绑定。**
- 首候选固定 h20 历史合格 `foundry-operator-runtime-20261130b` 的 v2 header/so 身份及同目录 CRC64 算法，只读身份（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-foundry-v2-build.json`）。本地 `foundry-main-fixed` 是 v3 only、48 字节 generator；不可用其 reader 加载本 v2 图，迁移 v3 另列任务。仅源码/哈希核对，不等于新模块已运行。

## 逐类当前来源

| 类别 | 本图 oracle 数量 | 目前可用的机制 | 真实单图缺口 |
| --- | ---: | --- | --- |
| GEMM、QK norm、RoPE、KV store、activation | 705 节点；其中 GEMM 449、其余各 64 | 历史六类调用绑定曾在指定版本通过模型输出；新 CPU `ProgramTemplate`/资源目录有相应验证机制 | 当前 rank 的模型/activation/tactic/函数与每字段 ABI 尚未对本图 705 节点登记，旧 trace 地址不合法 |
| RMSNorm / fused-add | 1 / 128 | 固定源码与旧参数形状已清点 | 当前 wrapper typed ABI、权重/残差 alias、函数与输出；不能复制旧参数 |
| FlashInfer attention / merge | 64 / 64 | 当前 SGLang 有 wrapper/plan 初始化入口 | 单 bucket 无 full-forward 的 plan 产物、workspace/临时布局、host metadata、64 次调用的当前参数和生命周期未定义 |
| TP4 push | 129，每次 10,240 bytes，80 字节参数 | `CollectiveBinding` 对纯 push 可从当前资源 CPU 校验/打包，不需 pull table registrar；固定 fork 有对称 workspace/epoch 初始化路径 | 129 个真实当前 recipe 与四 rank peer slots、finalized/zeroed workspace、epoch/相位回执、整组 Ready/协同 replay 尚未接入。`GroupRegistration` 专用于含 pull，不可给本图造假行 |
| embedding / all-gather / softcap | 各 1 | 旧图识别了调用/旧函数身份 | 当前 rank 编译模块、symbol/ABI/参数、embedding shard、通信与 logits view；embedding/all-gather 存在跨 rank binary 差异 |
| EventRecord | 1，旧 flags 2 | CPU 逻辑事件配方 | 当前图作用域事件 handle/flags、完整边及 graph drain 后销毁 |
| 权重与 KV | trace 有 385 个权重名；64 次 KV store、64 对旧 K/V 偏移 | `CurrentTensorResources` 可从**实际** tensor 登记根/显式 alias 并守护换代 | 固定模型的 385+embedding accessor、每层当前 K/V/req map、存储身份/初始化时序与 node 映射均未接上；旧偏移不证明当前 fused 布局 |
| 图内 activation/临时与 VMM | 旧 trace 有 1,346 次 graph-arena view 引用、143 个不同 view、140 个偏移；扣除旧 K/V 偏移还有 12 个混合偏移 | 当前 runner 有部分静态输入 buffer 入口 | 这些数是旧布局线索，不是根 storage 数；缺 graph 内中间值、attention/cuBLAS 临时区、VMM 映射与 cursor 的声明式来源。旧 allocator `events=[]` 但 `start_base_addr` 非零 |
| 输出、generator | 1 个 float32 `[1,151936]` output tensor；1 个 v2 generator；0 allocator event | `GraphSharedOutput.get_logits_buffer` 是当前 output 候选 accessor | 仍须证明当前 output 与 Foundry ABI/alias 对应；当前 generator state/seed/increment、注册顺序与 VMM owner 未接入，不能用代表旧值 |

390 个 trace 未覆盖节点的完整分母为 129 push + 128 fused-add + 1 RMSNorm + 64 attention + 64 merge + embedding/all-gather/softcap 各 1 + event-record 1。GEMM 还含 257 个 1,720 字节 extra buffer 与 192 个 21 参数 splitK reduce；只解释指针字段不足以满足完整 ABI。代表二进制保留结构，不提供目标 rank 的这些值。

## 下一步的顺序与拒绝条件

1. **当前资源导出**：在真实固定模型完成后加载变换、KV pool、静态 decode buffer 和本 bucket FlashInfer wrapper/plan 准备后，导出 385+embedding 权重、64 对 K/V、req map、静态输入、logits output 及 owner/generation/alias。以当前 accessor 取值，缺项拒绝。并建立绑定期 owner pin/epoch；guarded catalog 当前每次查询全量重查为 O(资源数×查询数)，真实模型启动计时前须避免把安全成本隐藏。
2. **逐节点 ABI 与临时布局**：为 1,095 个 node ID 建公共语义/当前 rank 参数责任表；显式补 390 个旧 trace 无线索节点和 GEMM reduce/extra、attention plan、activation/VMM、generator/output/event。CPU gate 按 node ID、1094 边/834 PDL、函数当前 binary SHA256/Foundry CRC64/symbol/ABI、所有参数和辅助元数据精确核对；任何未知字段、旧地址、缺项或静默 fallback 直接拒绝。
3. **固定 v2 单图后端与 push 组协调**：新 producer/reader 或直接本地图构建从代表结构 + 当前 rank provider 取得所有值，不能调用旧 `.ert` rank payload/完整节点归档。纯 push 的 `CollectiveBinding` 可作本地参数门禁；另需四 rank 当前 workspace/epoch、同 129 次序和实例化回执后的组 Ready。仅代表 rank replay 会因 peer 等待而失败。失败排空/销毁并重建本次 group/communicator；不能清零仍在使用的 slot 伪装 rollback。
4. **GPU 门槛**：独立审查当前候选及版本后，写可证伪假设、唯一主要变量、受控输出/捕获/文件访问与服务器同机计时边界；重新查询并成功预约 GPU。先验 graph 63 非代表 rank 无自身旧节点归档、无完整模型 capture 且四 rank 输出一致；随后 graph 25 的 129 pull 和新表回执另验。64 shape/全部目标 rank 与净启动、稳态收益分别有后续门槛。

若 FlashInfer plan、激活/VMM 或输出只能靠目标 rank 完整 forward/capture/节点归档取得，应停此生产接缝，改 Framework 显式接口或受控局部 lowering；不能把旧 archive 参数和 sidecar 复制成新格式。旧归档审计可以继续作为隔离 oracle，但不参与候选运行。
