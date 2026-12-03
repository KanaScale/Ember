# S1 当前资源与单图接缝：主 Agent 决议

状态：2026-11-30 确定的实现边界。以下 CPU 切片只提供进入真实后端前的可检查输入；尚无目标 rank 无 capture 的 Foundry 可执行图。GPU 实验另需预约、正确性门禁和同机计时。

## 事实与来源

- 固定 SGLang fork 为 `b8eab207d843333be3a5a6739678dd59fe47e89a`。Foundry、本地 overlay、服务器构建分别保留身份，不因本地快照相同而推断服务器一致。
- 格式版本不能混同：本轮旧 oracle 和 `experiments/runs/direct-template-source` 为 `.cugraph` v2；本地 `experiments/runs/foundry-main-fixed/include/BinaryGraphFormat.h` 已是 v3 only，generator 记录 48 字节且拒绝 v1/v2。S1 新 producer 必须先固定目标实际构建/reader 身份，再选择 v2 合格基线或单独适配 v3；本轮 v2 parser 样本成功不证明 v3 LOAD 能读。
- 旧完整 TP4 归档中每 rank 64 图的 `.cugraph` v2 各有 72,067 条依赖边；每 rank 55 张 member JSON 省略边。公共结构必须从合格的二进制完整 DAG/PDL 取得，不能从空 JSON、shape key 或节点枚举推断。该归档只作离线结构 oracle，不是新路径的目标 rank 输入。
- 当前 `.ert`/LOAD 仍取各 rank 历史参数、输出、generator 和 allocator 事件。CPU `ProgramTemplate` 不是 `.ert`。固定 Foundry `hook.cpp:535-541` 对当前 binary 字节计算 CRC64/XZ，`:4613-4650` 用该 64 位值与 symbol 查当前已加载 module；语义目录的 SHA256/ABI 必须由同一当前 binary 和 loader 核验，不能截断或复用旧 archive hash。当前原生通信注册没有逐事务 rollback/unregister API；不能包装成已有 `CollectiveBinding` 的事务 registrar 并宣称安全。

## 切片 A：Framework 当前 tensor 租约

在模型后加载变换、KV pool 和选定 attention backend 资源初始化完成后，从**当前进程的实际 tensor**建立根 storage 与 view/alias 声明。根身份为实际 storage 基址、容量、dtype/设备和持有者；view 检查 data pointer、offset、shape、stride、元素宽度与 storage extent。K/V 共用 fused storage 时登记一个根及两个 alias。按当前 `BindingScope` 提供 `ResourceCatalog` 的外部 lease；释放 catalog 引用不释放模型 tensor。初始化及每次用于绑定前重新检查 tensor/storage 未换代。每次重建使用新 generation。未知 dtype/layout、越界、不同设备、重叠而未声明 alias 均拒绝。此切片不覆盖激活/临时区、attention plan 内部状态、VMM layout、allocator event、generator 或输出完整 Foundry ABI。

## 切片 B：代表图结构来源

输入仅为显式指定的**代表 rank** `.cugraph` v2 文件。严格核对 header/section、完整属性 flag、node ID/type、每条 v2 边的端点/ports/type、相关长度和未知 flags；保留全部 DAG/PDL 与节点属性，明确列出仍需目标 rank 当前 provider 提供的 kernel function/参数、内存节点指针、事件、输出、allocator 和 generator。不得把代表图的地址、函数 hash、原始参数或输出当作目标 rank 绑定值；不得打开目标 rank 目录，不能从 member JSON fallback。提供结构摘要/缺项门禁，不生产可执行 `.ert`。若合格结构不足以表达图则失败。

## 切片 C：TP4 通信组注册门禁

原生 registrar 在 capture scope 退出后才交换当前 IPC/VMM handle。新路径使用一次性、新建 communicator 的**整组生命周期**：四 rank 先核对同一 group/generation/recipe 次序、pull 行数/大小、当前 resource/owner/table 容量和新表状态，再允许本地 pending 提交及原生 collective；原生可见性回执和 peer 表核验后整组 Ready。任一方预检或注册失败，则整组 abort，drain/destroy 本次 graph 后关闭并重建整个 communicator；不重用部分成功的表。现有逐事务 `CollectiveBinding` 仍用于其原协议/CPU fake；在原生拥有可靠 rollback/unregister 前，新整组入口不得假装实现该协议。CPU 协调门禁只验证输入和失败状态，不代替跨进程 transport/barrier/native cleanup。

## 后续共同门槛

三个切片对同一 `BindingScope` 和资源代次负责；后端必须在 CUDA graph/event/函数/通信 lease 仍 live 时完成绑定及执行。构建单图前还缺：当前 module loader 对 Foundry 64 位 hash、symbol、ABI 的真实映射，完整 rank-local kernel 参数、attention plan/临时布局、VMM/allocator/generator/output provider，及 Foundry 新 producer/reader。任何缺项明确失败，不能读取目标 rank 旧节点归档兜底。

独立审查 CPU 切片后，先做受控单图 GPU 输出，再做非代表 rank 全模型无完整 capture/节点归档验收；随后比较并行墙钟启动和稳态性能。旧归档桥接结果不能归到新路径。
