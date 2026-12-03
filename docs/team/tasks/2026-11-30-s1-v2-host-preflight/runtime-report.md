# S1 v2 host preflight / Runtime 结果

- 状态：Reviewer 指出的三项 P1/P2 缺口已修复，纯 CPU C++ 内存 owner/边界预检切片完成；未接合格 Foundry build 或 CUDA。
- 结论：合格 Foundry v2 `BinaryGraphFormat.h` 可在 MinGW 独立编译。两入口在任何语义验证前拥有 image/hash 私有副本，拒绝 symbol 中途起点、内部 NUL 与重复 dependency，再公布稳定 owner；合成当前 producer 与历史代表 rank 0 graph 63 离线样本均通过。它不是完整 native preflight 或可执行 graph。
- 改动：仅更新 `experiments/current_v2_native_host_preflight.{h,cpp}` 的 `make_current_v2_direct_graph`、`make_current_v2_direct_sections` 及 C++ owner 测试入口，补 `tests/test_current_v2_native_host_preflight.py` 负例；未改 reader、producer、旧归档、fork、canonical 文档或其他 dirty 文件。
- 验证：本地 Windows MinGW g++ 15.2.0，测试内执行 `g++ -std=c++17 -O2 -Wall -Wextra -shared -static ... -I qualified-v2-source`；`python -m unittest tests.test_current_v2_native_host_preflight -v` **9 项通过**。无 SSH/GPU/模型、无 CUDA 编译或链接。
- 证据：合格 header SHA256 `ce44b14b66d9d12d44be5d3c7aa9f96a083ef856a92aa717405f86450a65c341`，来自 `experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-v2-source/BinaryGraphFormat.h`。离线代表 rank 0 oracle `experiments/results/h20-2026-11-30-s1-single-bucket-oracle/graph_63_FULL_t1_r1_UX_pcN.cugraph` SHA256 `24faad855e88b3e85188fcf7e232a05704f156c034b2a0a14d167342110d08ef`，与 S0 `binary-topology-inventory.json` rank 0 graph 63 对齐；`_t1_r1` 是 bucket 参数，不表示 TP rank 1。

## 已验证的 host 边界

- 精确 magic/version **2**、已知 flags 与完整 kernel attrs flag、零 reserved/无缺属性节点、11 section 目录按 type 编排且 pad/对齐/范围/不重叠；header count 与 node 168B、dependency 12B、param index 8B、generator 24B、common attrs 0/52B 一致。section presence 与 flag、string NUL 数/终止也检查。
- 拒绝重复 node ID、未知 node kind（此切片仅 kernel/event record/wait）、错误 kernel symbol 起点/内部 NUL/终止及未知属性位、参数索引/数据/extra buffer 越界和 extra spans 空洞。逐节点要求 caller 的 `num_nodes` 个 hash 与 node table 一致，非 kernel 项为零；随后才调用 qualified `kernel_binary_hash(index)`。边以显式 node ID 查端点，拒绝重复、自环、非 `(0,0,0)`/`(1,0,1)` PDL 编码和环，不依赖节点 ID 等于枚举下标。
- `make_current_v2_direct_graph` 先复制 caller image，从私有 header 核 count，再复制当前 hash；**所有后续验证**只读私有副本。`direct_owner` 保留完整 image、11 项目录和 hash 数组，`sections`、`direct_views`、`rank_binary_hashes` 均指向该 owner。section view 入口先组装私有对齐布局，再走同一 validator。raw pointer 的调用期仍要求上游强 pin、无并发写；C++ 无法从裸地址自行保证拷贝期间有效。
- 测试通过 ctypes 调真实 C++ DLL，除原六项外新增 Reviewer 的 symbol 后移/内部 NUL 与重复 dependency 反例，及 C++ 工厂返回后清零、释放原始 image/hash 缓冲区仍能从 owner accessor 读原值的寿命测试。C++ 实现没有路径参数、文件打开或 JSON fallback；Python 测试读取旧样本仅用于离线 oracle。

## 明确不具备的证明力

- **当前 hash 身份未认证**：此切片只证明 caller hash 数组长度及与 node table 逐项相等；没有从当前 module bytes 计算 Foundry CRC64/SHA256，也没有安全函数 lookup、真实 symbol/ABI、module lease、scope/generation 或 geometry/执行属性的完整语义检查。旧 rank0 oracle 中 hash 仅用于验证旧格式兼容，绝不可作为目标 rank 的当前函数来源。
- **结构 SHA 未重算，公开 `.file` 仍可变**：这里只核局部 DAG/PDL 合法性，尚未对批准的 `RepresentativeGraphStructure` 重算跨 rank 公共结构 SHA。JSON allocator/output、generator 值、事件 native owner、typed argument ABI、VMM cursor/TLS、device/context/pool、stream、output borrow、graph/exec/event RAII 均未验证；返回的 `CurrentV2DirectGraph.file` 是公开可变的 `BinaryGraphFile`，调用者可在验证后改 `sections/direct_views/rank_binary_hashes`。下一 native builder 必须只消费不可伪造的 validated handle，不接受裸或可变 `.file`；本工厂不能直接通往 native prepare/build，更不能调用旧 `query_function_handle`/allocator replay 的 `abort()` 路径。
- 内存/时间复杂度：一次扫描期望 `O(B + N + E + P)`，其中 B 为 image bytes，N 节点数，E 边数，P 参数条目；owner、node map、edge set 约 `O(B+N+E)` 空间，section view 入口当前先组装再复制，峰值约两份 B。未做模型启动计时；本切片只降低后续 native 内存入口的越界风险，不减少当前 graph 63 的其余逐节点 provider 缺口或证明免完整 capture。

- 契约影响：主 Agent 可将此工厂作为合格 v2 的**host 预检子层**，不得把它标成 native Ready。下一接口要加入批准结构 SHA、当前 binary/function/module owner、typed ABI、scope/epoch、allocator/output/generator/事件和跨语言强 owner；在此之前失败必须停在 CPU 边界。
- 计划复评：格式边界与 owner 可在无 GPU/路径 loader 的条件下实现，支持继续下一有界切片。下一优先级是当前 module binary CRC/hash 与安全函数查询及 owner pin，再做完整结构/metadata preflight；若只能使用旧 abort hook 或目标 rank archive fallback，应停止该接线。
- 独立核验：Reviewer 已在首版真实 C ABI 复现三项缺口；请其按同一反例独立复核修复、caller pin 前置条件和 owner 返回后寿命。旧样本通过只证明格式兼容，不证明当前目标 rank 资源真实可用。
- 风险/失败尝试与已排除原因：首版先验 caller 可变内存、再复制，确有 TOCTOU；已改先复制。symbol 后移/重复边原先被接受，真实 DLL 新测试已拒绝。初版测试 DLL 仅静态链接 libstdc++/libgcc 时 Windows 加载缺依赖；改 `-static` 后可加载，在 `tearDownClass` 显式 `FreeLibrary` 后清理临时目录。
- 未完成/阻断：没有完整 native 入口、真实 owner/provider 或模型输出验证；上述下一切片需主 Agent 协调 qualified build 白名单和独立审查。
- 资源清理：测试 DLL 位于临时目录且测试结束已释放/删除；未启动服务器、GPU 或预约，现有 dirty/untracked 工作区未清理。
