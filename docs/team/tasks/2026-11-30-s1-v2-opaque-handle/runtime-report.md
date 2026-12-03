# S1 v2 opaque handle / Runtime 结果

- 状态：完成纯 CPU 句柄收口；未接合格 Foundry native build、CUDA 或模型。
- 结论：`make_current_v2_direct_graph` 与 `make_current_v2_direct_sections` 现只返回 `ValidatedCurrentV2Graph`。它由工厂私有构造、不可默认构造或复制，内部 `BinaryGraphFile` 与 section/hash/view 指针不向普通调用者开放；move 后由新句柄保持私有 owner，原句柄的节点计数归零。这是 v2 host 格式预检结果，不认证当前资源或 native Ready。
- 改动：仅 `experiments/current_v2_native_host_preflight.{h,cpp}` 和 `tests/test_current_v2_native_host_preflight.py`；新增本报告。未改合格 v2 源副本、fixed fork、旧报告、smoke、canonical 文档或其他 dirty 文件。
- 验证：Windows MinGW g++ 15.2.0，`python -m unittest tests.test_current_v2_native_host_preflight -q` **11 项通过**；测试以 `-std=c++17 -O2 -Wall -Wextra -shared -static -DEMBER_CURRENT_V2_PREFLIGHT_TESTING` 编译真实 DLL，并另以 `-Wall -Wextra` 编译无测试开关的生产 DLL。`g++ -fsyntax-only` 正例/负例及 `nm -g` 导出检查通过。无 SSH/GPU/CUDA/模型。
- 证据：目标合格 `BinaryGraphFormat.h` SHA256 `ce44b14b66d9d12d44be5d3c7aa9f96a083ef856a92aa717405f86450a65c341`；历史代表 rank 0 graph 63 离线 oracle SHA256 `24faad855e88b3e85188fcf7e232a05704f156c034b2a0a14d167342110d08ef`。均由测试校验身份；旧图仅证明格式兼容，不能给目标 rank 提供当前值。

## 句柄与负例

- `ValidatedCurrentV2Graph final` 的构造函数和 `file_` 私有，只有两个已验证工厂是 friend；公开 `node_count()` 这一无危险元数据。复制构造/赋值删除；move 构造/赋值转移 `BinaryGraphFile` 的 `direct_owner` 和 raw view 指针，并把 moved-from `node_count_` 置零。owner 内保留先复制后验证的 image、目录和逐节点 hash；工厂完成全部 v2/section/node/DAG/PDL/hash 检查后才生成句柄。调用期 raw image/section/hash 指针仍须由上游强 pin 且不得并发写。
- 编译期负例实际由 g++ 拒绝：外部默认构造、由裸 `BinaryGraphFile` 构造或传入要求 validated handle 的函数、访问 `file_` 修改 `sections`/`rank_binary_hashes`/`direct_views`、访问旧 `.file`。type traits 另证 move 可用、copy 不可用。测试编译开关内的 C probe 创建句柄、move 并销毁旧句柄；原始 image/hash 清零和释放后仍能经 owner 读同一 node ID/hash/symbol byte。
- 所有 C ABI 测试入口及内部 probe 仅在 `EMBER_CURRENT_V2_PREFLIGHT_TESTING` 下编译；无开关的生产 DLL 用 `nm -g` 核实没有 `ember_validate_current_v2_image` 或 `ember_test_current_v2_owned_*` 导出。其余 9 项原有真实 DLL 正反例保持通过，包括合成当前 producer、旧 rank0 离线格式、symbol 后移/内部 NUL、重复边、目录和 hash 错误。

- 契约影响：未来 native builder 只能收 `ValidatedCurrentV2Graph` 并在具体实现审查时增加**窄 friend 消费接口**，不可接裸 `BinaryGraphFile`、重新导出 `file()` 或可变指针。合格 Foundry header 自身仍允许别人构造裸 `BinaryGraphFile`；本切片只约束新 API 的调用边界，不能替旧 reader/旧 builder 的准入门禁。
- 计划复评：不透明句柄封住了已发现的公开 `.file` 绕过，支持继续当前 module 身份和安全函数 lookup 的有界设计。此改动主要改善后续接线正确性；没有减少 graph 63 的逐节点 provider 缺口，也没有启动或稳态收益证据。只有完整结构 SHA、typed ABI、owner/epoch、VMM TLS、output borrow 和 CUDA 资源验收后才考虑 native 构图。
- 独立核验：本报告包含实现者的编译/运行结果；请 Reviewer 独立检查私有构造和 friend 边界、生产符号表、move 后 owner 寿命及未加测试宏的头文件。替代解释是未来 builder 仍可另接裸 Foundry 类型；这需要主 Agent 在下游接口任务中明令禁止并审查。
- 风险/未完成：`node_count()` 只表示已验证 host 格式；caller 可自行构造与它无关的裸 qualified `BinaryGraphFile`，所以未来 builder 若不强制 validated handle，绕过仍会出现。当前无受限 reader 消费接口，刻意不把内部 file 暴露给尚不存在的 builder。当前 binary SHA/CRC、module 函数、结构 SHA、allocator/output/generator/事件及 CUDA 仍未验证。
- 资源清理：测试 DLL 与临时目录由 harness 卸载并删除；未启动 SSH/GPU/服务或预约，现有工作区未清理。
