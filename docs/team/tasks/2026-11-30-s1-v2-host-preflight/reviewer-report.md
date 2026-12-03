# S1 v2 host preflight / 独立 Reviewer 结果

- 状态：CPU 实现独立审查完成；**建议修改后接受 host 预检切片**。本轮未改生产代码、测试或 canonical 文档。
- 结论：两工厂确实不接路径，合格 v2 格式头下可复制 11 section、目录和逐节点 hash，基本边界先于 qualified accessor 检查；6 项现有 CPU 测试通过。但 image 工厂在**caller 可变内存上先验证、后复制**，可发布未验证的 bytes；symbol 起点和重复 edge 也有确定性接受反例。该切片仍非当前 hash 身份认证、native Ready 或模型证据。
- 改动：仅本 `reviewer-report.md`；保留共享工作区所有 dirty/untracked。
- 验证：Windows 本地 `python -m unittest tests.test_current_v2_native_host_preflight -q` 6 项通过（MinGW g++ 15.2.0，由测试编译真实 C++ DLL）。另用现有 harness、无文件改动复现“symbol 中途起点”和“重复 edge”两项 C ABI 接受；临时 DLL 由 harness 清理。未运行 SSH/GPU/CUDA 或模型。
- 证据：`experiments/current_v2_native_host_preflight.{h,cpp}`、`tests/test_current_v2_native_host_preflight.py`；qualified `BinaryGraphFormat.h` 本地 SHA256 `ce44b14b66d9d12d44be5d3c7aa9f96a083ef856a92aa717405f86450a65c341`；离线 rank0 graph63 `.cugraph` SHA256 `24faad855e88b3e85188fcf7e232a05704f156c034b2a0a14d167342110d08ef`。旧图只作格式 oracle，不能当目标 rank 当前来源。
- 契约影响：先拥有副本再验证，给跨语言 raw pointer 输入定义调用期强 pin/不可并发写；symbol 应真指向字符串起点，DAG 应拒绝重复 edge。下一 native builder 只能消费不可伪造的 validated handle，不能接受裸 `BinaryGraphFile` 或任意可变 `.file`。
- 计划复评：修复三项并增加相应 CPU 负例及 post-return owner 寿命测试后，可把工厂收为 host 格式子层。当前模块函数 SHA/CRC、typed ABI、scope/generation、VMM/TLS、output owner、事件与 CUDA 都缺，不应直接接旧 abort hook。
- 独立核验：已核对 C++ 原始代码和 C ABI 的真实返回；实现者“稳定 owner”只在复制后成立，原输入验证与复制间的 race 未被现有单线程测试覆盖。替代解释是上游仅传 Python immutable bytes，但公开 C++/C API 接受任意裸指针，不能把该约定当已强制。
- 资源清理：无 GPU/服务器/预约；本地测试临时 DLL/目录由 harness 释放。

## 可行动发现

1. **P1：验证对象与发布对象不同，存在 TOCTOU。** `make_current_v2_direct_graph`（`current_v2_native_host_preflight.cpp:45-195`）直接读取 caller 的 `image` 与 `rank_binary_hashes`，到 `:197-209` 才复制进 `Owner`，随后 `direct_views` 指向新副本。并发写可在检验完成、复制前改变 node、edge、section 甚至 hash；输入若提前释放还会在验证/复制期间读无效地址。建议先复制 image 到私有 owner，从 owned header 核 `hash_count` 后复制 hash，所有后续 header/目录/节点/edge 校验只读这两份固定副本，验证成功才公布 `BinaryGraphFile`。`make_current_v2_direct_sections:217-243` 先组装局部 image 再验证，较好，但 raw section/header/hash 指针在组装/复制期间仍需外部强 pin 与不可并发写合同。**确定性负例建议**：用仅测试编译开关在旧实现“校验结束、复制前”设 barrier，另一线程修改首 kernel hash/section 字节，再释放 barrier；旧实现可返回发布的 `file.node_table()/rank_binary_hashes` 与原检验事实不符。修复后同一注入点只能位于私有复制后，修改原输入不得改变返回 owner；另测输入生命周期结束后 accessor 仍可读。
2. **P2：symbol 可指向另一字符串中间。** `:124-129` 验 offset+length 在表内且末端为 NUL，却未要求 offset 为 0 或前一字节为 NUL，也未排除 length 内部 NUL。最小复现：合成 producer fixture 的首 kernel 原 `function_name_offset=0,length=14`，改为 `offset=1,length=13`，其他字节和 hash 不动；`ember_validate_current_v2_image` 返回成功 `(True, '')`。qualified `BinaryGraphFile.get_string()` 会得到原名的后缀，后续函数查找/语义与原表不同。建议检查起点、内部无 NUL、非空并用同一 C ABI 负例验证。
3. **P2：重复依赖边被接受。** `:170-195` 检端点/编码/无环，却不去重；Python `representative_graph_source.py:205-215` 已明确拒绝重复 tuple。最小复现：合成 fixture 把 header `num_dependencies` 改 2，section 2 追加原 12B edge，重排 directory，`ember_validate_current_v2_image` 仍返回 `(True, '')`。重复边不能当批准的公共 DAG，且可能推迟到 CUDA addDependencies 才失败。建议以 `(from_id,to_id,from_port,to_port,edge_type)` 去重并补负例。
4. **P1（后续 native 接入门槛）：工厂成功不是强制入口。** 新头文件的 `CurrentV2DirectGraph.file` 是公开可变 `BinaryGraphFile`，其 `sections/direct_views/rank_binary_hashes/direct_owner` 都是公开字段。调用者可在工厂返回后改 raw pointer，或直接构造 `BinaryGraphFile` 进入 qualified `kernel_binary_hash/section_ptr`；当前 C ABI 两入口只返回 bool 并立即销毁临时结果，未测试复制 owner 在 caller 内存释放后的长期使用。建议把下游 builder 的参数收窄为不透明/只读 validated handle（私有构造、持有 owner），不接受裸 `BinaryGraphFile`；增加 C++ owner 寿命、复制/移动、无效 handle 不能进入 accessor 的测试。此点不否认当前工厂的局部格式检查，但阻止把它当完整 native safety gate。

## 已验证范围与剩余边界

- `BinaryGraphFormat.h` 的 v2 header 是 64B、11 section 目录各 24B、node 168B、dependency 12B、param index 8B、generator 24B；工厂检查 exact magic/version、已知 header/common/kernel/ext flags、zero reserved、section type/order/pad/8B 对齐/范围/不重叠与 presence flag。`hash_count == num_nodes` 且非空后才逐节点核 hash 与 node table；非 kernel hash 必须 0，然后才调 qualified `kernel_binary_hash(index)`。复制后的 `Owner` 持 image/directory/hashes，返回对象的 raw pointers 指向 owner 内部，单线程正常路径的局部寿命关系正确。
- 当前测试真正通过 ctypes 调 C++ DLL，正例含当前 producer 合成 sections 与旧 rank0 离线 v2 image；负例含截断、重叠、v1/v3、错目录、少/错/非 kernel hash、坏端点/PDL、未知 header flag、非零 reserved、参数越界与缺 view。未测上述 race、symbol 起点、重复 edge、post-return owner 寿命；也未测未知 kna/ext bit 的独立负例，虽源码有掩码分支。
- 工厂只做局部格式、DAG 和 self-consistency。caller hash 与 node table 相等可由同一错误来源同时伪造；没有从当前 module bytes 重算 CRC64/SHA256，也没有 approved structural SHA、typed ABI/geometry、allocator/output/generator JSON schema、owner pin、函数 safe lookup 或 CUDA 资源验收。编译成功、旧归档通过与 6 项局部测试都不能推成 graph63 全模型可执行。

## 修复后独立复核（保留上述首审历史）

- 状态：**建议接受纯 CPU host 格式/owner 预检切片**；首审三项实现缺陷已修复。上述“6 项通过”与“可接受反例”描述的是首版历史，当前为 9 项通过、两项旧 C ABI 反例均拒绝。此结论不扩展到 native builder/Ready。
- 验证：Windows 本地 MinGW g++ 测试编译真实 DLL；单独运行 symbol 中途起点/内部 NUL、重复 edge、返回后输入变动/释放三项 C ABI 测试，3 项通过；`python -m unittest tests.test_current_v2_native_host_preflight -q`，9 项通过。未运行 SSH/GPU/CUDA。仍未做并发 race 或 sanitizer 验证。
- P1 TOCTOU 复核：`make_current_v2_direct_graph` 现于 `experiments/current_v2_native_host_preflight.cpp:43-67` 先 `owner->image.assign`，所有 header/目录/node/edge 检查读取 `owner->image`，并从私有 header 核 `hash_count` 后复制 hash；`result.file` 的 `sections/direct_views/rank_binary_hashes` 于 `:213-228` 指向 owner 保留的 directory/image/hash。成功后的 qualified `kernel_binary_hash` 调用晚于这些校验。调用完成后再改变/释放 caller image 与 hash 的 C ABI 寿命探针仍读取原 node ID、hash 与 symbol byte。原“验证 caller 后复制”路径已消失；但**复制期间**裸指针仍须上游强 pin 且无并发写，C++ 不能从裸地址强制这一前提。
- 两项 P2 反例复核：kernel symbol 现要求非空、前一字节为 NUL 或 offset 0、长度内无 NUL、末端 NUL（`:132-143`）；旧 `offset=1,length=13` 和内部 NUL 负例由真实 C ABI 拒绝。dependency 现对完整 12B `BinDependency` 去重（`:180-200`），端点/PDL/pad 在去重前验证；重复旧 edge 的真实 C ABI 负例拒绝。未见通过这两处原始路径的绕过。
- section 入口边界：`make_current_v2_direct_sections` (`:231-257`) 先把 header 与 11 个 view 内容组装进局部 image，再交相同先复制后校验工厂，发布的最终 owner 不借用 caller 的 section bytes。`sections` 描述符和每个 `data`、header、hash 在整个调用期间必须稳定；该 C ABI 只提供立即返回的 bool，长期 owner 寿命由独立 test-only `owned_create/probe/destroy` 证明 image 入口，不等于测试了跨线程变动或实际 Python provider 的 pin。
- 仍保留的后续 **P1 native 接入门槛**：`CurrentV2DirectGraph.file` 仍是公开可变 `BinaryGraphFile`，qualified `BinaryGraphFile.valid()` 只核 `direct_owner`/`sections` 非空，`section_ptr()` 与 `kernel_binary_hash()` 仍信任公开 raw pointers（合格 `BinaryGraphFormat.h:291-333`）。未来 native builder 必须只接受私有构造、不可伪造的 validated handle，并持 owner 至 native 使用完；不能接裸/可变 `.file`，亦不能让调用方替换 view/hash 后进入 qualified accessor。当前工厂成功只证明局部格式自洽，未认证 current binary、批准结构、ABI、CUDA 或模型输出。
- 独立核验与计划复评：原 P1/P2 修复均由源码路径与真实 C ABI 负例支持，接受此有界 host 子层。下一步应先封住 native builder 参数及 current module 身份/安全 lookup，再审 owner/generation 与 CUDA 构建；旧 rank0 离线 oracle 通过只证明格式兼容，不给目标 rank 提供当前函数。未使用服务器/GPU/预约；测试临时 DLL 由 harness 清理。
