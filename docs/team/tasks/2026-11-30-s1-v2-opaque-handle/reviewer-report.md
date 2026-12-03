# S1 v2 opaque handle / Reviewer 独立审查

- 状态：CPU 句柄切片独立审查完成；**建议接受此有界改动**，不代表 native Ready。
- 结论：公开 API 已无法默认构造、从裸 `BinaryGraphFile` 构造或修改 `ValidatedCurrentV2Graph` 内部 file；两工厂只在完整 host 验证后返回句柄。正常调用面未见把裸 `BinaryGraphFile` 注入该句柄的入口。未来 builder 仍须强制以此类为参数并增加受审的窄消费接口，不能自行再接旧 qualified 裸类型。
- 改动：仅本 `reviewer-report.md`；未修改实现、测试、合格源码副本、其他报告或 canonical 文档。
- 验证：Windows 本地 `python -m unittest tests.test_current_v2_native_host_preflight -q`，11 项通过；测试内 MinGW 以 `-Wall -Wextra` 编译真实 DLL、编译期正负例及无测试宏生产 DLL，核 `nm -g`。另独立以 `g++ -fsyntax-only` 编译直接改 `h.file_.rank_binary_hashes` 的外部片段，编译器明确报 `file_ is private`（退出码 1），而非缺头文件的伪失败。未用 SSH/GPU/CUDA。
- 证据：`experiments/current_v2_native_host_preflight.h:19-56`、`.cpp:44-60,62-97,233-246,278-370`；`tests/test_current_v2_native_host_preflight.py:122-200`；合格 `BinaryGraphFormat.h` 原 SHA256 `ce44b14b66d9d12d44be5d3c7aa9f96a083ef856a92aa717405f86450a65c341`。

## 核对结果

1. **factory-only/private file：无新发现。** `ValidatedCurrentV2Graph final` 的默认构造和复制删除，接收 `BinaryGraphFile&&` 的构造为 private，两个已验证工厂是唯一 friend；公开只读 `node_count()`。测试实际拒绝默认构造、裸 file 构造/传参、旧 `.file` 和三种内部 raw pointer 修改；type traits 的正例编译成功。工厂先拥有并验证私有 image/hash，再在 `cpp:233-246` 建 owner 指向的 directory/view/hash，并最后构造句柄。类外仍能直接使用 qualified `BinaryGraphFile`，但不能把它转为该 handle；这正是下一 builder 必须收窄形参的原因。
2. **move/owner：无新发现。** `cpp:44-60` 的 move 转移 `BinaryGraphFile`（包括持有 `Owner` 的 `shared_ptr`）和节点计数，源计数归零；raw 指针指向 `Owner` 各成员的堆存储，移动 handle 本身不移动这些成员。C 探针创建、move、销毁旧对象，再清零/释放 caller image/hash，仍读到原 node/hash/symbol；move assignment 的编译性质已测，但未单独做赋值后运行期寿命负例。后续 native 消费应拒绝 moved-from `node_count()==0`，并持句柄至所有 accessor/图资源使用完成。
3. **测试 ABI：无新发现。** 头文件的 `test_probe` 与 C 测试入口均受 `EMBER_CURRENT_V2_PREFLIGHT_TESTING` 宏保护，`cpp:278-370` 亦同；无宏生产 DLL 的 `nm -g` 测试检查 `ember_validate_current_v2_image` 和 `ember_test_current_v2_owned_*` 不导出。测试宏只用于测试编译，不应加入将来生产构建。
4. **剩余调用期边界。** 两工厂仍接裸 image/section/hash 指针；输入在整个拷贝调用期间须被上游强 pin 且无并发写。测试证明返回后 owner 不依赖 caller；未测并发 race。`CurrentV2SectionView` 入口最终走同一私有 owner 验证。当前 node/hash 自洽不认证当前 module CRC/SHA、批准公共结构 SHA、typed ABI、函数/资源 owner、scope/generation、CUDA 或模型输出；离线 rank0 oracle 只作格式样本。

- 契约影响：主 Agent 下一 native builder 任务须明确只接 `ValidatedCurrentV2Graph`，不能重新开放 `file()`/mutable raw pointer 或从裸 qualified `BinaryGraphFile` 进入；受限 friend 读取前仍须补 current module/结构身份及生命周期门槛。
- 计划复评：这一改动封闭了首审公开 `.file` 绕过，值得继续当前 module 身份与安全 lookup 的小切片；对全模型免 capture 或收益无直接证据。
- 独立核验：源码、编译期诊断、CPU C ABI 和无宏符号表支持限定结论；替代绕过是未来 builder 自行接裸 qualified 类型，当前任务不能替未写的 builder 保证安全。
- 风险/未完成：运行期 move assignment、跨线程输入变动及生产 native 消费链尚未验证；没有 GPU/模型验收。
- 资源清理：测试临时 DLL 由 harness 清理；无服务器、GPU、预约或后台进程。
