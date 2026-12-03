# S1：合格 v2 当前函数安全查询与模块 owner 合同

- 状态：只读合同与独立复核完成；不是 CUDA 函数已验证。
- 主 Agent：当前会话；Runtime 专家独占本任务报告，Reviewer 后续独立复核。不得再委派。
- 目标贡献：为 `ValidatedCurrentV2Graph` 之后的 native 单图入口确定不会进入旧 `query_function_handle` 的 `abort()`、也不会在当前模块换代时悬空的函数获取路径。明确哪些真实合格 v2 API 可复用，哪些须新加 checked hook/owner lease。此任务不改 hook、builder、模块或 GPU。
- 工作位置：`D:\Ember`，分支 `feature/cross-rank-graph-template`，大量既有 dirty/untracked 保留。合格 h20 `foundry-operator-runtime-20261130b` 的只读源码副本 `experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-v2-source/`，so SHA256 `49df293aad18ba68e16fc9094babf0e8b221e8e38b76f43d8d335cdda0443310`；本地 v3 only fork不能当该构建事实。
- 必读：`AGENTS.md`、`docs/team/{README,project,status,interfaces}.md`、[native 设计](../2026-11-30-s1-v2-native-entry/runtime-report.md)、[独立审查](../2026-11-30-s1-v2-native-entry/reviewer-report.md)、[私有 handle 审查](../2026-11-30-s1-v2-opaque-handle/reviewer-report.md)，定向查看合格 `hook.cpp/h`、`CUDAGraphParallel.cpp`、`binding.cpp`、注册/卸载相关头源。
- 已知事实：旧 `query_function_handle(hash,symbol)` 查无 hash 或 symbol 会 `abort()`；映射是并发 map，返回 raw `CUfunction/CUkernel`，其生命周期不能只凭查表存在来断定。当前 binary SHA256/Foundry CRC64 的 CPU 工具已存在，但不证明 module owner/ABI。
- 可写白名单：仅本任务 `runtime-report.md`；所有源码、测试、其他报告、canonical 文档与服务器只读。共享工作区可能有其他 Agent 编辑，不回退。
- 审计验收：列出注册→查找→可能卸载/替换的实际函数、锁/并发 map 语义、hash 冲突/符号缺失/模块换代/handle 生存期；给出最小可恢复 checked lookup 与强 lease 的调用签名、前置身份、保持期和错误路径，指出新 builder 避开旧 abort 函数的**具体**替换点。区分源码已证明与需实测的 CUDA module/ABI；建议一组 CPU fake/编译期负例和最小真实构建检查。若取回源码缺注册/卸载函数，列缺失文件与证据，不推断无卸载。
- 预算/停止：只读 CPU 源码、有限文件；不 SSH/GPU/模型/部署，不做另一轮泛泛架构方案。发现必须靠旧 abort 或目标 rank 旧归档才可 lookup 时报告阻断。按模板只写报告，返回简短结构化摘要；主 Agent 随后决定实现白名单与独立审查。

## 主 Agent 验收记录

Runtime [报告](runtime-report.md)核到合格 v2 `hook.cpp/h` 的登记与查询签名，新增只读取回的 `hook.h` h20/local SHA256 同为 `afc3990a6187139c6acac25f327d46510389f254df925762ef9dd39e6dd72b64`。[Reviewer 独立复核](reviewer-report.md)进一步确认普通 driver load 即使关闭 skip 也不填 hash→handles 表；严格 binary prepare/prewarm 的旧查询均可 `abort()`。接受作为下一实现设计依据，尚无 current registrar/checked lookup/强 module lease、CUDA 编译或模型验证。用户要求当前工作收尾后暂停，暂不启动下一实现。
