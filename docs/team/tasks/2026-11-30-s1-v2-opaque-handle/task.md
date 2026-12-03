# S1：v2 CPU 预检结果收为只读 validated handle

- 状态：通过独立 CPU 审查；仅 host 入口强化，非 Foundry native build。
- 主 Agent：当前会话；Runtime 独占实现，Reviewer 后续独立审查。专家不得再委派。
- 目标贡献：消除已审查 host 预检结果公开可变 `.file` 的原生接入绕过，让未来新 builder 只能接 factory 生成且持有私有 bytes/目录/hash owner 的句柄。它不认证当前 module/结构 SHA/CUDA，也不接旧 abort hook。
- 工作位置：`D:\Ember`，分支 `feature/cross-rank-graph-template`，HEAD `7d20f76…`；主仓及嵌套 fork 存在重要 dirty/untracked，全部保留。本任务只改上一 CPU 切片文件，不改合格 h20 v2 源副本或 smoke。
- 必读：`AGENTS.md`、`docs/team/{README,project,status,interfaces}.md`、[原任务/验收](../2026-11-30-s1-v2-host-preflight/task.md)、[Reviewer 复核](../2026-11-30-s1-v2-host-preflight/reviewer-report.md)、[native 设计审查](../2026-11-30-s1-v2-native-entry/reviewer-report.md)、合格 `BinaryGraphFormat.h` SHA256 `ce44b14b66d9d12d44be5d3c7aa9f96a083ef856a92aa717405f86450a65c341`。
- 现状：两个工厂已 CPU 验证 11 section、边界/DAG/PDL/逐节点 hash 自洽并先复制 caller 输入；9 项真实 MinGW DLL 测试通过。公开 `CurrentV2DirectGraph.file` 仍可在验证后改 raw pointer。调用期裸输入 pin/不可并发写合同仍由上层承担。
- 可写白名单：Runtime 独占 `experiments/current_v2_native_host_preflight.h`、`.cpp`、`tests/test_current_v2_native_host_preflight.py` 和本任务 `runtime-report.md`。不得改 qualified 源/旧报告、固定 fork、smoke、其他任务或 canonical 文档。你不是唯一在工作区工作的 Agent，不能回退他人编辑。
- 实现边界：把工厂成功值改为不可由调用方伪造/修改内部 `BinaryGraphFile` 的 move-safe、拥有者持有的 `ValidatedCurrentV2Graph`（具体 C++ 形态由 Runtime 定）；默认构造与裸 `BinaryGraphFile` 注入禁止。只暴露稳定节点计数等只读非危险元数据；仅声明将来新 builder 的受限访问接口，不能以泛用 `file()` 或 mutable 指针重新公开。既有 C 测试入口可由仅测试编译开关访问内部，生产 API 不导出逃逸入口。工厂完整格式验证前不得发布 handle；move/销毁后 raw owner 不悬空。不得调用 CUDA、文件路径 loader 或旧 `query_function_handle`。
- 验收：MinGW C++ 编译期负例证明外部代码不能默认构造、传裸 `BinaryGraphFile`、修改内部 section/hash/view；运行期目标 9 项及输入释放后 accessor 寿命、move/destroy 测试通过。留清楚的未来 builder 受限消费方式，不用一个可复制公开 struct 冒充不可伪造。编译 `-Wall -Wextra`、目标 CPU unittest、补丁检查通过。若 qualified `BinaryGraphFile` 的公开性无法在新 API 层隔离，报告具体阻断而非放宽。
- 假设/反证：host validator 的返回对象可以变为受限 C++ 类型而不改变已验格式行为；若必须把 mutable `BinaryGraphFile` 公开给普通调用方才可进入后端，则本路径不能当安全 gate，应重设计 builder 边界。
- 预算/停止：仅本地 CPU，最多一轮实现+必要修复；不 SSH/GPU/模型/部署、不接服务器预约。Reviewer 独立复核后才更新 canonical 状态。报告仅写本任务报告，返回简短结构化摘要。

## 主 Agent 验收记录

Runtime [实现](runtime-report.md)收起公开 `.file`，工厂仅返回私有 `ValidatedCurrentV2Graph`，无测试宏的生产编译不导出 C 探针。我复跑 11 项 CPU 测试，目标补丁检查通过；[Reviewer 独立审查](reviewer-report.md)另用外部 g++ 编译期反例确认私有字段不可修改，接受此有界切片。保留输入拷贝期间 caller 强 pin/不可并发写、moved-from handle 不能消费以及未来 builder **只接 validated handle** 的接口门槛；当前 module/结构 SHA/ABI/CUDA/模型均未验。
