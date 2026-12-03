# S1：v2 单图内存 owner 的纯 CPU 原生预检切片

- 状态：修复后通过独立 CPU 审查；仅 host 格式子层，与已冻结的 GPU smoke 独立。
- 主 Agent：当前会话；Runtime 专家独占实现；Reviewer 独立审查。不得再委派。
- 目标贡献：在不调用 CUDA、不读目标 rank 旧节点归档的情况下，为合格 Foundry v2 的 11-section 内存输入提供可复用的 C++ owner/边界预检原型；先堵 `BinaryGraphFile.direct_owner` 的无界 `rank_binary_hashes[index]` 与不完整目录/view 缺口。此切片不是完整 native graph build/finish，也不标记 graph 63 Ready。
- 必要上下文：`AGENTS.md`、`docs/team/{README,project,status,interfaces}.md`、[Runtime 设计](../2026-11-30-s1-v2-native-entry/runtime-report.md)、[Integration 审计](../2026-11-30-s1-v2-native-entry/integration-report.md)、[Reviewer P1](../2026-11-30-s1-v2-native-entry/reviewer-report.md)，以及合格源码副本 `experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-v2-source/BinaryGraphFormat.h`、`ember/current_v2_sections.py`。固定 v2，不用本地 v3 only 源。
- 可写文件：Runtime 独占新 `experiments/current_v2_native_host_preflight.cpp`、`tests/test_current_v2_native_host_preflight.py` 及本任务 `runtime-report.md`；若需要头文件，可新增 `experiments/current_v2_native_host_preflight.h`。不改合格源码副本、固定 SGLang fork、smoke、manifest、旧实验/测试或 canonical 文档。共享工作区含他人改动，禁止回退。
- 实现边界：提供接受当前**内存** blob/section views 与逐节点 current hash 数组的 C++ validator/factory；在访问任何 section/`rank_binary_hashes` 前验 magic、精确 version=2、已知 flags/reserved、11 个按 type 的目录、范围/对齐/不重叠、node/edge/param section 尺寸、hash 数组长度及 kernel node table 与数组逐项一致（非 kernel 为 0）。未知类型、越界、截断、重复/缺 section、错误 PDL encoding fail closed。可附只供测试的 CLI 读取 fixture，但生产 API 不接路径。真实结构 SHA、typed ABI/函数/allocator/output/生成器和 CUDA owner 仍须明确拒绝或标待实现，不能自称完整 native preflight。
- 验收：用 MinGW g++ 编译并对合成当前 producer fixture及实际代表 v2 图的只读离线样本做正例，构造截断/目录重叠/错版本/缺 hash/错 hash/坏边负例；测试要证明错误被 C++ 代码拒绝且无 CUDA/文件 fallback。保持测试输入短小，真实旧图只作离线 oracle，不是运行时来源。报告列明编译命令、所验/未验字段、性能复杂度与下一切片。Reviewer 独立复核后才整合。
- 预算/停止：CPU only，不 SSH/GPU/部署；若合格 header 与编译器不兼容或 API 设计需要 CUDA type，停止并报告最小证据，不改旧 reader 兜底。同一失败无新信息不重复。报告按模板落盘，返回简短摘要。

## 独立审查后的修复范围

Reviewer [报告](reviewer-report.md)复现 symbol 起点后移和重复 edge 被接受；并发现先验证 caller 可变 image/hash、后复制到 owner 的 TOCTOU P1。Runtime 对既有白名单文件修复这三项，测试直接经 C++ DLL 拒绝两个旧反例，并在输入释放/变动后检查返回 owner 的 accessor 仍读私有副本。raw pointer 输入在拷贝期间需明确强 pin/不可并发写前置条件；复制后只读私有副本。新增测试不得只镜像 Python validator。公开可变 `.file` 绕过属于下一 native builder 门槛，本切片报告必须保留，不能据此宣称端到端安全。Reviewer 修复后再次独立复核。

## 主 Agent 验收记录

Runtime [修复报告](runtime-report.md)记录先复制后验证、symbol/重复边拒绝与 owner 寿命；我复跑 `python -m unittest tests.test_current_v2_native_host_preflight -q`，9 项通过，目标文件 `git diff --check` 通过。[Reviewer 复核](reviewer-report.md)用原 C ABI 反例确认已拒绝并接受该 CPU host 切片。保留调用期强 pin/不可并发写、公开可变 `.file` 不可送 native builder、当前 hash/结构 SHA/函数/allocator/模型均未验。下一步需单独实现不可伪造 validated handle 与合格 v2 native 入口。
