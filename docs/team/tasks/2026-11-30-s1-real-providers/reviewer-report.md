# 2026-11-30-s1-real-providers / 独立 Reviewer 结果

- 状态：建议**接受本轮限定的 CPU 切片**，S1 真实 provider/Foundry 后端仍未完成；不可据此启动“非代表 rank 全模型免 capture”或收益结论。
- 结论：当前 tensor lease、代表二进制结构资格审查、TP4 整组注册门禁和当前 binary CRC64/SHA256 工具的实现与各自声明的 CPU 边界一致。审查中发现并复现一个绑定目录绕过换代检查的问题，Framework 已修复并由我复核；当前没有剩余可复现的 P0–P2 CPU 正确性缺陷。全量重查的启动成本可能很大，真实模型、原生通信、CUDA module/graph 生命周期与端到端输出仍为证据空白。
- 改动：仅新增本报告；未修改被审代码、测试或 canonical 文档。
- 验证：本地 Python 3.13.2，`python -m unittest tests.test_representative_graph_source tests.test_current_tensor_resources tests.test_resource_manifest tests.test_group_registration tests.test_collective_binding tests.test_foundry_binary_identity -q`，54 项通过；对四个新模块及测试的 `python -m compileall -q ...` 通过。没有 SSH/GPU；远端只读 CPU 证据由主 Agent 采集，我核对其落盘 JSON 与既有 inventory 的 hash/边数一致。
- 版本与来源：主仓库 HEAD `7d20f76c7e342db1acba2304c2a3660bff3409ce`，大量原有 dirty/未跟踪内容保留；本地固定 SGLang fork HEAD `b8eab207d843333be3a5a6739678dd59fe47e89a` 且 clean，本地 Foundry snapshot HEAD `8ebf121eb0a6503da0d672eb34ba6b295bf3f7a1` 且 clean。固定 `hook.cpp:535-541,921,1026,1666,1750,4613-4650` 确认 CRC64、module handle 登记和查询；固定 `BinaryGraphIO.cpp:332-417` 确认 v2 section 顺序、8 字节 padding 和完整属性 flag。服务器实际安装构建身份本审查未重取。

## 发现与修复核验

1. **已修复 P2：裸目录绕过当前 tensor 换代检查。** 初版 `CurrentTensorResources.resolve` 重查 accessor，但初版公开的 `.catalog` 是普通 `ResourceCatalog`；`bind_program` 在 `ember/binding_pipeline.py:277-359` 直接调用 `catalog.resource/resolve`，因此传入该目录后替换模型 tensor 仍可返回旧地址。Framework 改为 `_CurrentResourceCatalog.require_live/resolve`，使裸 `.catalog` 的 `resource/resolve` 和 `BoundProgram.require_live` 均重查当前 accessor 并限制声明 view。新增 `test_bare_catalog_rechecks_before_pipeline_access`，我独立重跑相关 24 项测试通过。后续调用仍须在图使用期间持有 lease、drain 后销毁；CPU recheck 不能同步异步 CUDA 写入。
2. **无未修复 P0–P2 正确性发现**，限于上述 CPU 合同与所读源码。`GroupRegistration` 的 `table_empty=True`、`RegistrationReceipt.completed/visible` 均是未来原生 provider 的声明，不是 CPU 从 GPU 表独立观测；代码没有把它们称为已验证 native rollback。`read_representative_graph` 不生产 `.ert`、不遍历 rank 目录，也不从 member JSON 兜底；`source_sha256` 是含代表 rank 捕获值的来源哈希，实际可共享结构应使用 `structural_sha256` 且由当前 rank 语义/ABI 另验。
3. **P2 性能风险，尚未量测：全量当前性检查的乘积成本。** 修复后的 `ember/current_tensor_resources.py:125-133,185-188` 让每次裸目录 `require_live/resource/resolve` 都对全部 R 个 TensorSource 重取 PyTorch storage/token/形状快照；绑定若有 Q 次资源查询，检查为 O(R×Q)，还未计 Python↔torch 调用成本。`ember/resource_manifest.py:175,204-207` 每个新根与全部旧根线性检查区间重叠，R 个根的物化最坏 O(R²)。旧模型每 rank 有数万绑定节点，这个新安全检查可能抵消启动收益，但当前代码无同机整模型计时，不能推断实际量级。安全优化需要 Framework owner 在绑定至 graph drain/destroy 期间提供独占或可证明不换代的 pin/epoch；在 pin 内做事务开始/结束的全量校验，查询时仅做本资源 view 范围/类型检查，并在 Ready 前核验 epoch，避免并发替换与 ABA。根区间可改为有序区间检查 O(R log R)。在真实模型同机脚本分别计物化、绑定、graph build 和总墙钟，再决定该优化是否值得；不能仅删除重查以求速度。

## 原始证据、反例与验证边界

- 代表图真实样本（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/representative-parser-real-samples.json`） 是主 Agent 在 h20 对**代表 rank 0**历史归档做只读 CPU parser probe：graph 0/25/26/63 解析出 1097/1094/1094/1094 条边，PDL 770/770/770/834。逐项 `source_sha256` 和边数与 [原始二进制拓扑 inventory](../../../../experiments/results/h20-2026-11-30-s0-binding-evidence/binary-topology-inventory.json) rank 0 记录一致；我本地用标准库脚本重建该对照。此前六项 parser unittest 只含合成 binary 与 inventory JSON，不构成真实 parser 兼容性证据；新增 probe 补足四张样本，尚未覆盖全部 64 图或目标 rank。
- 真实 torch CPU API smoke（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/torch-storage-api-cpu-smoke.json`） 由主 Agent 用 seeded 环境 `torch 2.14.1+cu130` 采集：`untyped_storage()._cdata` 为 int，两个 view 共享 token，storage base、view data pointer 与 element offset 关系成立。这只核实接口形状和一个 CPU view；不能外推 CUDA tensor、VMM alias、模型权重替换或 FlashInfer 内部状态。
- 函数身份工具的 CRC64/XZ 标准向量 `123456789 -> 995DC9BBDF1939FA` 与固定 `hook.cpp` 模板参数一致；它验证**所给当前 bytes**的 SHA256 与 CRC64，没有证明 hook 对同一 bytes 实际装载、symbol/ABI 匹配或 module lease 存活。C++ `query_function_handle` 对缺失 hash/symbol 会 `abort()`，生产接缝须先验证并防止这一错误路径直达模型进程。
- `GroupRegistration` 用四份本地描述模拟全组 preflight；实际 SGLang rank 分处进程，仍需 transport/rendezvous、capture scope 结束后的 `_register_graph_inputs`、当前 pending 对账、device 表读回与整组失败清理。原生 registrar 没有逐事务 rollback/unregister，不能把本 CPU Ready 回执当作真实通信成功。

## 计划复评与下一步门槛

本轮切片降低了“当前资源及结构输入是否能严格表达”的不确定性，尤其确认旧 member JSON 不能充当 DAG 来源。它尚未消除非代表 rank 的完整 capture/自身节点归档依赖，也没有启动或稳态收益。建议主 Agent 在固定一个 decode bucket 上先产出**完整当前资源覆盖清单**（权重/KV、activation/plan、VMM/allocator、output/generator、全部调用和函数 ABI），每项标记当前 provider 或缺失；再实现单图 rank-local producer/backend 与组级原生注册，CPU 拒绝缺项后才预约 GPU 做受控输出。若 attention plan 或暂存布局只能由目标 rank full capture 得到，按既定停止条件调整接口，不重复将旧归档包装成新 producer。

独立核验限制：我没有重新取回服务器二进制或运行 torch/CUDA；四张真实样本和 CPU torch smoke 由主 Agent 提供，hash/计数与本地已存 inventory 的对应关系已复核。没有新模型输出、同机计时或 GPU claim。本审查未建立“无收益”或“有收益”结论。资源清理：无进程、预约或外部文件需清理。
