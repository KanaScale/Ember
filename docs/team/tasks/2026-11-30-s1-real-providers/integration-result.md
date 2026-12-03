# S1 真实资源切片整合验收

日期：2026-11-30。主 Agent 接受本轮**限定 CPU 切片**；S1 真实模型/Foundry 全链路未完成，尚无 GPU 正确性或收益结果。用户已允许需要时尝试 GPU 预约；本轮没有 GPU claim 或 GPU 实验。

## 已交付与已验证

| 项目 | 范围与证据 |
| --- | --- |
| 当前 tensor 外部租约 | `ember/current_tensor_resources.py` 从当前 accessor 取 storage token、地址、容量、view 与显式 alias；guarded catalog 的裸 `resource/resolve` 可拒绝换代。固定环境 torch 2.14.1+cu130 的只读 CPU API smoke（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/torch-storage-api-cpu-smoke.json`）证明一个普通 view 的 token 与 offset 关系；真实 CUDA/model tensor 未验 |
| 代表图结构来源 | `ember/representative_graph_source.py` 严格读显式代表 `.cugraph` v2 的完整 DAG/PDL/属性，不输出目标 rank 的捕获参数。h20 只读 CPU 对 rank 0 的 graph 0/25/26/63 解析成功，样本（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/representative-parser-real-samples.json`）与[二进制 inventory](../../../../experiments/results/h20-2026-11-30-s0-binding-evidence/binary-topology-inventory.json)边数/hash 对上；没有全 64 图兼容或 CUDA 图构建结论 |
| TP4 整组门禁 | `ember/group_registration.py` 对四份当前本地描述做 preflight、pending 行、可见回执与 Ready/abort。没有跨进程 barrier、native IPC/VMM、device 表观测或真实回滚；原生失败采用整组废弃/重建契约 |
| 当前 binary 身份 | `ember/foundry_binary_identity.py` 对同一当前 bytes 算 SHA256 与固定 Foundry `hook.cpp` 使用的 CRC64/XZ；CRC64 标准向量通过。真实 module/symbol/ABI/function lease 尚无 loader 实现 |

主 Agent 集成回归：`python -m unittest tests.test_current_tensor_resources tests.test_resource_manifest tests.test_group_registration tests.test_collective_binding tests.test_representative_graph_source tests.test_foundry_binary_identity tests.test_binding_pipeline tests.test_kernel_registry -q`，**82 项通过**；Reviewer 独立运行相关 54 项并检查固定源码，见[审查报告](reviewer-report.md)。Python 本地无 torch/pytest；上述测试用标准库 unittest。现有跨 rank CPU `ProgramTemplate` 仍不是 `.ert`。

Reviewer 发现初版裸 `ResourceCatalog` 会绕过 tensor 换代检查；Framework 改为 guarded catalog 后复核通过。保留性能风险：每次查询全量检查 R 个资源，Q 次查询为 O(R×Q)，根区间重叠检测最坏 O(R²)；没有同机整模型成本数字，不能声称收益。

## 尚未满足的完成门槛

1. 固定一个 decode bucket，列出每节点当前参数/函数 ABI、所有权与 generation，以及 attention plan、activation/临时/VMM layout、allocator events、generator、输出和通信的实际 provider；缺项不能读取目标 rank 旧节点归档兜底。
2. 实现 Foundry 新 producer/reader/backend 与原生组注册。当前 LOAD 仍消费各 rank capture 产物，不能把本轮 CPU 结构审查等同于 CUDA 可执行图。
3. 预约 GPU 后先验单图受控输出，再证明至少一个非代表 rank 全模型绑定时无完整 capture、也不读自己的完整节点归档；最后以 h20 同机并行墙钟和稳态数据评价净收益。

本轮复评：已有证据支持继续一张图的真实 provider 闭环；尚无可执行 S1 候选，申请 GPU 只会复测旧路径，因此没有占用卡。若 attention plan/暂存布局仍只能靠目标 rank full capture 获得，按既定停止条件改接口，不重复以旧归档包装成新实现。
