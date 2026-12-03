# S1 graph 63 当前来源与 v2 producer：主 Agent 验收

- 日期：2026-11-30；仅接受限定 CPU 合同。[Framework 报告](framework-report.md)、[Runtime 报告](runtime-report.md)、[独立审查](reviewer-report.md)给出源码、修复与限制。
- 已实现：`Graph63FrameworkResources` 在显式已准备 owner 与外部 pin 前提下，守护固定 Qwen3 BF16 TP4 的 385 名权重加 embedding、64 对 KV、request map、decode 输入和 logits output 的当前 tensor/storage/alias/config。`CurrentV2SingleGraph` 只从代表公共结构及逐节点当前回执构造受限 v2 的 11 sections；合成 kernel+event 图经严格 parser round-trip。真实 graph 63 无当前 provider 时 fail closed，不读取目标 rank 旧归档/`.ert`/JSON fallback。
- 独立修复：Framework config/ABI 字段换代、Runtime extra 参数未消费 gap/tail、output/allocator/generator/event/function owner 失效后二次序列化均现拒绝。Reviewer 复核原复现；主 Agent 执行 `python -m unittest tests.test_graph63_framework_resources tests.test_current_tensor_resources tests.test_current_v2_sections tests.test_representative_graph_source tests.test_foundry_binary_identity -q`，28 项通过。
- 未实现：固定 fork 的无完整 capture 正常启动接线与真实 owner pin、FlashInfer 独立 plan、graph 63 的 peer push 参数和 1,095 节点完整当前绑定、output `[1,151936]` 与 producer 的语义连接、native safe lookup/单图入口及 CUDA 图/模型输出。`to_binary_for_cpu_test` 仅是离线格式测试；CPU 回执不能证明真实 CUDA owner/handle/VMM。没有 GPU 或性能结果。
- 下一步：按 [静态准备任务](../2026-11-30-s1-graph63-capture-free-prep/task.md)完成 opt-in fork 接缝与审查，再设计单一变量 GPU smoke；同时定义 push peer provider 与 output spec 接线。若真实 plan/activation/VMM 必须依赖目标完整 capture/归档，按 [ADR-006](../../decisions.md) 改显式 provider/局部 lowering。
- 工作区：保留所有既有 dirty/untracked；未提交/发布。无本任务 GPU 预约或作业。
