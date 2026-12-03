# 从 Graph 63 扩展到 64 张 decode 图的初步审计

日期：2026-12-01。状态：只读源码与已保存的 rank 0 SAVE 归档审计；尚未实现或验证新图重建。

## 已核事实

使用 同通信 64-bucket capture 原始归档（本地材料，未纳入 Git：`experiments/results/h20-2026-12-01-graph63-sharedpath-64`）的 rank 0 JSON，按 `graph_*.json` 解析 64 张图；机器可读清点（本地材料，未纳入 Git：`experiments/results/h20-2026-12-01-graph63-sharedpath-64/all-bucket-rank0-audit.json`）已保存。节点规模并不统一：32 张各 1,095 节点，30 张各 1,159 节点，batch 8 一张 1,223 节点，batch 64 一张 1,098 节点，合计每 rank **72,131 节点**（四 rank 若逐图处理为 288,524 节点）。batch 8 有 64 个 `MemsetNode`；其余 63 张为 event+kernel。batch 1–38 各有 129 个 `all_reduce_1shot_push_kernel`；batch 39–64 没有该 push 符号，后者具体通信函数仍需逐图确认。部分 JSON 省略 `dependencies`，因为归档按拓扑组去重；不能把字段缺失误认作无边。此审计只看 rank 0；四 rank 同构及当前参数仍需验证。

当前代码明确固定 graph 63/batch 1：`graph63_current_native_probe.py` 要求 1,095 节点、1,094 边和 64 个 attention 包；`graph63_current_full_graph.py` 要求 705+129+128+3 节点来源、129 次 push、1,094 kernel 和固定 logits；`current_v2_sections.py` 限 129 push 序列、固定 graph 63 attention ABI、只接受 kernel/event 类型；`graph63_activation_layout.py` 固定合格 VMM 布局；服务 bridge 只接受 batch 1。扩展首先要处理 shape 对应的函数/参数/输出/临时内存与通信模式，随后才是循环生产图。

## 有界推进顺序

1. **第二张图（batch 2）**：取得其当前参数和新增 64 节点的来源；把节点数量、shape、输出槽与 attention plan 从 graph 63 常量改为显式图描述。四 rank 各自构建、固定输出与同配置 capture 对照；不把旧 graph 63 结果外推。
2. **边界图（batch 8、39、64）**：batch 8 补 `MemsetNode` 当前 provider；batch 39 确认并接入切换后的通信注册与 workspace；batch 64 核额外节点/输出。每类先通过一张图，避免先生成 64 份硬编码。
3. **共享准备与全 64 图**：同一 rank 的模型权重、当前函数 registry、VMM、通信资源与 owner 尽量只准备一次，各图仅生成 shape 专属 plan/参数与 sections；按四 rank 并行墙钟量“首次准备 + 每新增图”，再验所有图和真实模型请求。若逐图重复 graph 63 的完整准备，将不可能优于现有 capture 启动。

冷启动门槛必须按相同通信实现和全部 64 图覆盖比较。现有跳检实验只重建 graph 63 即约 52.0 s，而同通信 64 图完整 capture 约 47.0 s；因此**直接复制单图路径没有已证实的启动收益**。这份清点是实施计划，不是多图重建成果；每阶段失败或无净收益应记录并重估该 co-design 路径。
