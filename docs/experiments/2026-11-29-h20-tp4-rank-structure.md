# TP4 已验收归档的跨 rank 结构审计（CPU）

## 目的与范围

在不重跑 GPU、不修改归档的前提下，检查已经通过 [616 请求恢复验收](2026-11-29-h20-sglang-tp4-pull.md)的四 rank、各 64 张图，回答是否可以直接共享归档。输入为 h20 `experiments/runs/tp4-pull-observe-2026-11-29a/archive`；脚本 [`audit_rank_archive_structure.py`](../../experiments/audit_rank_archive_structure.py)仅使用标准库和文件读取，运行时 `CUDA_VISIBLE_DEVICES=''`。

**结论：四 rank 的同名图具有相同的节点身份序列和完整依赖边，但不能直接互换 rank 归档。** 不只通信参数不同，两个同名内核的二进制身份也不同。第一轮 JSON 检查没有覆盖依赖边；随后读取 `.cugraph` 补齐了边检查。结构一致不等于运行时绑定或 CUDA Graph executable 可共享。

## 字节组成

| 内容 | 四 rank 合计字节 |
| --- | ---: |
| Graph JSON | 616,050,676 |
| `.cugraph` 二进制图 | 216,042,816 |
| Packed kernel binaries | 38,072,032 |
| 其他元数据 | 2,843,452 |
| 总计 | **873,008,976（832.57 MiB）** |

每 rank 约 218.25 MB。按完整文件 SHA256 去重，只有 560,727 字节重复，约 **0.064%**，涉及三组文件；这不是“归档内容几乎没有共性”，而是文件内部少量差异就会改变整个文件 hash。也不能将约 75% 的潜在跨 rank 共享比例直接当作实测节省。未做压缩基线、未测 I/O 或重启成本，因此不据此实现新的存储格式。

## 各项一致性

rank 1/2/3 分别与 rank 0 比较：

| 检查项 | 每个对照 rank 的结果 |
| --- | --- |
| 同名图数量 | 64 / 64 |
| 节点 id、类型、函数名的有序序列 | 64 / 64 相等 |
| 已记录 `topology_key` | 64 / 64 相等 |
| 二进制节点 ID / 类型与 JSON | 64 / 64 一致，四 rank 均通过 |
| 完整依赖边（端点、端口、类型及重复次数） | 64 / 64 相等 |
| Graph allocator events | 64 / 64 相等 |
| Generator 元数据 | 64 / 64 相等 |
| 输出 Tensor 元数据整体 | 0 / 64 相等；逐字段确认仅 `tensors.0.device_index` 不同 |
| `region_layout.json` | 完全相等 |
| `decode_graphs.json` | 完全相等 |
| `warmup_state.json` | 仅 timestamp 不同 |

内核节点差异集中在两类字段：

- **`kernel_source_binary_hash`：**每个对照 rank 有 128 处差异，分别是每张图的 `_vocab_parallel_embedding_kernel` 与 `_all_gather_kernel_inner`。只用函数名匹配会漏掉不同的实际二进制。
- **`kernelParams.*.value_hex`：**rank 1/2/3 分别有 45,122 / 41,026 / 45,122 个叶字段不同。涉及 push/pull 通信、cuBLAS reduction、QK norm、RoPE、Attention、copy 等，不能把所有差异都解释为 rank 号码。

已知通信 ABI 可解释其 rank 和 peer slot / semaphore / pull buffer 排序；LOAD 仍须按[通信资源契约](sglang-communication-resource-contract.md)交换当前进程句柄和重建注册。其他参数中出现类似 Host 地址的值，但本轮没有判断它们是有效依赖、无效参数还是填充字节，**不按数值范围自动重映射或清零**。

## 二进制依赖边检查

实测归档均为 `.cugraph` v2。依据 Foundry `8ebf121` 的 `include/BinaryGraphFormat.h` 定义读取 64 字节 header、24 字节 section entry、168 字节 node entry 和 12 字节 dependency entry；v2/v3 的 generator 长度不同，本脚本不解释 generator 二进制记录，也不调用新版 LOAD 读取旧归档。

每 rank 合计 **72,131 个节点、72,067 条边**。每张图均出现 `(from_port,to_port,type)=(0,0,0)` 普通边和 `(1,0,1)` PDL 边，全部纳入比较。排序仅忽略边的序列化顺序，保留重复次数；图结构 SHA256 包含节点 ID/类型和完整边，三组对照均 64/64 相等。另检查节点 ID 唯一、端点存在、无自环、无环、二进制/JSON 节点身份一致、section 边界和计数，遇到不支持的版本或损坏内容直接失败。

这补齐了**已保存图的有向依赖结构相等**证据；不代表任意 CUDA 节点属性、内核实现、资源绑定或执行结果相等。当前差异分析仍以原始 JSON 为准。单独共享三份重复依赖表只涉及 `72,067 × 12 × 3 = 2,594,412` 字节（约总归档的 0.297%）；这是结构数据的算术上限，不是实现后的存储或启动收益。

四项 CPU 回归测试覆盖 PDL 端口/类型变化、边重复次数、节点身份错配、越界/截断、计数错误、不支持版本、未知端点和循环。测试入口：`python -m unittest discover -s tests -p test_rank_archive_structure.py -v`。

## 对后续共享的约束

本轮只收窄可行边界，不新增共享运行时：

1. 结构候选须包含依赖边；本轮已完成，但只有已验收的这份 TP4 归档。
2. 内核绑定必须使用正确二进制身份；embedding / all-gather 不能直接沿用 rank 0 的同名函数。
3. 参数绑定需要算子 ABI 或已验证的资源所有权；不能把任意 64 位值都当成设备指针。
4. 归档/文件去重、减少实际 capture、减少 LOAD build 是不同收益，须分别测量。

停止“直接复用 rank 0 文件”的预设。当前没有归档 I/O 或重复构建成本的瓶颈证据，单独边表的共享空间也小；不继续开发共享文件格式、不做 GPU 共享实验。以后只有明确测得重复 capture/build 成本，且能逐项提供正确的 rank 内核和参数绑定时，才重新进入这个候选。

完整结果：[第一轮字节/字段审计](../../experiments/results/h20-2026-11-29-tp4-rank-structure/rank-structure.json)、[补齐依赖边的完整审计](../../experiments/results/h20-2026-11-29-tp4-rank-structure/rank-dag.json)。本轮没有 GPU 分配，没有修改已验收归档。

## 后续：参数化模板评估

2026-11-29 后续根据跨 rank Graph Template 的研究安排，另行评估了“公共描述 + rank 绑定”，并完成 256 图的无损 CPU 分解及强压缩基线。它不同于本页否定的直接文件互换；单独边表的 0.297% 也不能作为全部模板收益的上限。新的[可行性与实施决策](../strategy/cross-rank-graph-template-feasibility.md)保留这里的结构/绑定约束，以减少完整 capture 依赖作为架构目标，尚未实现模板 GPU LOAD。
