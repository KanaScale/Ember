# 跨资源共享：先合并计算工作区，再评估剩余图临时区

2026-12-06，按用户要求仅分析方案；保留当前累计优化与`operator_resources`默认关闭状态，不修改生产代码、不运行GPU。目标是LOAD后实际显存下降，保持原计算能力和吞吐。

后续用户授权首选方案的审计与实现，已完成[cuBLAS/attention共享验证](../experiments/2026-12-06-blas-workspace.md)：确认两份32 MiB工作区，只合并执行stream一份；实际少32 MiB/卡，单轮吞吐−0.09%，显式入口默认关闭。下文保留原设计依据，其余候选仍未实现。

## 当前资源与优先级

| 资源组合 | 当前证据 | 优先级与收益口径 |
| --- | --- | --- |
| GEMM/cuBLAS scratch ↔ attention浮点workspace | attention已跨prefill/decode共用128 MiB；GEMM与attention在worker串行交替执行；Runtime已有cuBLAS准备入口 | **首选审计**。保留各自容量，以`max(attention需求,GEMM需求)`共槽，省去原独立GEMM backing；先确认当前大小与所有者 |
| 上述工作区 ↔ 图内短命临时区 | 当前开关两组七个图的独立记录分配均合计26 MiB/卡 | 第二顺位。按算子时序借用工作区，收益预算先按26 MiB记录规模审查，逐块证明可替代 |
| 工作区 ↔ 局部logits/公开输出 | 输出arena7.125 MiB；C64局部BF16 logits约4.63 MiB，采样发生在最后attention之后 | 并入第二项统一规划，避免另做小优化；不能与产生logits的GEMM scratch重叠 |
| prefill整数plan workspace ↔ 其他资源 | 安装的FlashInfer为prefill分配8 MiB整数workspace；decode整数工作区合计约31.4 KiB | 不优先：prefill计划贯穿多层GEMM和attention，不能当作单次attention scratch覆盖 |
| KV/权重 ↔ 计算临时区 | 当前权重15623.182 MiB、KV7680 MiB；KV组紧凑分配和按需提交已保留 | 不选：活内容跨阶段保留，无引用KV组已可回收，借用未提交VA不产生新显存收益 |

首选方案的共享对象是**计算workspace本身**，不是长期保留的输出或计划元数据。attention128 MiB已经共享过，不能再次计作prefill128+decode128的重复占用。

## 首选：保持容量的静态工作区共槽

1. **先确定实际可移除的backing。** 枚举当前GEMM的handle、stream、workspace地址/大小、allocator segment及生命周期，区分初始化专用与服务期使用。核对每个GEMM实际读取的workspace，以及attention plan/run对浮点区的使用。使用现在的源码/归档，不以历史32 MiB块直接定量当前收益。
2. **由schema声明互斥使用。** 为GEMM scratch和attention浮点scratch声明容量、对齐、写入/消费范围和串行完成域；整数plan、输入输出、KV和残差单独保活。共享容量取同一时刻需求之和的最大值，不能把同时使用的GEMM scratch与其输出强行重叠。
3. **Runtime在准备期绑定。** 在首次warmup/capture之前分配共同backing，为原cuBLAS和FlashInfer绑定视图，保持原workspace容量、算法选择及计算实现。绑定入口要覆盖真实handle/stream及后续handle获取路径；保留固定地址和原worker顺序，设计目标是热路径无新增分配、复制、映射或同步。
4. **SAVE固定计划，LOAD恢复绑定。** 在原execution contract中持久化布局、后端身份、owner及图租约。SAVE完成准备和图正确性，LOAD沿用原恢复流程；消除旧workspace分配来源，而不是另外增加一份公共池。初始化后不再使用的独占存储在Ready前按owner释放。
5. **以物理存储减少作为进入性能测试的门槛。** 对照实际独占segment/Runtime映射，确认原backing确实不再持有；随后才做Qwen3同配置LOAD开关各一次，固定KV容量及执行序列，检验显存、吞吐和启动。本轮仅提出这些步骤。

当前Runtime的`preallocate_cublas_workspaces`只调用Torch稳定shim获取cuBLAS handle，没有外部workspace绑定入口。安装的Torch头文件可见handle/stream工作区映射及大小查询接口，但这不是Ember已有的稳定绑定合同。需要的是Ember/Runtime新增准备期资源接管能力，而不是更换GEMM算法或再建一套推理框架。

## 第二顺位：逐块消除图临时区独立分配

沿用第一阶段已有的显式out绑定，逐步覆盖仍留在图池中的短命资源。为每块列出生产/消费节点，只有与attention工作区不同时存活的部分才共槽；其余保留独占。优先在SAVE前通过真实资源owner绑定地址，不在每次prefill中进入另一个动态分配池，也不在LOAD请求热路径重映射。

当前归档记录：关闭组graph0分配2+2 MiB、graph4分配20 MiB、graph5分配2 MiB；开启组graph0分配2+2 MiB、graph4分配20 MiB、graph6分配2 MiB。两组均26 MiB。第一阶段arena和局部logits的潜在收益可能与这部分重叠，不能累加报数。

## 已排除的直接重试

- [prefill动态借用图池](../experiments/2026-12-06-prefill-graph-memory.md)：历史借到64 MiB，原池没有相应释放，实际仅少2 MiB且再次访问吞吐下降。新方案必须先消除原物理分配来源，不能只扩大借用范围。
- [attention浮点workspace定容](../experiments/2026-12-06-graph-memory.md)：128→10 MiB曾省118 MiB，但复核冷批吞吐下降3.43%，已撤回。本方案保持原容量，复用不同阶段占用。
- 继续压缩385输出的三个槽：当前7.125 MiB距原接口下MLP输入输出同时存活的7.03125 MiB仅96 KiB，优先级低。

## 证据入口

- 当前内存账目：[算子资源LOAD对照](../experiments/2026-12-06-operator-resource-load.md)，`experiments/results/operator-resource-load-20261206/evidence/memory-accounting.json`。
- 当前两组归档：服务器`prefill-borrow-20261206/model/archive/rank_0/`、`operator-resources-20261206/model/archive/rank_0/`下七份`graph_*_decode_*.json`的`allocator_events`，2026-12-06只读核验。
- Runtime：`restore-native-pipeline-20261204/foundry-source-v4/csrc/CUDAGraph.cpp:298–320`；安装Torch的`ATen/cuda/CUDAContextLight.h:85–105`；安装FlashInfer的`prefill.py`工作区构造/reset。均通过h20文件读取核验，未初始化GPU。

范围说明：以上均为设计与优先级，不是已实现或已验证收益；当前没有证据支持承诺百MiB以上净节省或吞吐必不下降。历史快照中的两个32 MiB块尚未完成当前版本归属核验，26 MiB图分配事件也不是全部图相关内存或全部可释放量。跨stream/后端内部辅助stream的完成关系、计划持久内容、cache重绑、segment释放和地址对齐需在准备阶段审计；若无法消除实际物理占用或只能再省个位MiB，应停止该候选。图启动加速研究继续暂停。
