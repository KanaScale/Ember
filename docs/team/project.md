# 项目定位与架构

用户于 2026-12-05 暂停进一步图恢复加速；当前阶段以整理、验收记录和主线集成为止。入口见[当前状态](status.md)与[核心实验索引](../experiments/README.md)。

## 目标和衡量标准

Ember 的最终目标是通过 Framework + Runtime co-design，找回 Foundry 在与现有推理框架集成时因兼容性约束被迫关闭、回避或削弱的优化收益，并验证新增协同机制本身的成本。研究依据为 [核心共识](../strategy/Ember_研究定位与Co-design核心共识.md) 和 [co-design 路线图](../strategy/ember-co-design-roadmap.md)。

跨 rank Graph Template 与资源语义绑定是其中一条优化解锁路径，已有较多技术积累，但不预设为整个项目的主线或最终成果。先核实具体的兼容性约束、因此损失的优化及其可测收益，再比较通信、编译/初始化、启动关键路径、Graph 复用等候选路径。模型输出、恢复正确性和实际模型的净收益是验收依据；模板体积、节点覆盖率和局部阶段耗时只是诊断指标。

当前恢复路径已收敛：TP4 BF16 fused FlashInfer SAVE/LOAD自动选择InitPlan、CPU权重双缓冲、提前module/exec预热与逐图交接，无恢复实验开关。其他后端沿用通用warmup。新归档需新SAVE；失败及收益不稳定策略保留历史归档，不进入主线。范围与验证见[统一恢复](../experiments/2026-12-04-restore-unified.md)。

原生引擎目前以三层组织：ModelAdapter（结构/权重分片）、ExecutionPlan（输入/attention/forward）、GraphManager（capture/SAVE/LOAD/replay）。后端通过InitContract声明初始化策略，固定物理KV支持动态页增长与压力重算；调度按token预算组合decode和多个prefill chunk。目前已实现页前缀共享/COW及真正batched prefill；执行协议已升级为backend-init-plan-v3-batch-prefill，需新SAVE。固定32B TP4、C8吞吐与16请求KV压力已验收，保留BF16序列分叉边界，尚不代表多模型通用性。见[基础边界](../experiments/2026-12-04-native-engine-boundaries.md)。

最新缓存/批量执行及独立FP32验证见[2026-12-05记录](../experiments/2026-12-05-prefix-batched-prefill.md)。冷/热前缀C8单轮吞吐分别提升56.72%/75.09%，本轮启动回退，不将吞吐收益当作启动收益。

第二模型Llama已接入共享dense模型/TP loader，支持无Q/K Norm、llama3 RoPE与多EOS。TinyLlama真实权重TP4在修正残差BF16累积舍入后通过独立FP32数值、新SAVE/LOAD、零capture及多请求验收；保留冷/热greedy近分数分叉边界。Llama TP fastpath静态使用FP32残差，BF16权重/GEMM/KV不变，无实验开关。Llama暂不使用Qwen3专用fused decode/免forward InitPlan；当前TP执行身份dense-decoder-v2-fp32-llama-residual要求新SAVE。见[CPU适配](../experiments/2026-12-05-second-model-cpu.md)、[首轮失败](../experiments/2026-12-05-tinyllama-gpu.md)与[修正及单轮性能](../experiments/2026-12-05-bf16-residual.md)。

## 真实实现布局

最新原生TP可选`decode_fusion`已通过固定32B TP4验收：QK norm/RoPE/KV写融合、直接slot表短上下文attention、device表绑定当前peer的push通信，单轮decode基本追平SGLang。它复用独立kernel/JIT包而不使用SGLang引擎；原生SAVE/LOAD仍无capture回退。数值与适用边界见[实测报告](../experiments/2026-12-04-decode-bottlenecks.md)，不是恢复跨rank模板研究。

2026-12-04用户决定暂停在线跨rank Graph Template重建研究：现有实现相对完整归档LOAD恢复更慢，未取得额外稳态收益；磁盘归档缩小不是当前关键目标。保留技术成果与证据，用户明确恢复前停止该路径新增开发和GPU实验。后续co-design选题回到具体兼容性损失与实际模型收益，详见[当前状态](status.md)及[ADR-015](decisions.md)。

| 层次 | 当前入口 | 职责 / 限制 |
| --- | --- | --- |
| 单卡原型 | [Engine](../../ember/engine.py)、[Scheduler](../../ember/scheduler.py)、[KV cache](../../ember/kv_cache.py)、[Qwen3](../../ember/models/qwen3.py) | 请求执行、分页 KV、batching；不是原生 TP4 引擎 |
| 单卡图执行 | [GraphManager](../../ember/graph_manager.py)、[persistence](../../ember/persistence.py) | 物化资源，native/SAVE/LOAD，填入每步输入、plan、replay |
| 原生多卡引擎 | [TensorParallelEngine](../../ember/tp_engine.py)、[worker](../../ember/tp_worker.py)、[TP Qwen3](../../ember/models/qwen3_tp.py)、[通信](../../ember/tp_collective.py) | 不导入SGLang Engine/ModelRunner；连续批处理、TP2/TP4、分页KV、全组Ready、完整rank SAVE/LOAD。默认chunk prefill、合并投影与融合小算子，固定32B TP4收益与数值边界见[吞吐报告](../experiments/native-engine-history.md#2026-12-04-native-throughput) |
| 声明式模板 | [graph_template](../../ember/graph_template.py) | 显式 ABI、KernelVariant、RankBinding、跨 rank 一致性检查；当前为 kernel 节点语义层 |
| 直接模板加载 | [direct_template](../../ember/direct_template.py)、[C++ reader](../../experiments/direct_template_reader.inc) | 公共结构与 rank 参数分离、Runtime 直接消费；仍有 capture 依赖 |
| 调用级绑定 | [gemm_calls](../../ember/gemm_calls.py)、[gemm_binding](../../ember/gemm_binding.py) | 调用描述、命名资源与当前 rank 绑定；目前覆盖六类算子 |
| 当前资源与全图绑定 | [binding_pipeline](../../ember/binding_pipeline.py)、[resource_manifest](../../ember/resource_manifest.py)、[batch_current_binding](../../ember/batch_current_binding.py)、[collective_binding](../../ember/collective_binding.py) | Framework提供当前资源/调用记录，Runtime生产并持有native图；固定Qwen3-32B BF16 TP4全部64图及正常请求已验收，通用稳定全模型API仍未统一 |
| 成熟框架集成 | [SGLang runner](../../experiments/run_sglang_foundry_tp2.py)、[TP4 probe](../../experiments/foundry_tp4_pull_probe.py)、[绑定 runner](../../experiments/run_gemm_binding_model.py) | SGLang / Foundry fork 和 overlay 实验；历史跨 rank 模板与性能结果来自这一层，不能归给原生引擎 |
| 研究展示 | [站点源码](../../site/ember-lab/README.md) | 展示经过核验的结果，仓库证据为准；不是实验控制面 |

现有仓库没有独立的 `ember/framework/` 与 `ember/runtime/` 包。按实际源码边界实施改动，不为了旧角色分工搬动代码。

## 执行与恢复边界

Framework 声明模型资源和算子调用语义 → Runtime 校验模板/ABI 与当前进程资源 → Integration 协调 SAVE/LOAD、rank 和 communicator → Framework 更新每步元数据并执行。

单卡原型已有 Prepare → Materialize → Capture/Restore → 每步 Plan/Replay 边界。已暂停的跨 rank 调用绑定研究曾向同样明确的资源边界演进，**尚不是统一稳定的全模型 API**。当前签名和待实现责任见 [接口契约](interfaces.md)。

原生多卡路径将资源、通信、图准备和全组 Ready 纳入显式生命周期，native capture 与 SAVE/LOAD 是并列分支。完整rank提交与轻量配置检查由coordinator管理，各worker持有当前通信关系和固定地址资源；LOAD禁止Python CUDA Graph capture，无静默回退。性能原型不在启动扫描全部checkpoint/归档内容，也不在每步重复全rank采样比较；实验完整性记录与输出诊断留在服务之外。它沿用完整rank归档，不是恢复已暂停的在线共享模板研究，也未继承旧SGLang路径的吞吐或启动收益。

总体推进顺序：识别已有集成中的具体优化损失及其根因，选择有证据且值得投入的 co-design 切片，完成同版本模型正确性与对照/消融，再决定是否抽象和扩展。跨 rank 模板若继续推进，仍须单独证明非代表 rank 免完整 capture、全模型绑定与成本收益；这不是其他路径的前置条件。每条路径都允许“无收益，停止该路径”的结论。具体近期安排见[当前状态](status.md)。
