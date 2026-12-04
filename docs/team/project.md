# 项目定位与架构

## 目标和衡量标准

Ember 的最终目标是通过 Framework + Runtime co-design，找回 Foundry 在与现有推理框架集成时因兼容性约束被迫关闭、回避或削弱的优化收益，并验证新增协同机制本身的成本。研究依据为 [核心共识](../strategy/Ember_研究定位与Co-design核心共识.md) 和 [co-design 路线图](../strategy/ember-co-design-roadmap.md)。

跨 rank Graph Template 与资源语义绑定是其中一条优化解锁路径，已有较多技术积累，但不预设为整个项目的主线或最终成果。先核实具体的兼容性约束、因此损失的优化及其可测收益，再比较通信、编译/初始化、启动关键路径、Graph 复用等候选路径。模型输出、恢复正确性和实际模型的净收益是验收依据；模板体积、节点覆盖率和局部阶段耗时只是诊断指标。

## 真实实现布局

2026-12-04用户决定暂停在线跨rank Graph Template重建研究：现有实现相对完整归档LOAD恢复更慢，未取得额外稳态收益；磁盘归档缩小不是当前关键目标。保留技术成果与证据，用户明确恢复前停止该路径新增开发和GPU实验。后续co-design选题回到具体兼容性损失与实际模型收益，详见[当前状态](status.md)及[ADR-015](decisions.md)。

| 层次 | 当前入口 | 职责 / 限制 |
| --- | --- | --- |
| 单卡原型 | [Engine](../../ember/engine.py)、[Scheduler](../../ember/scheduler.py)、[KV cache](../../ember/kv_cache.py)、[Qwen3](../../ember/models/qwen3.py) | 请求执行、分页 KV、batching；不是原生 TP4 引擎 |
| 单卡图执行 | [GraphManager](../../ember/graph_manager.py)、[persistence](../../ember/persistence.py) | 物化资源，native/SAVE/LOAD，填入每步输入、plan、replay |
| 声明式模板 | [graph_template](../../ember/graph_template.py) | 显式 ABI、KernelVariant、RankBinding、跨 rank 一致性检查；当前为 kernel 节点语义层 |
| 直接模板加载 | [direct_template](../../ember/direct_template.py)、[C++ reader](../../experiments/direct_template_reader.inc) | 公共结构与 rank 参数分离、Runtime 直接消费；仍有 capture 依赖 |
| 调用级绑定 | [gemm_calls](../../ember/gemm_calls.py)、[gemm_binding](../../ember/gemm_binding.py) | 调用描述、命名资源与当前 rank 绑定；目前覆盖六类算子 |
| 当前资源与全图绑定 | [binding_pipeline](../../ember/binding_pipeline.py)、[resource_manifest](../../ember/resource_manifest.py)、[batch_current_binding](../../ember/batch_current_binding.py)、[collective_binding](../../ember/collective_binding.py) | Framework提供当前资源/调用记录，Runtime生产并持有native图；固定Qwen3-32B BF16 TP4全部64图及正常请求已验收，通用稳定全模型API仍未统一 |
| 成熟框架集成 | [SGLang runner](../../experiments/run_sglang_foundry_tp2.py)、[TP4 probe](../../experiments/foundry_tp4_pull_probe.py)、[绑定 runner](../../experiments/run_gemm_binding_model.py) | SGLang / Foundry fork 和 overlay 实验；TP2/TP4 证据来自这一层 |
| 研究展示 | [站点源码](../../site/ember-lab/README.md) | 展示经过核验的结果，仓库证据为准；不是实验控制面 |

现有仓库没有独立的 `ember/framework/` 与 `ember/runtime/` 包。按实际源码边界实施改动，不为了旧角色分工搬动代码。

## 执行与恢复边界

Framework 声明模型资源和算子调用语义 → Runtime 校验模板/ABI 与当前进程资源 → Integration 协调 SAVE/LOAD、rank 和 communicator → Framework 更新每步元数据并执行。

单卡原型已有 Prepare → Materialize → Capture/Restore → 每步 Plan/Replay 边界。跨 rank 调用绑定正在向同样明确的资源边界演进，**尚不是统一稳定的全模型 API**。当前签名和待实现责任见 [接口契约](interfaces.md)。

总体推进顺序：识别已有集成中的具体优化损失及其根因，选择有证据且值得投入的 co-design 切片，完成同版本模型正确性与对照/消融，再决定是否抽象和扩展。跨 rank 模板若继续推进，仍须单独证明非代表 rank 免完整 capture、全模型绑定与成本收益；这不是其他路径的前置条件。每条路径都允许“无收益，停止该路径”的结论。具体近期安排见[当前状态](status.md)。
