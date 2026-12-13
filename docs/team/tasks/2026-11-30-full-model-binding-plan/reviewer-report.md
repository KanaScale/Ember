# 全模型共享模板路线 / 独立审查

- 状态：完成；建议接受本轮路线梳理，两项非阻断的验收文字建议已由主 Agent 落实并经复核。
- 结论：方案覆盖了模板生产、当前资源、函数变体、通信注册、非 kernel 状态、全组生命周期和独立观测，没有把六类绑定或一次遍历优化当成全模型闭环。S2 最小证明、S3 全目标 rank/shape、S4 净收益的区分合理；GPU 暂停与本轮只做规划的边界清楚。
- 版本：本地 `feature/cross-rank-graph-template`，HEAD `7d20f76c7e342db1acba2304c2a3660bff3409ce`，含已有 dirty 与未跟踪实现。先读任务和实际源码，再对照专家结论。审查过程中主 Agent 补充的资源代次、子图映射、构建/执行覆盖细化已纳入判断。
- 改动：只新增本报告；未改生产代码、测试、plan 或 canonical 文档。
- 验证：独立阅读源码和历史 checkpoint；未执行测试、模型、SSH、GPU 或远端原始取证。
- 契约影响：不批准新的实现 ABI；下述建议由主 Agent 纳入未来任务验收。
- 资源清理：无作业、预约或临时实验资源。

## 独立重建的关键证据链

| 方案结论 | 直接核对的源码 | 审查结果及限制 |
| --- | --- | --- |
| 生产链依赖所有 rank 旧图，不能只审计 LOAD | [direct_template.py](../../../../ember/research/direct_template.py) `create()`：要求四 rank 图集合、逐 rank 读 `.cugraph`，复制非 graph 辅助文件 | 确认。W1 和 S2/S3 将生产、派生材料和加载一起审计，足以排除仅改文件后缀的表面免 capture |
| 六类替换不能代表全绑定 | [gemm_binding.py](../../../../ember/research/gemm_binding.py) `replace_arguments()`；[bind_model_gemm_calls.py](../../../../experiments/bind_model_gemm_calls.py) `prepare()` | 确认：基于旧 `.erb` 改参数；函数身份、输出及未覆盖参数仍需独立来源。方案没有宣称已实现 |
| 当前有 lowering capture，零 full-model 数不是观测结果 | [bind_model_gemm_calls.py](../../../../experiments/bind_model_gemm_calls.py) 第 64–90、111–113 行 | 确认：每 shape 将已覆盖调用放入新 CUDA Graph；统计中的两个零为常量。第 5 节要求范围计数与独立访问/capture 观测，避免循环自证 |
| 当前通信是恢复 capture 副作用 | [foundry_tp4_pull_probe.py](../../../../experiments/foundry_tp4_pull_probe.py) `tp4_scope()` 的 LOAD 分支，第 140–173 行 | 确认：读取 observation、校验旧 workspace、恢复 saved calls 并检查表项。W5 把输入列表改为公共配方与当前资源解析，且保留原生 IPC/VMM 注册责任 |
| 一次遍历受限，不能直接代表全 DAG 语义 | [gemm_resource_view.cpp](../../../../experiments/gemm_resource_view.cpp) `ordered_nodes()`、`kernel_record()` | 确认：唯一 ready 节点、仅 kernel/memset 与首个 event-record；边数据已查询但未作语义匹配，执行属性只提取 cluster。方案要求 call provenance 与子图/跨调用依赖映射，而非猜枚举顺序 |
| 现有模型 gate 不证明独立性或所有 shape 实际执行 | [run_gemm_binding_model.py](../../../../experiments/run_gemm_binding_model.py) 第 47–58 行 | 确认：比较完整 arm/shape 和 recipe 节点计数，但不观测文件旁路。S3 已分离 64 shape 构建覆盖与 serving 执行覆盖，并要求补齐缺项 |
| 生命周期须比地址和 PID 更强 | [bind_model_gemm_calls.py](../../../../experiments/bind_model_gemm_calls.py) 第 13、28–36、106 行；[gemm_calls.py](../../../../ember/bindings/gemm_calls.py) `resolve_views()` | 确认：资源 generation 为 PID，局部捕获对象以 `_owners` 保活。方案已承认限制并要求真实资源代次、view/storage 关系及 teardown |

历史六类完整模型输出和 15 秒绑定结果只核对了 [checkpoint](../../../experiments/2026-11-30-operator-binding-checkpoint.md)，未获得服务器原始 summary；没有把它当成本轮新验证。远端 overlay、driver、构建与当前工作区是否完全对应仍未知，S0/S2 的版本冻结保留了这一缺口。

## 已处理的非阻断建议

1. **[P3，已处理] 将未知字段门槛写成数量，排除误读。** `plan.md` W3 已改为“未解释字段数量为零”，与未知类型拒绝相配合；具体 provider 任务不能把清零未知参数当作完成。
2. **[P3，已处理] 把同进程资源代次变化落实成验收用例或明确限制。** S3 已增加：支持同进程重建/重绑时测试新 generation、旧绑定拒绝和资源回收；否则入口拒绝并记录兼容边界，不以 PID 作为重建代次证明。建议未来 CPU 负例覆盖地址复用；无需为本轮规划启动测试。

## 替代解释与计划复评

- 删除 `.cugraph` 或 `materialized=0` 可解释为归档格式转换，不证明消除源 capture。方案已要求候选生产的 lineage 和访问隔离，排除了这条替代解释。
- 完整输出一致可发生在仍使用旧参数的路径，故必须同时满足来源证明和正确性；方案已分开要求。
- 将所有模型调用换成一个 lowering capture 可能减少上层 forward 依赖，却没有减少记录/准备成本。方案已禁止仅改名，并要求范围、节点与时间记录；未来实现仍需明确局部 capture 的实际边界后才能判 M1/M2。
- 四 rank 都减少工作并不必然缩短关键路径。S4 用同机并行墙钟，计入准备/编译/lowering/注册并区分离线生产，符合已有负结果的教训。0.5 s / 15% 是既有投入门槛，方案没有把阶段改善当成端到端收益。
- 未发现必须为本目标重建完整 TP 引擎或升级依赖的证据；保留合格基线、优先解决资源来源而非扩展容易算子，是合理下一步。

建议继续：主 Agent 完成文档链接核验后交付 S0–S4 路线；下一实施任务先明确高风险 provider 契约和观测规则。无剩余阻断发现。此次接受仅针对规划质量，不表示任何新 CPU/GPU 实现已验收。最终验收由主 Agent 决定。
