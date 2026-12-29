# Ember 如何限制传递依赖

**包入口、后端接口和请求扩展分别控制三类依赖。** 只访问子模块时，无需加载同包实现。调用算子时，模型无需引用具体后端。处理普通请求时，无需加载可选的语法编译器。

## 包入口不触发实现导入

首版 `93e1468` 的 [ember/__init__.py](../../ember/__init__.py) 明确避免导入 PyTorch。[模型包入口](../../ember/models/__init__.py)只保留说明。检查修改过包入口的三个提交，`93e1468`、`a316e89`、`941c46e` 分别有 2、11、17 个入口文件，均无导入语句和函数调用。

在新进程依次导入当前 17 个包后，额外载入的 Ember 实现模块为 **0**。随后调用 [task_capability](../../ember/models/adapter.py#L147) 查询 Qwen3 MoE 的任务能力，可以得到专家模型类别和适配器入口。受阻断的 PyTorch、Qwen3 MoE 模型和专家实现均无导入尝试。[结果](../../experiments/results/coupling-boundaries-20261225/packages.log)

## 调用方通过接口使用实现

- **Attention 后端。** 第一次接入 FlashInfer 的提交 `f60a739` 已将后端对象作为参数传给模型。[执行层](../../ember/execution/decode.py#L305)在选中对应路径时创建 FlashInfer 对象，[模型层](../../ember/models/dense.py#L118)通过 `run(query, cache)` 调用它。禁止导入 FlashInfer 后，在两层随机小型 Qwen3 上依次运行默认 PyTorch 路径和外部传入的 CPU SDPA 实现，3 个位置共调用外部实现 6 次，96 个 logits 的最大绝对差为 **1.19 × 10⁻⁷**。[结果](../../experiments/results/coupling-boundaries-20261225/attention.log)
- **流式输出。** 引入流式接口的提交 `b9c7c81` 已用队列传递 token。当前[引擎](../../ember/engine/coordinator.py#L806)只向接收方发布 token ID，[HTTP 服务](../../ember/serving/openai.py#L174)负责封装响应。禁止导入服务模块和 `http.server` 后，模拟生成回执，真实流式接口依次返回 `[5]` 和 `[5, 6]`。[结果](../../experiments/results/coupling-boundaries-20261225/stream.log)

## 请求按需组合采样功能

提交 `cb73080` 引入约束生成时就将语法匹配器关联到具体请求。只有携带约束的请求才构造 [Constraint](../../ember/sampling/sampler.py#L150)，由它负责调用 [XGrammar](../../ember/sampling/constraints.py#L73)。禁止导入约束、投机解码、XGrammar 和 jsonschema 等模块后，普通 top-k 请求仍可提交并完成选词。[结果](../../experiments/results/coupling-boundaries-20261225/sampling.log)

[P6 实机记录](2026-12-17-service-stages.md#启用时的功能验证)中，Qwen3-32B TP4 控制端及四个 Worker 的 Ready 快照均未载入 XGrammar。同一引擎随后完成正则、EBNF、JSON 和工具参数生成。[快照及输出](../../experiments/results/service-20261217/service.json) · [检查逻辑](../../experiments/service_stages.py#L277)

**复核范围**　h20，Ember `0d2268b5a0`，隐藏 GPU，每项一个独立 CPU 进程。见[探针](../../experiments/results/coupling-boundaries-20261225/probe.py)和[版本与指纹](../../experiments/results/coupling-boundaries-20261225/identity.txt)。新测试使用小模型或合成输入，仅验证导入边界和接口行为。SDPA 是测试替代实现，未执行 FlashInfer。P6 使用另一次历史实机实验，首次约束请求仍需语法编译。上述结果不衡量端到端启动收益。
