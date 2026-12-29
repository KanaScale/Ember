# 共享规则的导入路径与控制端依赖

**同一对函数、同一份 Qwen3-32B TP4 配置，只改变导入来源。** 通过通信和模型实现模块取这两个函数，两个路径共同带入 786 个 `torch` 模块名。Ember 把规则独立出来，规划端可以在完全不导入 PyTorch 的情况下得到相同结果。

## 为什么规划端会用到这两条规则

- 四卡如何做归约？[通信规划](../../ember/execution/planning.py#L50)通过 [ExecutionCapabilities](../../ember/execution/capabilities.py#L18) 取得 `reduction_backend(4)` 的结果 `multimem`。[通信实现](../../ember/distributed/collective.py#L7)也引用同一函数，本身还依赖 PyTorch 分布式通信和对称内存。
- KV 头如何划分？[自动选择注意力后端时](../../ember/execution/planning.py#L204)，规划端用 [head_partition](../../ember/weights/projection.py#L4) 检查布局。64 个查询头、8 个 KV 头、TP4 时，rank 0 负责从第 0 个起的 2 个 KV 头。[模型实现](../../ember/models/dense_tp.py#L16)复用同一函数，本身还依赖 PyTorch 和解码器。

两条规则分别由轻量模块 `execution.capabilities` 和 `weights.projection` 提供。执行端依赖规则，规划端也依赖规则，规划端无需反向依赖执行端。两条规则的自然调用时机不同，自动选择注意力后端的分片检查发生在 SAVE。

## 导入对照

h20，Ember `0d2268b5a0`，Python 3.12.16，隐藏 GPU。每种组合各用一个新 CPU 进程，读同一份模型配置后记录基线。依次导入并调用两条规则，统计 `sys.modules` 相对基线新增的非空名称。各组均通过对象身份检查，返回值相同。

- **两条都经实现模块**　新增 1,163 个模块名，其中 790 个属于 `torch`。
- **仅通信规则经实现模块**　新增 1,157 个，其中 790 个属于 `torch`。
- **仅分片规则经实现模块**　新增 1,157 个，其中 786 个属于 `torch`。
- **两条都经轻量模块**　新增 21 个，其中 0 个属于 `torch`。

两组单路径清单的并集等于双路径清单，交集包含 786 个 `torch` 模块名。经实现模块取函数是人为构造的对照。直接从轻量模块取函数对应 Ember 的依赖方向。

## 禁止导入后，调度器能否工作

独立进程在导入协调器前拦截 PyTorch、Triton、FlashInfer、具体模型、通信和 LoRA 内核等 12 个入口。控制端成功生成 TP4 计划。先后提交 `(1, 2, 3)` 和 `(1, 2, 3, 8)`，模拟首个请求的采样结果。调度器复用 3 个前缀 token，发出 `PageCopy(source=1, destination=2, tokens=3)`，第二个请求从位置 3 继续。再用合成适配器元数据核验 LoRA 布局。全程对受限入口的导入尝试为 **0**。

[探针](../../experiments/results/loose-coupling-20261225/probe.py) · [原始结果](../../experiments/results/loose-coupling-20261225/results.jsonl) · [版本与哈希](../../experiments/results/loose-coupling-20261225/identity.txt) · [通信路径](../../experiments/results/loose-coupling-20261225/comm.txt) · [模型路径](../../experiments/results/loose-coupling-20261225/model.txt) · [双路径](../../experiments/results/loose-coupling-20261225/both.txt) · [轻量路径](../../experiments/results/loose-coupling-20261225/shared.txt)

计数包含子模块，同一进程中每个名称只计一次。对照只测两个函数的导入范围，无法换算为端到端启动收益。阻断测试只运行 CPU 控制逻辑，未执行 GPU 页复制或完整 SAVE / LOAD。真实多 LoRA 部署的结果另见[图重放验证](2026-12-17-lora-graph.md)。
