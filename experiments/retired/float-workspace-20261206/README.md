# 浮点工作区定容实验（已撤回）

原型将Qwen3长上下文attention浮点scratch从128 MiB缩到10 MiB，并累计更新KV容量节省基准。正确性通过、实际再少118 MiB/卡，但两次模型对照均降低冷批吞吐，当前生产已恢复图池共享单项。

使用`experiments/results/graph-memory-20261206/source-v2.tar.gz`重现；本目录测试以`.py.txt`保留，避免默认测试发现导入当前已移除的接口。结果见[实验记录](../../../docs/experiments/2026-12-06-graph-memory.md)。
