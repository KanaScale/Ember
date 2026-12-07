# 已撤回：prefill借用图临时存储

Qwen3-32B TP4/C64正确性通过，但最终只少2 MiB/卡，再次访问吞吐低3.03%；不接入生产。结论见[实验记录](../../../docs/experiments/2026-12-06-prefill-graph-memory.md)。

本目录保存最终分配器、CPU测试、单卡验证及首轮驱动文本。完整可运行源码在`experiments/results/prefill-graph-memory-20261206/source-v1/v2/v3.tar.gz`；对应服务器目录同名，`run.py/run_v2.py/run_v3.py`与`transient_audit.py`记录实际执行。复现须使用对应冻结源码与新SAVE，不把这些测试直接加载到当前生产树。

当前生产已恢复到`graph-memory-20261206/source-v1.tar.gz`，此前累计优化全部保留。上述结果仅对应报告中的固定配置。
