# 新版 Foundry Graph 切换策略验证

## 问题与边界

旧版 Ember [同一 batch 序列诊断](2026-11-28-h20-ember-http-streaming.md)定位到 LOAD 的 bucket 切换调用约 3.4–4.2 ms。本轮先检查上游 `8ebf121eb0a6503da0d672eb34ba6b295bf3f7a1` 的实现：默认 LOAD 为成员各自建立 executable，显式 `FOUNDRY_ENABLE_EXEC_SHARE=1` 才在切换时改写共享 executable。优先验证现有机制，不先写自己的缓存或切换策略。

**合成实验通过：默认 LOAD 无明显的额外切换调用成本，共享 executable 有切换代价。** 不能把小图数值直接与旧版整模型的毫秒数相除，也不能据此宣称 Ember 服务已加速。

## 合成实验

脚本 [`foundry_graph_switch_probe.py`](../../experiments/foundry_graph_switch_probe.py)使用 H20 GPU 4、Torch 2.14.1、隔离的 Foundry 8ebf121。两张图分别处理 16,384 / 32,768 个 FP32 元素，包含一次 copy 和 128 次 add，共 129 个节点；SAVE 日志确认 1 个 topology group、1 个模板和 1 个成员。

独立进程按 native → SAVE → LOAD 默认 → LOAD shared 执行。每臂七轮固定序列 `1,1,2,2,1,1,2,2`；第一轮只热身，测量段各 24 次切换和 24 次重复。每轮改变输入值，并对每次输出的全部元素检查预期值，保存输出 hash；四臂 56 次检查全部通过。

服务器同机分别记录 `replay()` 调用时间，以及调用开始至 `cuda.synchronize()` 返回的时间。输入修改、同步和输出验证在各次测量之外。后者含主机提交和同步开销，**不是纯 GPU kernel 时间**；这也不是异步 serving 吞吐。

| 模式 | 重复调用 μs | 切换调用 μs | 重复至同步完成 μs | 切换至同步完成 μs |
| --- | ---: | ---: | ---: | ---: |
| Native | 3.45 | 3.54 | 167.67 | 167.53 |
| SAVE | 3.52 | 3.48 | 167.60 | 167.45 |
| LOAD 默认 | 4.70 | 4.75 | 168.85 | 168.78 |
| LOAD shared | 5.22 | 179.14 | 183.38 | 378.28 |

表中为步级中位数，仅一轮进程顺序，不提供置信区间。默认 LOAD 日志显示为成员实例化 1 个 exec；shared 日志显示实例化 0 个成员 exec，使用真实 `cuGraphExecUpdate` 并按 DAG 细化分组。因此这是实际路径对照，不只是环境变量标签。

没有测显存收益，没有扫描更多 bucket 或节点规模。默认路径已有正确性和切换开销证据，停止在合成负载上扩大参数扫描，转入现有 Ember 模型的独立进程功能验收。

完整结果与日志：[graph-switch](../../experiments/results/h20-2026-11-29-graph-switch/)。GPU claim `c_c14aa6ae2d564a83a901f3c0d2d7e7cb`，北京时间 **18:58:01–18:58:29**；四进程结束且监测为空后释放。
