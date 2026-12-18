# P36–P38 滑窗物理映射与混合状态

2026-12-17 · CPU 验证。**同一批请求的滑窗方案模拟 KV 映射峰值减少 672 MiB/卡。Qwen3.5 真实单层与受控四层文本骨干都通过数值对照。** [建设计划](../strategy/2026-12-17-architecture-gaps.md) · [接口](../team/interfaces.md#滑窗回收与递归状态)

## P36 保持调度和窗口语义

用 [P21](2026-12-17-precision-plan.md) 的 Qwen3-32B TP4、FP8 W8A8、FP8 KV、32 全局层与 32 滑窗层交替、窗长 1024、设备预算 32008 MiB/卡。用已记录的 133 条输入和输出驱动两种调度，C64，离线关闭到达时限。两组都使用同一窗口，只改变过期局部层物理页的保留策略。

| CPU 回放 | 全量留页 | 分组回收 |
| --- | ---: | ---: |
| 全局组峰值 MiB/卡 | 4112 | 4112 |
| 局部组峰值 MiB/卡 | 4112 | 3440 |
| 合计映射峰值 MiB/卡 | 8224 | 7552 |
| 命中 token / 抢占 | 1118 / 0 | 1118 / 0 |

初版误回收常用短前缀，增加 81 个预填充 token。保留最近命中和新建分支的首页所在组，仍允许整组驱逐。最终回收 240 次、重新激活 185 次，计入共享只读零页。两组均 2178 轮、261 个预填充分块、131099 个解码位置，调度轨迹哈希一致，各检查 29574894 次页访问。另用真实 Qwen3 注意力算子和受控权重核对回收前后输出。

## P37–P38 状态恢复

| 检查 | 条件 | CPU FP32 结果 |
| --- | --- | --- |
| P37 第 0 层 Gated DeltaNet | Qwen3.5-0.8B 的 9 个真实张量，固定输入 13 token。整段、2+6+4+1 和逐 token 分别对照 Transformers 整段计算 | 最大绝对误差为输出 8.94e-8、递归矩阵 1.79e-7、卷积历史 9.54e-7 |
| P38 混合文本骨干 | 受控小检查点，3 层线性与 1 层全注意力。两条分支从同一 5 token 前缀恢复，各生成 4 token，参考端每步从头计算 | 1024 个 logits 最大绝对误差 2.22e-7，贪心一致，命中 10 token，3 次写时复制 |

h20，基于 `7d4aca8` 加当前工作区，Torch 2.14.1+cu130、Transformers 5.24.1，仅对照程序导入 Transformers。真实权重取自 [Qwen 官方分片](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/model.safetensors-00001-of-00001.safetensors) 对应版本 `2fc06364715b967f1860aea9cf38778875588b17`，经公开镜像按文件头读取所需区间。张量集摘要见 `p37-reference.json`。两端 `experiments/results/window-state-20261217` 保存三份 JSON。h20 的 `experiments/runs/service-20261217` 保存选读权重和 CPU 日志。459 项测试和 142 个子测试通过，Node.js 客户端另在 Windows 补验。

复核入口为[回放](../../experiments/window_replay.py)、[单层](../../experiments/recurrent_reference.py)、[混合骨干](../../experiments/hybrid_reference.py)。在 h20 的项目根目录用上述 CPU 环境运行。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4
python -B -m experiments.window_replay experiments/runs/precision-20261216/fp8-p21b-bench
python -B -m experiments.recurrent_reference /data/nvme2/kanascale/models/Qwen3.5-0.8B experiments/runs/service-20261217/q35.layer.safetensors
python -B -m experiments.hybrid_reference
```

下一步用 [GPU 验证入口](../../experiments/feature_validation.py) 的 `fp8 p21reclaim` 新 SAVE 与 `fp8 p21b` 对照。先核对累计优化、归档身份和逐 token 输出，再同卡同预算新进程 LOAD，比较启动、实际映射、整卡请求峰值、固定预热及计时窗口下的 C64 稳态输出 token/s、有效并发和抢占。P38 继续接完整文本权重与 Worker 图路径。

范围与限制：h20 无空闲 GPU。本轮 P36 为映射模拟，CUDA VMM、图恢复、实际显存、启动和吞吐均待验收。P37 为同步调度和资源契约验证。整分片传输停滞，已终止并保留已读数据，未完成全文件哈希核验。P38 仅验证小型受控文本骨干，尚未验证 0.8B 整模型、分布式服务或跨进程图加载。P34 继续暂停。
