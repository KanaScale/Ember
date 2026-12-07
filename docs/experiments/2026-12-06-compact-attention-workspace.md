# Attention 整数工作区按需定容

假设：七个decode bucket各自8 MiB的默认整数工作区远大于实际计划状态；在现有workspace共享、自动KV和fastpath基础上，按后端查询结果定容，可减少实际常驻显存。各bucket继续独占，初始化一次绑定，执行热路径不增加尺寸查询或校验。

实现：合格Qwen3形状与既有五文件后端hash匹配后，在首次plan前调用`workspace_size`，用`reset_workspace_buffer`绑定精确uint8 storage；float共享与KV预算保持不变。实际storage大小沿用ExecutionResources进入归档digest与图租约，需新SAVE。审计的非tensor-core CUDA Graph路径以occupancy、head形状和batch决定padded_batch_size，与实时KV长度无关；查询使用配置的最大context。

实验：Qwen3-32B BF16 TP4，H20 GPU4–7；batch/context64、page16、chunk128、KV257页、C16、25输入/32输出。arena沿用默认关闭。旧源码与新源码各一次SAVE/LOAD，变量仅上述定容；先全bucket/eager、teacher/chunk、跨组与SAVE/LOAD输出检查，再单次吞吐。启动分别计API构造与同机进程→ready，均用h20单调时钟；显存用同边界NVML/Torch/schema账目。运行目录`experiments/runs/compact-workspace-20261206/`。

## 结果与决定

**取得可归因的常驻显存收益：每卡实际少60 MiB，四卡合计240 MiB。合格Qwen3配置自动启用定容，保持统一执行路径。**

| LOAD指标 | 原优化 | 叠加整数工作区定容 |
| --- | ---: | ---: |
| 每卡NVML显存 / MiB | 17239 | 17179 |
| 七个整数工作区总量 / B | 58720256 | 32137 |
| Torch allocated / B | 17093392896 | 17034704896 |
| Torch reserved / MiB | 16486 | 16426 |
| C16输出吞吐 / token·s⁻¹ | 1059.870 | 1156.096 |
| API构造→ready / s | 19.028897 | 18.678828 |
| 进程→ready / s | 19.086001 | 18.736364 |

- 归因：每bucket精确需求4591 B，7份共31.384 KiB；真实资源减少58,688,119 B，Torch allocated减少58,688,000 B（55.969 MiB），reserved/device used减少60 MiB。权重、KV、通信、输入与共享float workspace账目完全相同；KV仍257页。原分配器块粒度解释资源净减与reserved差额。
- 正确性：78项CPU通过；两组各一次新SAVE/LOAD，四rank七bucket图/eager、污染复查、跨组teacher/chunk logits与16条完整生成一致；LOAD四rank均零capture。无性能重测。
- 决定：保留定容为匹配资格配置的默认行为，无新优化开关。arena继续默认关闭；既有workspace/自动KV/fastpath保留。后端查询提供需求，schema提供实际storage账目、图租约与恢复兼容性，收益来自消除固定大额预留。
- 来源：相对`schema-cumulative-20261206/source`仅改变生产文件`execution_plan.py`和`workspace_plan.py`。新源包SHA `3692057f0ea827bbf979f4230e4005765ba075a33189414993257afe405df33e`；Torch2.14.1+cu130、原FlashInfer五文件资格与Runtime v4不变，完整逐文件身份在`identity.json`。
- 证据：h20 `/home/kanascale/Ember/experiments/runs/compact-workspace-20261206/`；本地 `experiments/results/compact-workspace-20261206/`。原始summary、合同、命令与日志已取回，证据包SHA `e174a46626e5f28afd120f1a1c99dae4fadc944f941c98ab94539f2eee69c825`。GPU4–7无残留进程、无本任务claim；预约`r_196bc402728349f6b0b208a1b6f60459`（2026-12-06北京时间10:00–13:00）保留。

适用范围：仅已审计后端与受控Qwen3非fused形状；其他配置保持原分配策略，累计arena组合未新增GPU资格。单次观察到吞吐+9.079%、启动减少0.350s，但本轮旧版吞吐低于上一轮同配置1140.389，未隔离运行波动，不能把这些时间变化归因于定容或视为稳定提速；本轮确认的收益是显存。启动为有缓存的LOAD，不含首次SAVE准备。需要新归档，旧尺寸合同与新配置不兼容；没有新增运行中物理KV扩容。
