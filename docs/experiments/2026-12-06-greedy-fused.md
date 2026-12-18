# Greedy 融合修复：小批次输出路径提速，单轮模型吞吐恢复

保留词表并行greedy及此前全部累计优化，将GPU局部候选生成、全局候选选择分别融合为一个kernel。Qwen3-32B同配置LOAD各一次：融合版67.015 token/s，相对原greedy提高1.90%、相对完整logits版提高0.94%；实际显存相对完整logits少100 MiB/卡。

## 定位与修复

1. **小批次候选路径确有额外成本。** 原实现依次执行清零、max、分数拷贝、ID偏移/转换及候选选择等Torch操作。TP4输出阶段独立计时中，B1完整logits路径17.47µs，原greedy反而27.07µs；通信节省被小算子开销抵消。本配置125次decode中有57次实际batch≤8，C64并不意味着每步都用B64。
2. **此前整批下降包含不稳定的主干差异。** 对原两版反向顺序各做一次阶段诊断，原greedy吞吐66.525、完整logits版66.039 token/s，greedy高0.74%；decode仍略慢0.31%。两版每rank全部GC停顿都不到2ms。主机线程累计执行22.1–24.2s，个别调用单rank主机时间从约29ms拉长到55ms，同时全组CUDA跨度约55ms，说明主干长尾也参与了整批差异。
3. **融合确定的输出开销。** 新`greedy_kernels`直接产生FP32 `[score,id,0,0]`，另一个kernel从rank候选生成int64 ID。保留有效词表、最低全局ID优先、NaN首索引语义；通信buffer仍4 KiB/卡，CPU沿用原Torch参考实现。输出schema版本2记录融合实现，fastpath身份升级`dense-decoder-v4-fused-vocab-greedy`，已生成新SAVE。

TP4输出阶段微基准包含归约、实际汇集与选取，排除模型主干和LM-head GEMM；表中为各rank最大CUDA时间。每路径仅一个计时窗口，图内100次调用避免Python逐次launch间隔。

| Decode bucket | 完整logits | 原greedy | 融合greedy |
| --- | ---: | ---: | ---: |
| B1 | 17.47µs | 27.07µs | **12.06µs** |
| B64 | 135.98µs | 30.29µs | **13.03µs** |

另行隔离归约kernel：局部候选14.61–15.37→5.07–5.55µs，全局选择4.59–4.65→0.91–1.09µs。

## 同配置 LOAD 验证

假设：融合输出小算子可消除小批次的额外成本，并保留实际显存收益。Qwen3-32B BF16、TP4、GPU4–7、C64、context4096、chunk128、64×2048→32；统一240物理KV组/7680 MiB/卡。融合版SAVE只准备和验证；之后完整logits、原greedy、融合版各一次LOAD，均单请求预热→清缓存→C64冷批→显存采样→完整诊断。

| 指标 | 完整logits | 原greedy | 融合greedy |
| --- | ---: | ---: | ---: |
| 输出吞吐 | 66.394 token/s | 65.767 token/s | **67.015 token/s** |
| 整批耗时 | 30.846s | 31.140s | **30.560s** |
| Prefill RPC累计 | 26.265s | 26.479s | **26.002s** |
| Decode RPC累计 | 1.880s | 1.934s | **1.852s** |
| 请求后NVML/卡 | 24451 MiB | 24353 MiB | **24351 MiB** |
| 进程至Ready | 19.436s | 19.262s | 19.824s |

融合版decode耗时相对原greedy少4.25%、相对完整logits少1.54%。三组prefill均131072 token/765 RPC，decode均1984 token/125 RPC；逐调用执行序列及64×32输出完全一致，前缀命中0、抢占0、接纳等待626，物理KV相同。生产保留融合修复。

25项相关CPU测试通过；GPU覆盖BF16/FP32、真实词表、并列/NaN/无穷值、padding、非连续行与空分片。新SAVE及三个LOAD各28图正确性通过，融合SAVE/LOAD结果逐位一致，LOAD各rank均零capture。独立TP4输出路径三组结果一致。

## 证据

- 冻结源码：`experiments/results/greedy-fused-20261206/source-v1.tar.gz`，SHA256 `695a8fc62676c14130e0cc3e60096a13c62cadf56c2d7831dac1b941b10024a4`；84份生产源码与本地逐字节一致。在此前greedy上仅新增`greedy_kernels.py`、修改`greedy_output.py`和`tp_contract.py`。
- 修复结果：同目录`evidence/`中的`result.json`、`comparison.json`、`kernel.json`、`collective.json`、`commands.json`、各组`summary.json`和归档元数据。阶段诊断位于`experiments/results/greedy-diagnosis-20261206/evidence/`，包含`profile-analysis.json`和四rank记录。
- 入口：[模型验收](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_fused_greedy_validation.py)、[共同计时](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/compare_vocab_greedy_load.py)、[kernel检查](../../experiments/greedy_kernel_check.py)、[TP4输出微基准](../../experiments/greedy_collective_check.py)、[实验专用阶段记录器](../../experiments/greedy_profile.py)。阶段记录器只注入两份诊断副本，生产路径不加载。
- 对照源码与归档沿用[前轮冻结版](2026-12-06-vocab-greedy-matched.md)，Runtime仍为合格v4，完整hash见`identity.json`。CPU首次命令因环境无pytest未执行测试，改用项目现有unittest完成25项检查，初始日志保留。
- 服务器为`/home/kanascale/Ember/experiments/runs/`下同名目录；GPU4–7作业已清理，无新增claim，北京时间20:00–22:00预约`r_bd417c97e04d493f94ccb03a94f3e938`保留。

适用说明：模型各组一次，确认本轮未出现吞吐下降，不能宣称稳定提速或把整批1.90%全部归因于kernel融合；直接归约收益是微秒量级，此前3.92%的整批差异尚未获得唯一根因。主机时间包含Python、原生库及驱动调用，CUDA事件跨度包含等待，未进一步分离驱动回压与主机提交；阶段RPC计时包含CPU/IPC。融合版LOAD启动本轮比完整logits多0.388s，未隔离启动波动，新增融合仅用于输出执行优化，不宣称启动提速。显存为请求后采样，结果限上述配置；新合同需要新SAVE，原图恢复加速研究继续暂停。
