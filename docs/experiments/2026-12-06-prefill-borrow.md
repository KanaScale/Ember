# Prefill 通信结果免复制：显存不变，单轮吞吐 +0.39%

在物理核放置、norm 预绑定及此前优化上累计保留 prefill 行投影输出借用。Qwen3-32B 同配置 LOAD 各一次：吞吐 **69.373→69.643 token/s（+0.39%）**，实际显存均为 **24351 MiB/卡**，新增显存节省 **0 MiB**。

## 实现

- `TPCollective.prefill_scope` 在 prefill 提交期间启用已有行投影输出借用，直接消费对称通信 buffer 的归约结果，退出时恢复 decode 策略。默认接入 TP4、BF16、非 decode_fusion 的 fastpath。
- embedding 输出保持独立存储作为残差；行投影结果依次经残差加法/norm、下一列投影或最终采样投影消费，再允许下次 collective 覆盖。同一 worker stream 保证提交顺序，热路径没有新增同步。
- `prefill_row_output` schema 合同版本1声明 storage、动态字节范围、生产者/消费者和内容生命周期，通过原 execution digest 核对 SAVE/LOAD。两种 prefill 入口共用该作用域，decode 图执行保持原策略。

## 同配置 LOAD

假设：减少每层通信结果复制，可减少临时分配、设备搬运和主机提交。模型 Qwen3-32B BF16，TP4、GPU4–7，C64、context4096、chunk128，64×2048→32；两组同240物理KV组、7680 MiB/卡，执行线程同CPU90/112/134/156。基线为 `prefill-host-20261206/source-v2.tar.gz`；候选仅修改3份生产源码。候选 SAVE 只准备和检查；两组 LOAD 均单请求预热→trim→冷批→显存采样→图诊断，h20 单调时钟计时。

| 指标 | 当前主线 | Prefill 免复制 |
| --- | ---: | ---: |
| 输出吞吐（token/s） | 69.373 | **69.643** |
| 整批耗时（s） | 29.522 | **29.407** |
| Prefill RPC 累计（s） | 25.003 | **24.939** |
| Decode RPC 累计（s） | 1.837 | 1.839 |
| 请求后 NVML（MiB/卡） | 24351 | 24351 |
| 进程至 Ready（s） | 19.142 | 19.114 |

两组完整64×32输出和逐调用执行序列一致：131072 prefill token/765 RPC、1984 decode token/125 RPC，前缀命中0、抢占0、接纳等待626。Prefill少64.4ms，整批少114.5ms。本轮整批吞吐未下降，保留实现；减少复制未转化为实际显存下降。

## 验证与证据

- 32项CPU检查通过，覆盖残差保活、借用后覆盖、prefill两入口、异常退出恢复、decode隔离及原模型/资源路径。
- TP4 GPU检查覆盖1/80/192行，每组连续8次覆盖并人为错开rank执行；输出和残差逐位一致。新SAVE、两组LOAD各28图检查及完整输出通过，候选SAVE/LOAD图输出逐位相同，LOAD零capture。
- 冻结源码：`experiments/results/prefill-borrow-20261206/source-v1.tar.gz`，SHA256 `3c919fc6ab4ba55e42dcf26b0bd285cbcf36d78022fada395cc71844f28a6eeb`；86份生产源码逐字节核对，仅 `tp_collective.py`、`execution_plan.py`、`tp_worker.py` 相对上一轮变化。Runtime仍为合格v4，完整hash见`identity.json`。
- 入口：[单轮验证](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_prefill_borrow_validation.py)、[GPU借用检查](../../experiments/prefill_borrow_check.py)、[结果核验](../../experiments/analyze_prefill_borrow.py)。原始证据在同目录`evidence/`的`analysis.json`、`result.json`、各组`summary.json`、归档元数据和日志；服务器为`/home/kanascale/Ember/experiments/runs/prefill-borrow-20261206/`。
- GPU4–7作业已清理，无新增claim；北京时间20:00–22:00预约`r_bd417c97e04d493f94ccb03a94f3e938`保留。

适用说明：每组一次，0.39%不足以证明稳定提速或跨配置无回退；decode多约1.5ms，启动少约28ms，均不计作独立收益。基线prefill最大42.33ms，候选最大165.39ms且有8次超过50ms，本轮未进一步隔离长尾，不宣称尾延迟改善。NVML为请求后采样，不代表瞬时峰值；删除逻辑复制不等于释放等量显存。新资源合同需要新SAVE，fastpath模型身份仍为`dense-decoder-v5-prepared-norm`；其他模型/设备未新增GPU资格。
