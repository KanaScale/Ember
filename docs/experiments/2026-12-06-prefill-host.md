# Prefill 主机长尾：物理核放置与 norm 预绑定

保留 greedy 融合及此前累计优化，新增 worker 物理核放置和 norm 后端预绑定。同配置三组 LOAD 各一次，累计版吞吐 **65.617→66.750 token/s（+1.73%）**，prefill 累计少 **0.689s（2.58%）**，实际显存不变。

## 定位与实现

1. **rank 间 SMT 争用。** 未绑核诊断中，765 次 prefill 有 42 次在调用开始时至少两个 rank 位于同一物理核的 SMT 线程。Nsight 的一个慢调用中，两 rank 的各 CPU 子阶段一起变慢，108.3ms 对另外两 rank 的 57.6/60.4ms；四 rank CUDA API 数量相同，最长单次 API 约 0.051ms。固定到 GPU 本地 NUMA 的四个不同物理核后，诊断组 P99 71.03→38.63ms、超过 50ms 的调用 34→0，吞吐 61.833→66.857 token/s。
2. **重复 norm 分派。** cProfile 中每个 prefill 重复查询后端 257 次。`PreparedNorm` 在准备阶段绑定已有 norm kernel、PDL 和设备能力，执行时直接调用同一个后端；没有更换数学运算。`norm_dispatch` 合同记录选择、源码 hash 和 worker 生命周期，纳入原 execution digest；fastpath 身份升级为 `dense-decoder-v5-prepared-norm`。
3. **放置进入原 Ready 协议。** coordinator 按调用方 cpuset 和 GPU NUMA 拓扑选择不同物理核，在 `commit_ready` 时绑定 worker 执行线程。本机为 CPU90/112/134/156；加载、JIT、图物化在此之前完成。`worker_cpu_affinity=True` 默认启用，`--no-worker-cpu-affinity` 可保持原 mask；物理 CPU 编号按 LOAD 所在主机重算，不进入 GPU 归档身份。

## 同配置 LOAD

假设：避免 rank 争用和重复 norm 分派可减少主机提交开销。Qwen3-32B BF16、TP4、GPU4–7、C64、context4096、chunk128，64×2048→32；同 240 物理 KV 组、7680 MiB/卡。基线为保留的 greedy 融合版，依次仅加入 CPU 放置、再加入 norm 预绑定。统一单请求预热→trim→冷批→显存→诊断；全部计时在 h20 服务器采集。

| 指标 | greedy 融合基线 | 仅物理核放置 | 累计版 |
| --- | ---: | ---: | ---: |
| 输出吞吐（token/s） | 65.617 | 64.968 | **66.750** |
| 整批耗时（s） | 31.212 | 31.523 | **30.682** |
| Prefill RPC 累计（s） | 26.742 | 26.888 | **26.054** |
| Decode RPC 累计（s） | 1.838 | 1.898 | 1.897 |
| 同形状 prefill P99（ms） | 65.67 | 57.43 | **36.72** |
| 同形状 prefill 最大值（ms） | 244.30 | 69.76 | **40.48** |
| 全部 prefill P99（ms） | 63.07 | 54.21 | 61.75 |
| 请求后 NVML（MiB/卡） | 24351 | 24351 | 24351 |
| 进程至 Ready（s） | 18.916 | 20.393 | 19.743 |

同形状统计为各组相同的 590 次 `192 token / 2 chunk / 0 sample`；整体为 765 次 prefill。三组执行序列、131072 prefill token、1984 decode token/125 RPC、全部 64×32 输出完全相同，零前缀命中和抢占。仅绑核正式组吞吐低 0.99%；在同样绑核基础上加入 norm 预绑定，prefill 少 0.834s、吞吐提高 2.74%，decode 几乎相同。保留累计实现。

对累计版 80 token 批次的成簇长尾另做一次主机/CUDA 诊断：765 次 prefill 均低于 50ms，整体 P99 37.74ms、最大 42.67ms；110 次 80 token 调用中位数 25.30ms、最大 35.24ms。各 rank 始终位于指定 CPU，输出通过。正式吞吐取上表三组对照，诊断数据单独归档。

## 验证与证据

- CPU：43 项，42 通过、1 跳过。GPU norm 的 4 种形状检查输出及残差逐位相同；新 SAVE、三组 LOAD 各 28 图检查和完整生成通过，LOAD 零 capture。
- 冻结源码：`experiments/results/prefill-host-20261206/source-v2.tar.gz`，SHA256 `15f7fe57e75f46cc144a0a5ae65d441908eeef327a97e9100d17a577a61bfa91`；86 份生产源码逐字节核对。相对上一轮修改 7 份生产源码，新增 `worker_affinity.py` 与 `models/prepared_norm.py`。Runtime 仍为原合格 v4。
- 入口：[模型验证](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_prefill_host_validation.py)、[CPU 放置诊断](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_prefill_cpu_probe.py)、[Nsight 插桩](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/prefill_host_trace.py)、[统计分析](../../experiments/analyze_prefill_host.py)。插桩仅进入实验副本，生产不加载。
- 本地原始证据：同目录 `evidence/` 的 `comparison.json`、`tail-analysis.json`、各组 `summary.json`、`identity.json`、归档元数据、CPU 日志及拓扑。服务器同名目录 `/home/kanascale/Ember/experiments/runs/prefill-host-20261206/` 另保留 `trace.nsys-rep`、`trace.sqlite` 和各 rank cProfile。
- GPU4–7 作业已清理，无新增 claim；北京时间 20:00–22:00 预约 `r_bd417c97e04d493f94ccb03a94f3e938` 保留。

适用说明：各组一次，仅代表该配置趋势。绑核限制当前线程的运行位置，不独占物理核；它在诊断组减少了长尾，但正式组未获得独立吞吐收益。累计版正式组的 80 token 批次出现 22 次超过 50ms 的调用，补充诊断未复现，剩余波动未获得唯一根因；不能用 192 token 子集或后一次诊断宣称整体长尾消失。累计版相对基线 decode 多 0.059s、启动多 0.827s，未取得这两项提速结论。prepared norm 使用当前安装库的底层入口，合同改变需新 SAVE；其他模型/设备尚未新增 GPU 资格。首次 CPU 验证的测试 mock 恢复整个模块表，导致 Torch 重复注册；改为只恢复三个被替换模块后通过，失败日志保留。
