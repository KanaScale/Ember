# SGLang 与 Ember 的 decode 算子对照

2026-12-08：**最高优先级调整为 Tensor Core decode attention，其次是 Q/K norm、RoPE、KV 写入融合。GEMM 虽是最大热点，但两边实际内核与耗时基本相同，不能解释当前差距。** 本轮完成诊断，没有改生产实现。

## 配置与稳定周期

沿用原三组实验的 Qwen3-32B BF16、H20 GPU4–7、TP4、page16、context4096、原 fixture；短请求 C1/128→128，热前缀 C16/2048→64、完整重复一波后测量。SGLang 使用原冻结 `b8eab207` 源码及原环境，FlashInfer attention、full decode graph、torch symmetric memory；原 `disable-custom-all-reduce` 和 `enforce-disable-flashinfer-allreduce-fusion` 保持。对照的是原生 SGLang，启动时 capture；Ember 数据来自前一轮合格 LOAD，源码 `7d187b7`、同一归档与累计优化。

SGLang 每场景各一次未插桩基线、CUDA event 诊断和 Nsight 短窗口。正常计时在 h20 同机采集，event 包住实际 `CUDAGraph.replay`，结束波次后读取，无逐步新增同步。稳定区间与 Ember 一致，输入位置为 prompt+8 至 prompt+output−10；短请求111步，SG C16满batch47步，Ember45步。

| 正常 CUDA event，rank0，ms/步 | 短请求 Ember | 短请求 SGLang | C16 Ember | C16 SGLang |
|---|---:|---:|---:|---:|
| 图执行 | 8.859 | 8.251 | 12.067 | 10.028 |
| 周期中其余部分 | 0.367 | 0.041 | 0.419 | 0.043 |
| 稳定周期 | **9.226** | **8.291** | **12.486** | **10.071** |

图内分别差约0.608/2.039ms，图外差约0.327/0.375ms。SGLang 的采样在图外，Nsight 中 argmax 两个 kernel 合计约0.0027/0.0042ms；图外全部 kernel 合计约0.026/0.028ms，已由周期口径覆盖。Ember greedy 在图内，采样边界差异不足以解释上述差距。

| 未插桩基线/诊断检查 | 短请求 | 热前缀C16 |
|---|---:|---:|
| SG未插桩/诊断吞吐 token/s | 113.356 / 113.176 | 1188.855 / 1188.305 |
| SG未插桩/诊断稳定HTTP间隔 ms | 8.289 / 8.291 | 10.063 / 10.070 |
| Ember前轮未插桩吞吐 token/s | 106.728 | 1171.131 |
| SG / Ember未插桩平均TTFT ms | 76.933 / 26.157 | 208.965 / 70.291 |

本轮整批吞吐差异比稳定decode差异小，原因是 Ember 的首token优势抵消了部分后续decode成本；两个指标应分别解释。

## GPU 算子差距

两边都用 Nsight CUDA Graph node trace，采集稳定段16步，各卡剔除起点前两图和末图，保留12–13图；共用同一分类脚本重新统计原 Ember 轨迹。下表为rank0、每图累计设备活动耗时，单位ms。

| 类别 | 短请求 Ember | 短请求 SGLang | C16 Ember | C16 SGLang |
|---|---:|---:|---:|---:|
| GEMM及split-K归并 | 5.533 | 5.525 | 5.923 | 5.964 |
| attention及merge | **0.872** | **0.661** | **3.104** | **1.557** |
| Q/K norm＋RoPE＋KV写入 | **0.534** | **0.329** | **0.601** | **0.327** |
| residual/final norm | 0.320 | 0.332 | 0.407 | 0.409 |
| TP collective，含词表gather | 1.204 | 1.067 | 1.138 | 1.404 |
| 图内设备memcpy，单独列出 | 0.001 | 0.254 | 0.145 | 0.277 |

**Attention 是 C16 最大的明确差距。** Ember 命中 `BatchDecodeWithPagedKVCacheKernel`，SGLang 命中 `BatchPrefillWithPagedKVCacheKernel`，两边都有 `PersistentVariableLengthMergeStatesKernel`。后者虽名为prefill，实际在执行单token查询的 Tensor Core decode。Qwen3-32B 每rank为16个Q head、2个KV head，GQA组大小8；SGLang 对BF16/GQA≥4选择 Tensor Core，Ember 的 wrapper 没传 `use_tensor_cores`，沿用默认False。C16四rank的attention均值范围分别为3.081–3.104ms与1.544–1.557ms，差距跨rank一致。主attention kernel约2.881→1.369ms，merge约0.223→0.188ms，主要差额在主体计算。

还核对了 `disable_split_kv=True`：Ember 确实传入，但当前 FlashInfer 的非Tensor Core分支不把它传给底层planner。因此不能把本次慢直接归因于“Ember禁用了split-KV”；升级Tensor Core路径时需重新明确split与图恢复合同。

**Q/K与KV准备存在具体融合机会。** 每层 Ember 为两个norm、一个RoPE、两个KV `index_copy_`，对应每图128＋64＋128个kernel；SGLang 为一个 `fused_qknorm_half_warp`、一个 `fused_rope_kernel`、一个 `store_kvcache_kernel`，对应64＋64＋64。当前SG并未命中“norm＋RoPE＋KV全融合”。两边已有128次 residual add-RMSNorm及64次SiLU×gate融合；进一步工作应集中于尚未融合的准备链。KV写入本身约0.224→0.089ms（短）和0.316→0.080ms（C16），是这部分差距的主要来源。

**GEMM 不解释相对落后。** 四类层内 `nvjet_sm90_tst_*` 内核、每类64次、192次split-K归并，以及一次词表投影，在两边逐项对应；B1/B16分别采用相同x8/x16内核。C16四rank合计GEMM均值约5.923/5.938ms，差约0.3%。GEMM仍有绝对优化价值，但当前没有“SGLang小M GEMM明显更快”的证据。

**通信暂不列为第一优先级。** 短请求 Ember 为one-shot，SG为multimem；C16两边都为multimem，每图129次all-reduce。SG还存在258次图内D2D memcpy，Ember短请求/C16分别为1/131次。SG rank0 collective在C16更慢，其他rank则约0.87–1.16ms，说明kernel区间也受rank到达时刻影响。只比较通信kernel，忽略周边复制和等待，不能推出整条通信路径的优劣。本轮两边均未启用FlashInfer all-reduce融合。

包含memcpy后的图活动并集为短请求8.445/8.089ms、C16 11.654/10.016ms；图首尾内未被kernel或memcpy覆盖的区间仅约0.149/0.106ms及0.188/0.148ms。上一份kernel分析的“图内空隙”仅扣除了kernel，应理解为还包含memcpy，不能全部算成GPU空闲。

## 下一步优先级

1. **将适合GQA的 Tensor Core decode attention 纳入现有持久化主线。** 优先一个C16配置，先保持KV布局与其余优化一致；在SAVE选择后端、规划workspace与plan形状，持久化图和必要元数据，LOAD恢复并绑定，运行期更新动态页表。重点检查动态长度、split策略和workspace地址能否与恢复图一致。对齐SG的attention耗时意味着约1.5ms/步的优化空间；按其余成本不变估算，C16周期约12.49→10.94ms，对应约14%的稳定decode吞吐空间。
2. **融合decode的Q/K norm、RoPE、KV写入。** 复用已有prefill融合设计和原decode执行入口，保持BF16舍入与KV写入语义，在SAVE形成新图；这条准备链当前差约0.20–0.27ms/步，短单请求更值得关注。
3. **随后精简图外页表准备和主机slot传输。** 当前周期外部尚差约0.33–0.38ms，且前轮发现C16发布延迟约4.8ms；目标是降低可见延迟并释放调度余量。GEMM算法搜索、更深流水和通信融合后置，待前两项缩短GPU时间后重新测量剩余瓶颈。

## 验证与证据

- 两场景各一次基线、event、Nsight，六组全部逐token对照原SG输出通过。未重做Ember SAVE/LOAD；比较复用前轮原始轨迹。第一次诊断因启动cwd优先导入原源码而未采集事件，修正后重跑该诊断；两次阶段切换因scheduler尚显示刚退出的进程而暂停，刷新后续跑，已完成组未重复。失败日志保留。
- 原SG共5800份源码/二进制等身份、模型config/index、原Foundry及Ember Runtime均与原三组实验identity一致，原wheel的26项RECORD验证通过。5471份SG Python源码中仅隔离副本的full graph backend加了诊断hook，原源码未改。GPU4–7使用已有预约 `r_80faa11f55724f128fbf32aa0126ee02`（北京时间10:00–12:00）；任务进程已清空，无新claim，reserve保留。
- [诊断hook](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/sglang_decode_probe.py)、[运行脚本](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_sglang_decode_probe.py)、[event分析](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/analyze_sglang_decode_probe.py)、[统一kernel分类](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/compare_decode_kernels.py)。本地[正常event结果](../../experiments/results/sglang-decode-20261208/event-analysis.json)、[四rank算子对照](../../experiments/results/sglang-decode-20261208/kernel-comparison.json)、[源码证据](../../experiments/results/sglang-decode-20261208/source-evidence.json)、[身份核验](../../experiments/results/sglang-decode-20261208/final-identity.json)、[GPU清理](../../experiments/results/sglang-decode-20261208/scheduler-after.json)。
- 服务器原始数据：`/home/kanascale/Ember/experiments/runs/sglang-decode-20261208`，沿符号链接落data盘，保留两份 `.nsys-rep`/SQLite。轻量证据包SHA256 `864484394c518228521435d46d9c13aa08c7e561a377b0387405c507f689e1ab`。Ember原始数据见[前轮报告](2026-12-08-decode-timeline.md)。

适用说明：固定模型与配置的单次诊断，SG与Ember轨迹分时采集；Nsight启停显著扰动端到端时间，其kernel累计允许重叠，通信包含等待，不能与正常event差额严格逐项相加。Tensor Core、planner、KV布局的单项贡献尚未消融，14%是对齐已有算子差距的条件估算，不是已实现收益；后续必须通过新SAVE、正常LOAD输出与吞吐验收。结论针对本次冻结SG基线，不外推所有SGLang版本或模型。
