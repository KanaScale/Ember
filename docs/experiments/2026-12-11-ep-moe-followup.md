# EP 专家路径复查与精确归一化融合（2026-12-11）

结论：保留精确归一化与单warp路由，累计配置LOAD吞吐465.432→478.292 token/s（+2.76%），528个输出token全部一致，启动和显存基本不变。专家合并分块收益很小、两个更宽GEMM tile均使最慢分区变慢，不接入生产。距历史vLLM 533.132低10.29%，距SGLang 621.068低22.99%。

## 剩余专家开销

复用真实首层4×2048输入、固定top8/FP32分数、官方BF16专家权重，各专家分区在GPU4顺序运行。保持64行CuTe tactic，先比较确定性合并的并行度：原FlashInfer按token启动4个block，候选沿2048维分成32个block，保留逐slot FP32 FMA累加及最终BF16转换。四分区输出逐元素一致，但独立合并2.884→2.565μs，最慢完整专家分区53.228→52.510μs，收益不足1μs；候选仅保留在实验目录。

对当前原专家路径新采集10次稳定CUDA Graph重放。rank0第一GEMM（gather＋gate/up＋激活）平均33.638μs，第二GEMM15.859μs，路由索引2.269μs，unpermute7.715μs。图内存在PDL依赖重叠，unpermute时间包含依赖等待；它的独立计时仅2.884μs，不能将7.715μs全算为可消除的合并成本。

| 单项局部消融 | 原最慢分区 | 候选最慢分区 | 输出 |
| --- | ---: | ---: | --- |
| 合并沿hidden分块 | 53.228 μs | 52.510 μs | 四分区逐元素相同 |
| GEMM2 N tile 64→128 | 53.236 μs | 56.076 μs | 四分区逐元素相同 |
| GEMM1 N tile 64→128 | 53.203 μs | 63.065 μs | 四分区逐元素相同 |

两项tile改变分别进行，不叠加，其余参数不变；最轻分区偶有改善，无法补偿最慢分区回退。停止继续扩大tile。第一GEMM仍是当前同输入专家路径的优先项，后续应研究少量活跃行的专门执行与数值顺序，而非仅调整现有tile宽度。

## 保留的路由优化

当前路由已融合top-k选择、排序和int32 ID，但sum/div仍各为独立kernel。本轮查阅当前Torch2.14.1 `Reduce.cuh`：8项连续输入使用递减shuffle顺序归约；Triton `tl.sum`配合`tl.div_rn`可复现原求和和精确除法。将归一化并入已有路由kernel，保留全128专家FP32 softmax、原并列项顺序，不采用上轮失败的“选中项重新softmax”。

四warp版本路由11.091→8.253μs；再以单warp执行固定128项选择，减少跨warp通信，路由10.979→7.454μs（−32.10%）。每组一次CUDA-event图重放计时，100次replay用于摊薄事件分辨率。真实4行＋4096行随机BF16 logits＋4行全零＋32行整数并列值，共4136行专家ID和归一化权重逐元素一致。

## 完整 LOAD 验收

Qwen3-30B-A3B BF16/H20 GPU4–7、TP1×EP4、attention DP、每rank batch1图、四并发、context4096、KV1025×16、prefill chunk128；Torch2.14.1/CUDA13/FlashInfer0.7.4，原已验收环境不升级。保留64行CuTe tactic、精确top-k、完整fused prefill（`EMBER_EP_EAGER_PREFILL=0`）、设备relay，以及tokenizer/early CUDA/meta、权重CPU/H2D流水、EP InitPlan/图恢复重叠。权重打包关闭，TP专用operator resources/词表分片/prefill流水不适用于本EP布局。

原路由归档LOAD一次，候选新SAVE后LOAD一次；均在服务器主工作区执行，计时使用服务器单调时钟。首次16token后四条提示各128token，聚合吞吐为512除以首发至末响应墙钟；NVML每50ms采样。专家候选均未接入两组正式LOAD。

| LOAD指标 | 本轮基线 | 最终候选 |
| --- | ---: | ---: |
| Popen→Ready | 10.127855 s | 10.027557 s |
| 首次16token请求 | 0.172698 s | 0.170705 s |
| 四路128token吞吐 | 465.432 token/s | 478.292 token/s |
| Ready显存/卡 | 19,263 MiB | 19,263 MiB |
| 请求峰值显存/卡 | 19,777 MiB | 19,777 MiB |
| LOAD capture/rank | 0 | 0 |

528token完整输出相同，SAVE首4token与LOAD前缀一致。51项CPU及19项subtest通过，各阶段源码/Runtime身份前后一致。SAVE单列：Popen→Ready13.029s，Ready19,221MiB/卡，四rank各capture一次，归档81,210,043字节；SAVE临时峰值未采样。

## 实现与证据

生产只改[moe_route.py](../../ember/models/moe_route.py)和[execution_plan.py](../../ember/execution/execution_plan.py)，沿用上一轮的资格判定和调用入口。`ep_decode_moe`合同v3，路由标识`top8-exact-torch32-normalized-warp1-v2`，需要新SAVE；四rank各48层合同已核对。LOAD恢复编译好的图，不新增路由搜索或capture。

服务器HEAD `b95805039828cc7091abbbb8705f81e63eac64b3`，既有dirty保留。上述两份生产文件SHA256分别为`413c38a56bb3eeaac7345860554ec3ef4478e32b985eb467c9b26a11b765a5bc`、`2b15b873d7da1b684f350ffaf421f1b4358d21cce4984d2928ceb91df382ada4`。新归档`/home/kanascale/Ember/experiments/runs/ep-finalize-20261211/archive-router-normalized`，`complete.json` SHA256 `0cfc297b21f7e8358e9b6219be1cb018a1c554091d60aff5058461a0d2e12051`。

主要入口：[LOAD验收](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_moe_followup_ab.py)、[最终路由探针](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_route_normalized_warp1_probe.py)、[专家阶段trace](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_moe_stage_profile.py)。候选与失败消融脚本、完整trace/SQLite、`probe.json`、两个`gemm*-n128-probe.json`、`local-stages.json`、两种路由结果、`baseline/save/candidate`、阶段identity/dirty.patch、命令/日志/profile、`comparison.json`、合同核对及CPU/cleanup均在数据盘`ep-finalize-20261211/`；轻量结果已同步本地runs。无收益合并代码完整移到`experiments/ep_parallel_finalize_candidate.py`，未删除。

GPU4–7本任务进程清空，claim `c_74cdd88e9af2457092fd657d3b57fbf2`于北京时间20:50释放；12月12日10:00–13:00 reserve保留。

边界：单模型单配置各组一次，不宣称0.100s启动差为稳定收益。分阶段trace仅真实首层固定分区，含profiling和PDL效应，不代表整模型各层占比，也不能将kernel持续时间直接相加。专家局部fixture来自真实prefill张量，并非所有decode路由分布；4,136行路由及528token验收不外推所有数值分布。外部框架沿用历史数据，本轮未重跑；当前仍未追平，其余小token内核优化尚未实现或验收。
