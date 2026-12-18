# Decode 准备融合与紧凑输入上传

2026-12-08：**在已保留的 Tensor Core decode＋动态 split-KV 上继续叠加两项优化并保留。** 本轮短单请求/热前缀C16各一次LOAD，吞吐109.728→116.411（+6.09%）、1340.862→1460.481 token/s（+8.92%）；显存每卡少6 MiB。同机原始SGLang各测一次，最终整批吞吐分别领先2.40%/23.50%；稳定decode间隔短请求仍慢2.06%，C16均值基本追平。

## 假设与实现

前轮算子对照显示剩余明确差距在Q/K norm、RoPE、KV写入；本轮先融合该串行链，再单独减少图外无消费者的数据传输。保持模型、GEMM、attention split、通信和既有流水不变。

1. `PackedAttention` 的paged decode复用已验证的prefill准备kernel：Q/K norm保留BF16舍入边界，执行RoPE，并按真实token stride直接写K/V。独立Q输出交给既有FA2 attention，避免重复KV写入。在Tensor Core执行签名合格且已启用prefill准备融合时自动接入，无新增CLI开关。`decode_qkv_prepare`合同进入原ExecutionResources，**需要新SAVE**；沿用原Foundry图生命周期。
2. `StepResources` 的paged decode仅清零和上传tokens/positions/slots/lengths四段，本配置由2,099,200 B缩至2,048 B；完整context槽表没有GPU消费者。固定地址、资源布局、DMA完成event和inactive padding语义保持，dense路径和prefill仍完整填充。此项仅改变图外上传，可直接复用融合版归档。

前轮原始Nsight数据中，该2 MiB H2D复制平均约42–52 µs，是第二项的直接依据。融合后四rank各7张decode图均包含64次准备kernel，prefill仍18张图/rank；Q由图池或eager持有，不借用生命周期已结束的norm arena。

## 配置与结果

Qwen3-32B BF16/H20 GPU4–7/TP4，短请求C1/128→128，热前缀C16/2048→64；复用 `three-way-metrics-20261208e` fixture及累计开关、逻辑KV/物理预算。每组一次，无profiling插桩，h20同机单调时钟记录HTTP/SSE。TC基线为前轮 `candidate-split`＋`results-split/ember-archive`；融合版新SAVE，紧凑上传复用该新归档。SGLang沿用原始冻结版本和启动配置，native启动，不使用Ember归档。

| 场景 | 版本 | 整批吞吐 token/s | 稳定decode间隔均值 ms | 全段间隔P95/P99 ms | 平均TTFT ms | 启动至Ready s |
|---|---|---:|---:|---:|---:|---:|
| 短请求 | TC基线 | 109.728 | 8.978 | 9.036/9.264 | 26.261 | 19.638 |
| 短请求 | ＋准备融合 | 115.268 | 8.553 | 8.608/8.809 | 24.053 | 19.248 |
| 短请求 | ＋紧凑上传（最终） | 116.411 | 8.457 | 8.584/8.840 | 25.639 | 19.542 |
| 短请求 | 原始SGLang | 113.679 | 8.287 | 8.327/8.496 | 74.075 | 35.093 |
| 热前缀C16 | TC基线 | 1340.862 | 10.844 | 11.613/20.949 | 64.951 | 19.640 |
| 热前缀C16 | ＋准备融合 | 1429.475 | 9.858 | 10.489/21.848 | 78.868 | 19.334 |
| 热前缀C16 | ＋紧凑上传（最终） | 1460.481 | 10.037 | 10.600/19.066 | 59.670 | 19.439 |
| 热前缀C16 | 原始SGLang | 1182.592 | 10.064 | 10.314/23.281 | 209.959 | 35.163 |

融合本身短请求/C16吞吐增加5.05%/6.61%；随后紧凑上传再增加0.99%/2.17%。相对TC基线，最终稳定间隔减少5.80%/7.44%；显存短请求16907→16901 MiB/卡，C16 17579→17573 MiB/卡。SAVE至Ready为22.250s，单独记录。

C16紧凑上传版的稳定均值9.858→10.037ms，未证明该单项加快C16稳定decode；其TTFT从78.868降至59.670ms。原始事件显示约0.390s处16条请求同时出现18.515–19.115ms间隔，附近通常约9.8ms，没有随后集中补发。稳定段P99因此从融合版10.654升至18.932ms（TC基线11.797、SG10.357）；全段P99则由TC基线20.949降至19.066ms。保留两项，但不将整体吞吐增幅全部归因于GPU kernel，也不宣称尾延迟已追平SG。

## 验证与证据

- 融合阶段25项相关CPU检查、最终输入包相关26项CPU检查通过（两组有重叠，不相加）。新增测试覆盖strided KV、paged decode不重复写KV、未使用context尾部保持、dense重新填充、padding和准备阶段不修改设备。
- 局部GPU B1/B16、64层交错KV token stride32768、2048至3953位置：Q/K/V与原准备链逐位一致。一次新SAVE、六次Ember LOAD全部输出与原fixture一致；所有LOAD四rank零capture、资源合同/地址恢复通过。两次原始SG输出也与其原fixture一致。
- 最终94份生产Python源码与本地逐字节一致；相对TC合格版只改 `execution_plan.py`、`models/dense_tp.py`、`step_resources.py`。原SG、Runtime、模型config/index身份与原实验一致，stock校验通过；服务器dirty checkout未覆盖。
- [实验驱动](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_decode_prepare.py)、[SG对照](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_decode_prepare_sglang.py)、[指标分析](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/analyze_decode_prepare.py)、[局部验证](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/probe_decode_prepare.py)；本地[指标](../../experiments/results/decode-prepare-20261208/analysis.json)、[源码身份](../../experiments/results/decode-prepare-20261208/source-identity.json)、[图检查](../../experiments/results/decode-prepare-20261208/archive-validation.json)、[GPU清理](../../experiments/results/decode-prepare-20261208/scheduler-after.json)。
- 服务器根目录 `/home/kanascale/Ember/experiments/runs/decode-prepare-20261208` 落data盘。最终源码 `source-v2.tar.gz` / `candidate-packet`，SHA256 `99ae3132a483910d75816fa18c4dbcb1ec7be3bcd46e60addd1bb70908b7ffa2`；最终归档 **`results/ember-archive`**。仅融合版本为 `source-v1.tar.gz` / `candidate`，独立结果保留。轻量证据包SHA256 `a8899103906fa41f11ac88fa1c3553f7fdc9fb873bdf1572c346c78e6a80456e`。
- 使用GPU4–7已有预约 `r_6eb18b28a0c64993b1ad97491bdff718`，北京时间12:00–13:00；任务已清空，无新claim，未取消reserve。

下一步优先定位C16同步出词停顿，以及短请求剩余约0.170ms/步差距。先区分FA2 planner/图提交与结果发布，避免继续增加流水深度；当前吞吐不再支持把GEMM重写作为首要方向。

适用说明：每组一次，固定配置趋势；稳定段短请求110、C16共736个间隔，C16尾部异常未做阶段插桩归因，不能判断由紧凑上传引起或排除其影响。HTTP/SSE间隔不是纯GPU时间，整批吞吐包含TTFT和请求入场，Ember与SG物理KV预算不同；本轮未重跑完整七场景矩阵或新增逐kernel性能剖析。完整模型只验证本配置；融合需匹配既有执行签名及prefill准备合同，并重新SAVE，既有累计开关默认值保持。
