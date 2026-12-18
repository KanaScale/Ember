# 持久化 Tensor Core decode attention

2026-12-08：**已实现并保留 Tensor Core FA2 decode＋动态 split-KV，在合格配置下默认启用。** 沿用短单请求和热前缀C16，各一次基线/最终版LOAD：吞吐分别提升3.12%/17.00%，C16稳定decode间隔12.506→10.788ms，显存不变。新增资源沿用原SAVE/LOAD合同，需要新SAVE。

## 实现与选择

生产只改 `execution_plan.py` 和 `workspace_plan.py`。在已有后端文件hash、H20、TP4、BF16、max_batch64、context4096、page16、chunk128、每rank Q16/KV2/head128、pinned输入及Torch版本资格下，自动选择 `use_tensor_cores=True, backend='fa2'`；其他配置保留原路径，没有新增CLI开关。

`decode_attention`合同记录后端、单token查询和split策略；新增 `qo_indptr` 纳入原ExecutionResources、图输入地址核验与operator metadata绑定。整数workspace按上下文上界、相同split策略定容；浮点scratch、KV、模型、调度和Foundry Runtime保持原主线。SAVE捕获完整decode图，LOAD绑定当前资源并恢复，运行时planner只更新固定容量中的split、页表和有效块元数据。

首版关闭split-KV，两个场景输出与恢复通过，吞吐106.159→109.991、1154.761→1223.615 token/s，但C16稳定间隔仅12.506→12.301ms，整批收益部分来自TTFT变化。检查后端证明CUDA Graph模式可保持固定padded split容量，允许动态划分KV；调整为启用split后，局部GPU跨长度重放及完整新SAVE/LOAD再次通过。首版源码、归档和记录保留，最终采用动态split版。

## 配置与LOAD结果

Qwen3-32B BF16、H20 GPU4–7、TP4，沿用 `three-way-metrics-20261208e` fixture、环境和累计优化。短请求C1/128→128；热前缀C16/2048→64，先完整重复一波再测量；逻辑KV16385块、物理预算240组，其余策略保持。基线使用原 `7d187b7` 冻结源码及原归档，最终版使用本轮新归档。主机、HTTP/SSE均在h20以单调时钟采集，无profiling插桩。

| 指标 | 短请求 基线→最终版 | 热前缀C16 基线→最终版 |
|---|---:|---:|
| 整批吞吐 token/s | **106.159→109.470（+3.12%）** | **1154.761→1351.106（+17.00%）** |
| 稳定decode间隔均值 ms | 9.243→8.996（−2.67%） | **12.506→10.788（−13.74%）** |
| 稳定decode速率增幅 | +2.74% | +15.92% |
| 全部出词间隔均值 ms | 9.244→9.005 | 12.629→10.854 |
| 全部出词间隔P95 ms | 9.399→9.251 | 13.143→11.363 |
| 全部出词间隔P99 ms | 9.634→9.771 | 24.538→19.279 |
| 最大出词间隔 ms | 9.821→10.230 | 39.541→27.800 |
| 稳定段P95/P99 ms | 9.395/9.634→9.198/9.657 | 13.109/13.472→11.361/11.725 |
| 平均TTFT ms | 31.680→25.531 | 81.621→65.004 |
| 进程至Ready s | 19.859→19.947（+0.088） | 19.645→20.038（+0.394） |
| 请求期峰值显存 MiB/卡 | 16907→16907 | 17579→17579 |

稳定段沿用前轮筛选，短请求110个间隔、C16共736个间隔。C16在稳定段和全段均有明显改善；短请求P99增加0.137ms、最大值增加0.409ms，均值与P95下降。启动本轮略增，吞吐收益主要体现在服务期。

最终新SAVE进程至Ready为22.947s，单独记录，不与LOAD混比。每rank仍为7张decode＋18张prefill图；七张decode图每张包含64次Tensor Core attention和64次merge，原CUDA-core decode kernel消失。动态split版较首版的C16稳定间隔再下降1.513ms，支持“并行划分KV是此次长上下文收益关键”的判断。

## 验证与证据

- 33项相关CPU检查通过，覆盖资源合同、workspace、非合格路径、operator资源、容量、BLAS和prefill图。新增合同及query indptr改变归档身份，旧归档不能由新执行布局直接恢复。
- 每版8项局部GPU检查：B1/B16，同一捕获图依次用于短/约2K、4096、17、1长度，包含ragged行；图重放与当前eager逐位一致，与原attention在BF16容差内一致，整个过程中 `plan_info` 不变。最终新SAVE和两个LOAD的全部token均与原fixture一致；两个基线LOAD和中间版本同样通过。
- 最终两个LOAD均零capture，四rank资源地址/合同及25张图恢复通过；生产94份Python源码在LF归一化后仅两份变化。原SG、模型config/index及Runtime身份与原实验一致，原wheel26项RECORD复核通过。服务器原dirty checkout未覆盖，实验使用冻结副本。
- [局部GPU验证](../../experiments/validate_tensor_core_decode.py)、[实验驱动](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_tensor_core_decode.py)、[结果分析](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/analyze_tensor_core_decode.py)、[CPU检查](../../tests/test_compact_workspace.py)。本地[指标](../../experiments/results/tensor-core-decode-20261208/analysis.json)、[动态长度验证](../../experiments/results/tensor-core-decode-20261208/attention-split-validation.json)、[CPU日志](../../experiments/results/tensor-core-decode-20261208/cpu-tests.log)、[源码与归档身份](../../experiments/results/tensor-core-decode-20261208/final-identity.json)、[GPU清理](../../experiments/results/tensor-core-decode-20261208/scheduler-after.json)。
- 服务器根目录 `/home/kanascale/Ember/experiments/runs/tensor-core-decode-20261208` 沿符号链接落data盘。最终源码 `candidate-split-source.tar.gz`，SHA256 `12b01e6f85ef14a56498f5f6a447aeb9515755263b5c12fa6326898b923e8b87`；最终归档 **`results-split/ember-archive`**。首版为 `candidate-source.tar.gz` / `results/ember-archive`，不得与最终源码混用。轻量证据包SHA256 `e91d5d8cc88fcbfd6fb5ee52a320ce50e849252c984bcd608a4deeb73b092cef`。
- 使用GPU4–7已有预约 `r_6eb18b28a0c64993b1ad97491bdff718`，北京时间12:00–13:00。GPU任务已清空，无新claim，reserve保留。

下一步优先原decode准备链的Q/K norm、RoPE、KV写入融合；当前实现没有增加流水深度，也没有改变GEMM和通信策略。

适用说明：每组一次LOAD，整批吞吐同时受TTFT与入场批形状影响，主要依据稳定段确认decode收益；短请求尾部小幅上升与启动增量如表，不外推其他配置。局部GPU验证覆盖B1/B16，完整模型覆盖本轮实际调度的batch；不匹配该执行签名的配置仍走原路径，完整模型收益仅验证本次Qwen3配置。默认选择的新执行布局要求新SAVE，不承诺旧归档兼容；本轮未重新跑完整七场景矩阵或归因每项GPU kernel时间。
