# GEMM / TP 通信分块流水：已验证，无净收益

结论：第2项优化的首版已实现并通过正确性验证；同配置各一次LOAD，吞吐 **77.106→72.374 token/s（−6.14%）**，整批增加1.737s，显存不变。保留`--prefill-tp-pipeline` / `TPConfig.prefill_tp_pipeline=True`实验入口，**默认关闭**；已有prefill主机流水和decode设备token直连继续默认启用。停止本轮参数调优。

后续更新：用户要求撤回本次无收益优化，生产实现、配置/CLI入口及活动测试已移除；冻结源码、原始证据和实验驱动保留。撤回时90份生产源码与本轮之前的基线逐文件一致，已有两项流水保留。

## 实现与假设

假设：把prefill行投影沿token行拆成两块，让第二块GEMM与第一块AllReduce重叠，以隐藏通信等待。累计原有资源、调度、设备token与图恢复能力，仅切换新选项。

`TPCollective.linear_reduce`在prefill且行数≥128时按`floor(rows/2)`拆成两块，GEMM仍在原worker流直接写`tp:buffer`的两个不相交区间。每块完成event驱动专用通信流上的原multimem原位归约，末尾event把计算流连接到全部归约完成；然后执行原消费者。BLAS与attention仍在同一计算流串行使用原共享workspace；不新增通信tensor，不改decode图计算。

准备期创建通信流与3个可复用event；执行方案、阈值、存储和依赖进入原ExecutionResources合同及归档身份，开启需新SAVE。LOAD恢复原decode图并绑定本进程通信资源，prefill执行同一方案。关闭时兼容此前归档；Runtime v4及BLAS二进制不变。

## 配置与 LOAD 结果

沿用Qwen3-32B BF16、h20 GPU4–7、TP4/C64、64条不同2048-token输入、各32输出、greedy/ignore EOS；context4096/page16/chunk128、buckets1/2/4/8/16/32/64。262144逻辑KV token、24576 MiB预算、固定240物理KV组/7680 MiB每卡；auto KV、elastic KV、operator resources、shared BLAS、weight packing及两项已有流水均保留。

两组使用同一候选源码，关闭→开启各一次LOAD。关闭组读取上轮`decode-relay-v2-20261207/archive`，开启组读取本轮新SAVE；两者均经真实LOAD核对。各自新进程、单请求2048→32预热、清缓存、完整C64一批，再采显存和诊断。服务器`time.monotonic`记录同步生成API入口→返回及Popen→Ready。

| 指标 | 累计基线 | 开启分块流水 |
| --- | ---: | ---: |
| 输出吞吐 token/s | 77.106 | 72.374 |
| 整批生成 s | 26.561 | 28.297 |
| 进程→Ready s | 19.269 | 18.839 |
| 请求后NVML MiB/卡 | 24091 | 24091 |
| 正式decode token / RPC | 1984 / 125 | 1984 / 125 |
| 前缀命中token / 抢占 / 接纳延后 | 0 / 0 / 626 | 0 / 0 / 626 |

两组decode batch分布一致。含请求预热，每rank均781个prefill batch/133120 token、730次prefill及156次decode异步提交、886个完成围栏、1950个设备token直连。候选行投影流水累计83840次、15829120行（该计数另含Ready前准备）；原设备token优化没有因新路径被绕开。SAVE单独记录：Popen→Ready20.589s，整作业53.733s（含正确性验证）。

## 正确性与局部证据

98项服务器CPU检查通过，覆盖延迟GPU执行、跨流完成依赖、buffer复用、非整齐分块、作用域恢复和归档合同，并回归已有调度/设备token。TP4 GPU以129行验证偏移与归约，结果逐位一致；新SAVE和两LOAD的完整64×32输出与既有fixture相同，各28图检查通过，两LOAD所有rank零capture。两LOAD额外EOS检查均停在`[702,264,6733]`，清缓存后再次生成一致。

局部固定`M=128,K=6400,N=5120`、BF16行投影：各模式预热3次，然后仅采一个16次连续调用的CUDA event区间，除以16。四rank原路径92.456–92.492µs/调用，分块113.440–114.350µs/调用，rank0增加23.19%。计时后独立profiler时间线确认计算流第二块GEMM与通信流第一块归约重叠。局部与完整模型均无收益：出现重叠并不足以抵消分块后额外GEMM、归约及主机事件提交的综合成本。

## 版本与证据

- 本地提交基线`70450d2`，本轮未提交；相对前轮冻结基线修改4份生产文件，最终90份生产Python源码与服务器候选逐文件LF归一SHA256一致。两组LOAD使用相同候选源码。
- 服务器`/home/kanascale/Ember/experiments/runs/gemm-tp-pipeline-20261207/`；本地`experiments/results/gemm-tp-pipeline-20261207/evidence/`。入口为`comparison.json`、`identity.json`、`commands.json`、三组`summary.json`、`cpu-tests.log`、`probe/rank-*-trace.json`及`cleanup.json`。
- 源码包位于本地`experiments/runs/gemm-tp-pipeline-20261207/`：`baseline.tar.gz` SHA256 `80ea92e8cec294413f7f7d2a0cbb808ffa9b3065fa1e59830cf62357584c4d41`；`candidate.tar.gz` SHA256 `90e3166ce575869292150c80625e15b1e36e5bee5627f010f8d7984fb8ef0539`。证据包SHA256 `9feea5a20e4d7fda05fb6a84ba0dfbe36eea551c4d720bbf1a6a31577a08c7d8`。
- 驱动：[模型对照](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_tp_row_pipeline.py)、[局部检查](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/probe_tp_row_pipeline.py)。使用GPU4–7预约`r_eb94eb4fe3314ff0b1b8f020f0f92c3b`（北京时间2026-12-07 10:00–12:00）；未新建claim，作业清理后GPU无计算进程，reserve保留。

适用说明：固定模型配置、每组一次，不能否定所有GEMM/通信流水方案；当前消费者在两块全部完成后运行，尚无分块norm/后续层流水。局部探针使用合成输入，128行不代表全部动态prefill形状；CUDA event总区间包含设备等待主机提交的空隙，profiler跨rank启动扰动不用于性能比较，尚未分别量化小GEMM效率和主机开销。Torch提示同组跨stream通信可能共享signal冲突，本实现通过块就绪和末尾join保证同rank通信操作全序，仅通信与GEMM并发，未抑制提示。启动差额未作独立归因，NVML为请求后快照，SAVE临时峰值未另测。资源schema研究、图恢复加速及跨rank模板仍暂停。
