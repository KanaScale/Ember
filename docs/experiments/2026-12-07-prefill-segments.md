# SAVE 预备 prefill MLP 执行段：可恢复，暂无明确收益

结论：先按用户要求撤回无收益的GEMM/TP两块流水，保留冻结源码与实验记录；再累计实现第3项的MLP执行段。相同配置各一次LOAD，吞吐 **77.037→76.809 token/s（−0.30%）**，启动18.969→19.362s，请求后每卡增加14 MiB。当前没有明确净收益，`--prefill-segments` / `TPConfig.prefill_segments=True`保留为**默认关闭**的实验入口；原prefill主机流水和decode设备token直连仍默认启用。

后续更新：用户要求撤回本轮无收益实现。生产代码、配置/CLI和活动测试已移除，撤回时90份生产源码与此前合格基线一致；冻结源码、驱动和原始实验记录保留。

## 实现与对照

假设：把prefill中静态MLP的算子选择和提交序列前移SAVE，请求期以一次图重放替代逐层Python算子分派。主要变量仅为MLP段图选项；两组使用同一候选源码，保留已有资源、调度和设备token优化。

- SAVE在原GraphManager内捕获每层128/192行的`gate-up → SiLU/mul → down → TP归约`，共128段图，和原7个decode图一起保存、生成manifest及打包kernel。MLP使用已有权重、activation arena、BLAS工作区和`tp:buffer`，没有独立图生命周期或新Runtime二进制。
- LOAD沿用同一批量build/handover恢复128段图，无MLP捕获或重建提交序列。执行方案、shape及存储约定进入原ExecutionResources合同与归档身份，图租约覆盖权重、activation和BLAS workspace；关闭先销毁段图再释放资源。
- 请求期读取post-attention add-norm写入的原`tp:buffer`，重放对应MLP图并返回有效行视图。128行以下沿用eager，129–192行使用192行图；padding仅涉及逐token独立的MLP，没有attention或KV写入。动态attention规划、其余prefill计算及decode图保持原执行方式。

沿用Qwen3-32B BF16、h20 GPU4–7、TP4/C64、64条不同2048-token输入、各32输出、greedy/ignore EOS；context4096/page16/chunk128，decode buckets1/2/4/8/16/32/64。262144逻辑KV token、24576 MiB预算、固定240物理KV组/7680 MiB每卡；auto KV、elastic KV、operator resources、shared BLAS和weight packing均保留。

候选新SAVE一次，然后同源码关闭→开启各一次LOAD。关闭组使用合格`decode-relay-v2-20261207/archive`，开启组使用新归档；配置身份仅相差`prefill_segments`。每组新进程、单请求2048→32预热、清缓存、完整C64一批，再采显存及诊断。计时在h20使用`time.monotonic`，生成范围为同步API入口→返回，启动为Popen→Ready。

## LOAD 结果

| 指标 | 累计基线 | SAVE预备MLP段 |
| --- | ---: | ---: |
| 输出吞吐 token/s | 77.037 | 76.809 |
| 整批生成 s | 26.585 | 26.663 |
| 进程→Ready s | 18.969 | 19.362 |
| 请求后NVML MiB/卡 | 24091 | 24105 |
| 正式decode token / RPC | 1984 / 125 | 1984 / 125 |
| 前缀命中token / 抢占 / 接纳延后 | 0 / 0 / 626 | 0 / 0 / 626 |

两组decode batch分布一致；含请求预热均781个prefill batch/133120 token、1950个设备token直连、886个完成围栏。候选每rank恢复128个MLP图，累计41920次重放、7914560有效行和68544补齐行（段内额外0.87%，该计数另含Ready前准备）。SAVE单独记录：Popen→Ready20.201s，整作业50.129s（含验证）；不与LOAD混比。

## 验证与证据

108项服务器CPU检查通过，覆盖128/129/191/192行边界、padding、每轮输入刷新、LOAD只交接图、不调用段forward、配置身份及原调度/设备token路径。新SAVE和两LOAD完整64×32输出与既有fixture精确一致，原28个decode图数值检查通过；两LOAD所有rank零capture，候选段图实际重放。EOS均正确停在`[702,264,6733]`，清缓存后两请求再生成也一致。

- 回退核对：只撤回前轮4份生产文件及相关配置/测试/harness增量，撤回时90份生产Python与其之前的冻结基线一致。前轮候选与证据仍在`gemm-tp-pipeline-20261207`；[失败记录](2026-12-07-tp-row-pipeline.md)保留。
- 本地提交基线`70450d2`，本轮未提交。新候选91份生产Python源码与服务器逐文件LF归一SHA256一致；相对回退后基线修改7份并新增`prefill_segments.py`。Runtime v4/BLAS二进制hash前后相同。
- 服务器`/home/kanascale/Ember/experiments/runs/prefill-segments-20261207/`；本地`experiments/results/prefill-segments-20261207/evidence/`。入口`comparison.json`、`commands.json`、`identity.json`、三组`summary.json`、`cpu-tests.log`和`cleanup.json`。驱动：[run_prefill_segments.py](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_prefill_segments.py)。
- 本地源码包`experiments/runs/prefill-segments-20261207/`：`baseline.tar.gz` SHA256 `80ea92e8cec294413f7f7d2a0cbb808ffa9b3065fa1e59830cf62357584c4d41`；`candidate.tar.gz` SHA256 `4a29f61625fe5f0c1bd9fc55706d7b95d19d81d0d9326b4844773afa47e0f7c1`。证据包SHA256 `15c3faee59a6a64527cce6016ec2f018e88a8e82019a3c9c76d54a5735226472`。
- GPU4–7使用预约`r_eb94eb4fe3314ff0b1b8f020f0f92c3b`（北京时间2026-12-07 10:00–12:00），未新建claim；本任务进程已清空，reserve保留。

适用说明：固定配置每组一次，−0.30%不能据此判定稳定回退，当前结论是未证明净收益。第3项首版只覆盖MLP，尚未将整个prefill或动态attention准备前移SAVE；未独立量化padding、减少主机分派和图重放的各自贡献。两组逻辑执行量相同，但候选包含已列出的额外MLP行计算。启动差额未独立归因，NVML为请求后快照，SAVE临时峰值未另测。资源schema研究、图恢复加速和跨rank模板继续暂停。
