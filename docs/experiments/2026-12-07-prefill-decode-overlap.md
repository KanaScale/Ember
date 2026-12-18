# 独立 prefill 与 decode 并发：单轮吞吐 +3.79%

结论：按用户要求撤回无收益的MLP段图并保留证据，再实现第4项。在此前默认prefill主机流水、decode设备token直连及资源优化上，吞吐 **75.582→78.449 token/s（+3.79%）**，整批少0.990s，每卡多174 MiB。保留`--prefill-decode-overlap`，默认关闭，作为本轮后续实验的累计基线。

## 实现与配置

假设：让同一迭代中不同请求的decode与prefill独立提交，缩短串行等待。worker使用独立prefill stream、通信buffer/signal、StepResources及activation storage；复用已有资源plan，权重只读共享，KV按请求隔离。COW及VMM更新后记录ready event，再提交原decode图；prefill等待该边界，尾部event汇合到原完成围栏。下一次存储修改、EOS发布和空闲排空继续使用原协议。合并迭代只发一次RPC，设备token ticket路径保留。

私有资源在原decode图物化后准备，临时切换eager prefill的输出/通信绑定；原图地址不变，无新增capture路径或Runtime二进制。开启要求TP4、operator resources、chunked prefill，配置身份进入原归档，需新SAVE。

沿用Qwen3-32B BF16、h20 GPU4–7、TP4/C64、64条不同2048-token输入、各32输出、greedy/ignore EOS；context4096/page16/chunk128，decode buckets1/2/4/8/16/32/64。262144逻辑KV token、24576 MiB预算、固定240物理KV组/7680 MiB每卡；auto KV、elastic KV、operator resources、shared BLAS和weight packing均保留。

候选新SAVE一次，同一候选源码关闭→开启各一次LOAD。关闭使用`decode-relay-v2-20261207/archive`，开启使用新归档。每组新进程、单请求2048→32预热、清缓存、C64一批；随后采显存及诊断。在h20用单调时钟测同步API入口→返回、Popen→Ready。

## LOAD 结果

| 指标 | 累计基线 | prefill/decode并发 |
| --- | ---: | ---: |
| 输出吞吐 token/s | 75.582 | 78.449 |
| 整批生成 s | 27.096 | 26.106 |
| 进程→Ready s | 19.429 | 19.293 |
| 请求后NVML MiB/卡 | 24091 | 24265 |
| 正式decode token / RPC | 1984 / 125 | 1984 / 125 |
| 前缀命中token / 抢占 / 接纳延后 | 0 / 0 / 626 | 0 / 0 / 627 |

两组decode batch分布相同；含预热均781个prefill batch/133120 token、1950个设备token直连。候选94次合并迭代，其中46次将两次异步提交合为一个围栏；完成围栏886→840。SAVE单独记录：Popen→Ready20.812s，整作业50.629s（含验证）。

## 验证与证据

99项服务器CPU检查通过，覆盖事件顺序、异常后绑定恢复、联合调度、EOS、压力及错误退出。新SAVE/两LOAD完整64×32输出与fixture精确一致，28个decode图检查通过，所有LOAD rank零capture；EOS停在`[702,264,6733]`，清缓存再生成通过。

- 提交基线`70450d2`，本轮未提交。撤回MLP段图时90份生产源码与此前合格版本一致；本候选91份，相对基线只修改CLI、TPConfig、engine、worker并新增`prefill_overlap.py`。原Runtime v4与BLAS库哈希前后不变。
- 服务器`/home/kanascale/Ember/experiments/runs/prefill-decode-overlap-20261207/`；本地`experiments/results/prefill-decode-overlap-20261207/evidence/`。入口`comparison.json`、`identity.json`、`commands.json`、各组`summary.json`、`cpu-tests.log`、`cleanup.json`。驱动：[run_prefill_decode_overlap.py](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_prefill_decode_overlap.py)。
- 冻结包位于本地`experiments/runs/prefill-decode-overlap-20261207/`：baseline SHA256 `80ea92e8cec294413f7f7d2a0cbb808ffa9b3065fa1e59830cf62357584c4d41`；candidate `1d1997eef8edc57cf8b1a1bbfadb2f23007315d6bb5969620fea6a723684c462`；evidence `d2367099e0c606fa3f68ef55ab1f014b06c78a8a45f00ed8e19b6dbc4db90007`。
- GPU4–7 claim `c_785c392f13b641de843e853b3fc2ebb0`，北京时间2026-12-07 12:06:16–13:00，已释放；任务进程清空，reserve未取消。

适用说明：固定配置各一次的正向趋势，尚未证明稳定幅度；未采GPU时间线，收益包含RPC合并、CPU等待减少与独立GPU提交，不能全归因于kernel并发。新增资源占用在本轮固定KV额度下实测，其他预算/形状未扩测；同forward混合prefill/decode尚未实现。图恢复算法、跨rank模板与资源schema研究继续暂停。
