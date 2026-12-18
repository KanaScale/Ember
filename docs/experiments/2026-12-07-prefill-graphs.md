# 整段 prefill 持久化图：单轮 LOAD 吞吐 +4.39%

结论：保留worker准备流水及全部累计优化，将常见非采样prefill整段捕获并随decode持久化。相同配置各一次LOAD，**78.075→81.500 token/s（+4.39%）**，整批少1.103s；每卡多78 MiB，启动多0.311s。保留`--prefill-graphs`显式入口，默认关闭，需要新SAVE。

## 实现与对照

此前MLP段图仍需逐层提交，未获得收益。本轮假设是完整prefill一次重放能进一步缩短主机提交造成的间隙。沿用原GraphManager、Foundry Runtime v4、资源合同及worker完成协议：

- 捕获128-token/1请求、192-token/2请求的完整非采样prefill，每种两个规划槽，共4图/rank。输入、位置、KV写槽与FA3元数据地址固定，每轮更新内容；不补齐token、不改变GEMM形状。采样、64+64及其他形状继续原路径。
- SAVE建立图、资源布局与计划合同；LOAD在原批量build/handover中恢复，零capture。准备期检查安装后端hash、H20资格及短/最大context下的计划参数一致性。FA3仍由原auto策略选出。
- 原worker准备流水提前规划下一槽；执行stream等ready event再重放。prefill使用独立图内存池、原独立通信/activation/step资源，与decode并发时不共享图临时区；图销毁后才解除资源租约。VMM/COW及结果完成边界保持。

沿用[上一轮配置](2026-12-07-worker-preparation.md)：Qwen3-32B BF16，GPU4–7，TP4/C64，64个不同2048-token prompt各生成32 token，greedy/ignore EOS；context4096、page16、chunk128，decode buckets1/2/4/8/16/32/64。逻辑KV262144 token，固定240物理组、每卡预算24576 MiB。两组均开启prefill/decode并发、权重加载流水、worker准备流水及此前累计能力，仅切换本项；同候选源码，各一次LOAD。单请求预热后清缓存，再测一批C64；服务器单调时钟记录Popen→Ready及同步生成API入口→返回。

## LOAD 结果

| 指标 | 累计基线 | 整段 prefill 图 |
| --- | ---: | ---: |
| 输出吞吐 token/s | 78.075 | 81.500 |
| 整批生成 s | 26.231 | 25.129 |
| 进程→Ready s | 18.118 | 18.429 |
| 请求后NVML MiB/卡 | 24267 | 24345 |
| 前缀命中 / 抢占 / 接纳延后 | 0 / 0 / 627 | 0 / 0 / 627 |

decode batch分布、prefill工作量、94次并发迭代、840个围栏及1950个设备token直连一致（rank计数含预热）。候选每rank重放605次prefill图、覆盖115200/133120个prefill token；其余176个prefill batch沿用eager。两组KV峰值同为7680 MiB/卡。SAVE单列：Popen→Ready20.304s，整作业49.078s，包含模型正确性检查。

## 验证与证据

118项CPU检查通过，覆盖形状与采样边界、规划槽轮换、输入刷新、LOAD交接与销毁/租约顺序。新SAVE及两LOAD的完整64×32输出与既有fixture精确一致；两LOAD各28个decode图检查、零capture、EOS及清缓存复用通过。候选每rank恢复7个decode图与4个prefill图，prefill图实际执行。93份生产源码与服务器逐文件一致，Runtime v4与BLAS二进制前后hash相同。

首版还包含128-token/2请求形状，准备检查发现64+64自动选FA2，因而在捕获前拒绝；修订版排除该形状，保留其原执行方式。随后一次启动因失败轮空归档目录已存在而退出，移入失败记录后继续。失败材料均保留，不计性能结果；最终未重复有效LOAD测量。

- 驱动：[run_prefill_graphs.py](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_prefill_graphs.py)。服务器`/home/kanascale/Ember/experiments/runs/prefill-graphs-20261207/`经原链接落在data盘；本地`experiments/results/prefill-graphs-20261207/evidence/`。
- 核心入口：`comparison.json`、`commands.json`、`identity.json`、三组`summary.json`、`cpu-tests.log`、`cleanup.json`及`archive/`元数据；`failed-v1/`、`failed-v2-startup/`保留准备失败日志。
- 基线提交`70450d2`，累计改动未提交。基线包SHA256 `317dcc0bd55894d2e7bae4426b06a54d07787f1c48136fc8146eb9295bde9849`；候选`candidate-v2.tar.gz`为`3a9454ae40d4eacfaf682a9d57afd69c714ac6c9ed92be43ef81d27386eeed63`；证据包`b29761736f1a4660424934461a37f76c84bbc7965156cdbf85ac0ebe3f3115e7`。
- 使用已有GPU4–7预约`r_2b70e8c54e634e64992167fdf97c675d`，北京时间2026-12-07 15:00–17:00；没有新建claim，任务进程已清空，reserve保留。

适用说明：固定配置各一次，+4.39%是正向趋势，未证明稳定幅度，不与历史轮次百分比累乘。收益属于整段重放与固定元数据模式的整体效果，未拆分各自贡献；未覆盖任意形状、采样prefill或其他模型。78 MiB为LOAD请求后NVML差额，SAVE临时峰值未单测；图恢复加速、跨rank模板及资源schema研究仍暂停。
