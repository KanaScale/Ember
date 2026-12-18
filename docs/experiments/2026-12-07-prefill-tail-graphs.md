# 页尾 prefill 持久化图：单轮 LOAD 吞吐 +1.31%

结论：在整段FA3 prefill图及全部累计优化上，增加短查询FA2整段图。同配置各一次LOAD，**81.268→82.334 token/s（+1.31%）**，整批少0.326s，每卡多118 MiB。保留`--prefill-tail-graphs`，默认关闭，要求`--prefill-graphs`及新SAVE。

## 实现与对照

先用既有完整输出fixture回放CPU协调器，得到与实测一致的627次接纳延后、1895个正式prefill chunk。尚未覆盖的批次中，110次是80-token/5请求、每请求16 token，另有64×4七次、32×2四次、16×1一次。假设是将这些小批次从逐层提交改成整段重放，减少主机提交开销。

- 原`PrefillGraphs`增加上述四种形状，各两个独立规划槽，合计12图/rank。形状由page大小和请求数生成，受原容量限制；模型输入不补齐，GEMM行数、chunk大小及调度保持。
- 沿用原auto后端选择，短query使用FA2；拒绝会改变种子FA2/FA3选择的ragged输入，采样批次继续eager。准备期核验安装后端hash、H20资格及短/最大context的固定计划布局。
- FA2图模式以固定CTA/临时区布局和动态整数计划支持重放；规划仍在worker准备stream，模型执行使用原私有prefill资源和图池。原GraphManager统一SAVE/LOAD，无新增归档或执行分支。

沿用[上一轮配置](2026-12-07-prefill-graphs.md)：Qwen3-32B BF16、GPU4–7、TP4/C64、64个不同2048-token prompt各生成32 token，greedy/ignore EOS，context4096/page16/chunk128，固定240物理KV组及24576 MiB预算。两组同候选源码，仅切换页尾图；原FA3图、worker准备、prefill/decode并发、权重加载流水及此前优化全部开启。一次单请求预热并清缓存后，各测一批LOAD；h20单调时钟记录Popen→Ready及同步生成API入口→返回。

## LOAD 结果

| 指标 | 整段 FA3 图基线 | 累计页尾 FA2 图 |
| --- | ---: | ---: |
| 输出吞吐 token/s | 81.268 | 82.334 |
| 整批生成 s | 25.201 | 24.874 |
| 进程→Ready s | 18.918 | 18.500 |
| 请求后NVML MiB/卡 | 24345 | 24463 |
| prefill图重放次数/rank | 605 | 727 |
| 图覆盖prefill token/rank | 115200 | 124592 |

rank计数含预热，共133120个prefill token；图覆盖86.54%→93.59%，新增122次重放与CPU预判一致。decode batch分布、94次并发迭代、840个完成围栏、1950个设备token直连及全部输入输出一致；前缀命中/抢占/接纳延后均为0/0/627，KV峰值均7680 MiB/卡。SAVE单列：Popen→Ready22.163s，整作业50.728s。

## 验证与证据

119项CPU检查、新SAVE及两LOAD完整64×32输出通过。两LOAD各28个decode图数值检查、零capture、EOS及清缓存复用通过；候选恢复每rank7个decode图、12个prefill图，新增prefill图由完整模型输出验证。93份本地生产源码与实测快照逐文件一致，Runtime v4及BLAS二进制前后hash一致；本轮无失败重测。

- 驱动：[run_prefill_tail_graphs.py](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_prefill_tail_graphs.py)。服务器`/home/kanascale/Ember/experiments/runs/prefill-tail-graphs-20261207/`经原链接落在data盘；本地`experiments/results/prefill-tail-graphs-20261207/evidence/`保存`comparison.json`、`commands.json`、`identity.json`、三组输出、CPU日志、归档元数据和清理记录。CPU形状统计另存同级`shape-census.json`。
- 本地基线提交`70450d2`加累计未提交改动。上轮合格源码包SHA256 `3a9454ae40d4eacfaf682a9d57afd69c714ac6c9ed92be43ef81d27386eeed63`；本轮`candidate.tar.gz`为`6fc6583e62f28c24d794ae0ba19e498077c5427ff7bdb2964db735c9eb8fd617`，证据包为`fec7a4cffa683d5d91588ead534dd7883e987099b0a2b8ca57500f8d9f7539ea`。生产增量仅cli、tp_contract、prefill_graphs三文件；实际执行冻结快照，服务器原工作区HEAD为`5d244af`且有未提交内容，本轮未覆盖。
- 使用已有GPU4–7预约`r_2b70e8c54e634e64992167fdf97c675d`，北京时间2026-12-07 15:00–17:00；无新claim，作业及GPU进程清空，reserve保留。

适用说明：固定配置各一次，+1.31%是小幅正向趋势，不与历史百分比累乘。FA2图模式也改变固定tile/merge与padding执行布局，不能把差额全部归给CPU提交消除；启动少0.418s未证明为新增图收益。仍有采样和不规则形状未覆盖，未证明GPU计算已是唯一瓶颈。118 MiB为LOAD请求后NVML差额，SAVE临时峰值未单测；暂停中的图恢复加速、跨rank模板与资源schema研究未恢复。
