# Prefill QK norm / RoPE / KV 写融合：单轮 LOAD 吞吐 +3.30%

结论：保留页尾图及全部累计优化，融合paged prefill的Q/K归一化、RoPE与KV写入。同配置各一次LOAD，**82.386→85.102 token/s（+3.30%）**，整批少0.793s，每卡少16 MiB，启动基本持平。保留`--prefill-qkv-fusion`默认关闭，需要新SAVE。

## 从失败反思确定优先级

| 已有证据 | 对本轮选择的影响 |
| --- | --- |
| GEMM/TP分块已有实际重叠，但模型−6.14% | 不再优先拆小GEMM；重叠必须抵消额外计算、通信及调度成本 |
| MLP段图−0.30%，完整prefill图+4.39% | 优先消除完整关键路径中的重复工作，减少局部调用次数不足以保证收益 |
| worker准备+1.11%，页尾图再+1.31%，图覆盖93.59%的prefill token | 主机准备已提前、图覆盖已较高；当前先处理图内仍然存在的算子和中间张量成本 |
| 通信/norm融合曾−6.36% | 不重复更改归约及跨rank同步协议；本轮只融合单GPU、相邻且有直接数据依赖的算子 |

本轮第一优先级是**缩短现有整段图内部的prefill准备路径**。源码显示packed QKV在Q/K归一化前还需reshape复制，随后执行两个norm、RoPE及两次KV写。将这七个kernel合为一次，保持GEMM、attention后端、调度和并发方式，验证能否取得模型净收益。

## 实现与对照

新增`models/prefill_prepare.py`，沿用已有短decode准备内核的计算结构，独立适配paged prefill：直接读取packed QKV，保留norm→RoPE之间的BF16舍入边界，以现有RoPE公式处理动态position，按cache实际token stride写K/V。支持当前token-major VMM的跨layer布局；query由原图池或eager allocator持有，未借用提前结束生命周期的norm输出槽。

模型准备阶段绑定该函数并记录原ExecutionResources合同，限定Qwen3、BF16 operator_resources、head_dim128及未缩放RoPE。原PagedChunkAttention及私有prefill资源保持；原GraphManager在SAVE捕获融合kernel，LOAD恢复该图。decode和无paged attention的参考路径保持原实现。

沿用[页尾图配置](2026-12-07-prefill-tail-graphs.md)：Qwen3-32B BF16，GPU4–7、TP4/C64、64个不同2048-token prompt各生成32 token，greedy/ignore EOS；context4096/page16/chunk128，固定240物理KV组及24576 MiB预算。两组同候选源码，仅切换本项，原FA3/FA2图、准备流水、prefill/decode并发和权重流水全部开启。单请求预热并清缓存后，各测一批LOAD；h20单调时钟记录Popen→Ready及同步生成API入口→返回。

## LOAD 结果

| 指标 | 累计页尾图基线 | 累计QKV准备融合 |
| --- | ---: | ---: |
| 输出吞吐 token/s | 82.386 | 85.102 |
| 整批生成 s | 24.858 | 24.065 |
| 进程→Ready s | 18.710 | 18.742 |
| 请求后NVML MiB/卡 | 24463 | 24447 |
| 192×2 prefill图kernel节点 | 1225 | 841 |

典型图每层减少6个kernel，64层共384个。两组每rank仍为12个prefill图、727次重放、124592个图内prefill token；decode batch分布、完整输入输出及执行统计相同，前缀命中/抢占/接纳延后为0/0/627，KV峰值7680 MiB/卡。SAVE单列：启动21.415s、整作业49.025s。

## 验证与证据

131项CPU检查通过，包含接入边界、动态位置/strided KV传递、无重复KV写、decode/参考路径及既有资源/模型测试。局部GPU检查1/80/191/192行、非连续写槽及长position均通过默认BF16 `assert_close`，V逐位相同。随后新SAVE及两LOAD的完整64×32 token与既有fixture精确一致；两LOAD各28个decode图数值检查、零capture、EOS与清缓存复用通过，本轮没有失败重测。

局部192行各预热3次，随后仅一个16次调用的CUDA event区间：原准备70.962µs/次、融合21.220µs/次。候选Q/K最大绝对差分别0.0078125/0.00390625；数值检查没有将其称为逐位一致。

- 驱动：[run_prefill_qkv_fusion.py](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_prefill_qkv_fusion.py)；局部检查：[probe_prefill_prepare.py](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/probe_prefill_prepare.py)。服务器`/home/kanascale/Ember/experiments/runs/prefill-qkv-fusion-20261207/`通过原链接落在data盘；本地证据位于`experiments/results/prefill-qkv-fusion-20261207/evidence/`。入口为`comparison.json`、`probe.json`、`commands.json`、`identity.json`、三组输出、归档元数据与`cleanup.json`。
- 本地提交`70450d2`加累计未提交改动；94份生产源码与实测冻结快照逐文件相同，本轮仅6份生产文件增量。前轮基线包SHA256 `6fc6583e62f28c24d794ae0ba19e498077c5427ff7bdb2964db735c9eb8fd617`；候选`candidate.tar.gz`为`b9c95dc32b2d8b2e1626d2257cc7fde396cae704b8ba9d901660d7a98604216c`；证据包`b539aaede76a5c8e194c4df6407e96fc15b9c8a82247430f33e1e1b3aec44f47`。Runtime v4及BLAS二进制前后hash一致，服务器原HEAD `5d244af`及dirty工作区未覆盖。
- 使用已有GPU4–7预约`r_2b70e8c54e634e64992167fdf97c675d`，北京时间2026-12-07 15:00–17:00；局部检查用GPU4，模型用4–7，无新claim，作业/GPU进程清空，reserve保留。

适用说明：固定配置各一次，+3.30%为正向趋势，不与历史轮次累乘。Q/K存在少量BF16舍入差异，默认容差及本轮完整token检查通过不等于任意输入逐位等价。局部CUDA event区间包含主机提交间隙，不能把其降幅等同纯kernel或模型加速；节点数只用于解释机制，不代替吞吐证据。没有证明该方向是全局最优，也未覆盖其他模型/配置；16 MiB为LOAD请求后NVML差额，SAVE临时峰值未单测，暂停中的图恢复加速、跨rank模板和资源schema研究未恢复。
