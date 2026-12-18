# 非采样 prefill 末层裁剪：单轮 LOAD 吞吐 +1.05%

结论：在QKV准备融合及全部累计优化上，非采样prefill在最后一层KV写入后结束。同配置各一次LOAD，**85.150→86.046 token/s（+1.05%）**，整批少0.251s，每卡少2 MiB；启动18.670→19.141s，多0.471s。保留`--prefill-kv-only`默认关闭，要求`--prefill-qkv-fusion`与新SAVE。

## 选择与实现

本轮假设是直接删除无消费者的计算：不采样时，跨批次保留的模型状态只有各层KV；最后一层写完KV后，attention、输出投影、post-attention norm、MLP及最终norm的结果均不被使用。

`DenseForCausalLM.prefill_batch`依据采样行是否为空选择原`ResidualBackbone`的完成边界。仅整批非采样且有attention时，最后一层执行原packed QKV GEMM和KV准备后返回；混合采样批次及decode保持完整执行。GEMM维度和K/V计算公式保持，原融合kernel新增KV-only特化，仅启动K/V head、不生成Q。所有先前层仍完整执行。

Framework的采样语义决定裁剪边界，SAVE捕获已裁剪的整段图，LOAD沿原GraphManager恢复；配置与退出边界进入原归档/资源合同，不新增调度或持久化分支。192×2 FA3图kernel节点841→831，FA2页尾图905→894。

沿用[QKV准备融合配置](2026-12-07-prefill-qkv-fusion.md)：Qwen3-32B BF16、GPU4–7、TP4/C64、64个不同2048-token prompt各生成32 token，greedy/ignore EOS，context4096/page16/chunk128，固定240物理KV组、24576 MiB预算。两组同候选源码，仅切换末层裁剪；所有已有优化开启。单请求预热并清缓存后，各测一次LOAD；h20单调时钟记录Popen→Ready与同步生成API入口→返回。

## LOAD 结果

| 指标 | QKV融合基线 | 累计末层裁剪 |
| --- | ---: | ---: |
| 输出吞吐 token/s | 85.150 | 86.046 |
| 整批生成 s | 24.052 | 23.801 |
| 进程→Ready s | 18.670 | 19.141 |
| 请求后NVML MiB/卡 | 24447 | 24445 |

两组完整输入输出、decode batch分布和执行统计一致；每rank仍有12个prefill图、727次重放、124592个图内prefill token。前缀命中/抢占/接纳延后均为0/0/627，KV峰值同为7680 MiB/卡。SAVE单列：启动22.010s、整作业49.225s。

## 验证与证据

133项CPU检查通过：真实小模型连续非采样批次后，所有层KV逐位一致，随后混合采样与decode输出逐位一致；同时确认非采样时末层attention/MLP不执行、混合采样时正常执行。GPU局部检查覆盖1/16/80/191/192行、非连续写槽、position4095及65536-element token stride，KV-only与原融合kernel的整个interleaved backing逐位一致，包含未写区域。

新SAVE及两LOAD完整64×32 token与既有fixture精确一致；两LOAD各28个decode图数值检查、零capture、EOS和清缓存复用通过，无失败重测。94份生产源码与实测冻结快照一致，Runtime v4及BLAS二进制前后hash一致。

- 驱动：[run_prefill_kv_only.py](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_prefill_kv_only.py)；局部检查：[probe_prefill_kv_only.py](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/probe_prefill_kv_only.py)。服务器`/home/kanascale/Ember/experiments/runs/prefill-kv-only-20261207/`经原链接落在data盘；本地`experiments/results/prefill-kv-only-20261207/evidence/`保存比较、命令、版本、局部检查、三组输出、归档元数据及清理记录。
- 本地基线`70450d2`加累计未提交改动，本轮7份生产文件增量。前轮源码包SHA256 `b9c95dc32b2d8b2e1626d2257cc7fde396cae704b8ba9d901660d7a98604216c`；候选`candidate.tar.gz`为`350d480535af7702aae38500494f0b80b55f90987d381abf88c7c2e9775be6a8`；证据包`256d6e586c9150584c54f76ba0b3aff9735d093ff31cb116022d2a27899d69b0`。服务器原工作区未覆盖，其HEAD/dirty状态另存证据。
- 使用已有GPU4–7预约`r_2b70e8c54e634e64992167fdf97c675d`，北京时间2026-12-07 15:00–17:00；局部检查用GPU4，模型用4–7，无新claim，任务及GPU进程清空，reserve保留。

适用说明：固定配置各一次，+1.05%为小幅吞吐趋势；启动回退0.471s未作独立归因，不能宣称LOAD启动加速或首批总时间改善。GPU逐位KV比较是局部kernel检查，全模型GPU验收比较完整token；不将CPU全层KV检查表述成全模型GPU逐位KV证据。仅裁剪整批非采样的末层，未裁剪GEMM中的Q投影或混合采样行；2 MiB为NVML快照差额，不视作已解释的资源收益。SAVE临时峰值未单测，暂停中的图恢复加速、跨rank模板与资源schema研究未恢复。
