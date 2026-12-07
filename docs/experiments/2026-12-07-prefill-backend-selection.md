# 图内耗时诊断与 prefill 后端选择

结论：本轮没有新增值得纳入主线的优化。GEMM算法/权重顺序局部检查无收益；固定FA2模型吞吐−0.44%，已撤回；按上下文选择FA2图为+0.45%，仅保留候选与证据。生产94份源码保持[末层裁剪合格基线](2026-12-07-prefill-kv-only.md)。

## 诊断与选择

在累计基线上执行一次Nsight诊断LOAD，用coordinator的`EMBER_C64`区间限定正式64请求。代表卡kernel累计耗时：GEMM及split-K归约18.322s、prefill attention 2.007s、all-reduce 1.882s、QKV准备0.249s。GEMM占kernel累计时间约77%；两类主要MLP GEMM就占11.252s。请求区间25.162s，kernel执行区间取并集22.202s，其余2.959s包含拷贝及主机工作。诊断与正式性能对照分开。

先检查主要GEMM：实际gate/up形状`M192/N12800/K5120`，原Torch图执行190.552µs；cuBLASLt在32MiB workspace限制下返回8个候选，最快189.880µs，基本相同。随后保持Torch后端，仅将权重物理顺序转置，gate/up 190.212→190.180µs，down 113.332→115.580µs；停止该路径，未接入生产或扩展模型实验。

再检查attention：相同192行、两请求的128/64查询、local Q/KV heads16/2、head_dim128、page16、BF16及65536元素token stride，局部图计时如下。

| 每请求上下文 | FA3 µs | FA2 µs |
| --- | ---: | ---: |
| 128 | 11.588 | 16.918 |
| 512 | 25.368 | 36.288 |
| 1024 | 42.716 | 44.412 |
| 1536 | 59.988 | 52.218 |
| 2048 | 80.754 | 67.820 |

初次只看2048上下文（FA2为67.928µs）后，实施全量FA2候选；模型回退促使补查短上下文，发现明确交叉点。第二版只为192×2形状增加两槽FA2图，两个请求上下文都≥1536时选择，其他场景保留原图。阈值/后端/布局进入原资源合同；沿原GraphManager保存与恢复，LOAD不capture，不增加调度分支或改变chunk。

## 两次模型对照

沿用Qwen3-32B BF16、GPU4–7、TP4/C64、64个不同2048-token prompt各生成32 token，greedy/ignore EOS，context4096/page16/chunk128、24576MiB预算、240物理KV组。已有流水、整段/页尾图、QKV融合及末层裁剪全部开启。每个候选新SAVE，随后基线/候选各一次LOAD；同机单调时钟记录Popen→Ready与同步生成API入口→返回，单请求预热后清缓存，诊断后置。

| 指标 | 固定FA2基线 | 固定FA2候选 | 自适应基线 | 自适应候选 |
| --- | ---: | ---: | ---: | ---: |
| 吞吐 token/s | 85.924 | 85.545 | 85.869 | 86.258 |
| 吞吐变化 | — | −0.44% | — | +0.45% |
| 整批生成 s | 23.835 | 23.941 | 23.850 | 23.743 |
| 进程→Ready s | 19.954 | 19.519 | 19.143 | 19.261 |
| 请求后NVML MiB/卡 | 24445 | 24445 | 24445 | 24471 |

固定FA2多0.106s，无吞吐收益。自适应少0.108s，但增加26MiB/卡及0.118s启动时间；本轮判断为小幅正向趋势，不足以支持新增图和切换逻辑进入主线。两份候选均保留冻结源码、归档及实验材料；生产文件和对应测试已恢复合格基线。

固定FA2的133项CPU、自适应的134项CPU通过；新增检查覆盖最短上下文阈值、独立双槽和采样排除。两次新SAVE及四次LOAD均与既有fixture完整64×32输出精确一致，各28个decode图检查通过；四次LOAD均零capture、EOS和缓存复用通过，无模型失败重测。每rank图重放727次、图内prefill token124592，执行量与batch分布一致，前缀命中/抢占/接纳延后均0/0/627；自适应图数12→14，长上下文图实际重放147次。SAVE单列：固定FA2启动21.874s/整作业49.526s，自适应22.019s/49.332s。

## 下一步与证据

继续小算子或固定后端调参的空间有限。下一优先级应是评估跨请求合批，增加GEMM有效批量、减少重复GEMM和通信次数，并让SAVE按执行形状准备图、Runtime统一恢复。该方向尚未实现；必须同时检查decode等待时间和吞吐，不能把扩大批量的收益全部归因于overlap。

- 诊断驱动与分析：`experiments/profile_c64_graphs.py`、`analyze_c64_trace.py`。服务器`experiments/runs/c64-graph-profile-20261207/`保留105MiB Nsight报告及SQLite；本地`experiments/results/c64-graph-profile-20261207/evidence/`有分析、输出、报告哈希及清理记录。
- 局部探针：`experiments/cublaslt_probe.cpp`、`probe_prefill_gemm.py`、`probe_weight_order.py`、`probe_prefill_attention_backend.py`、`probe_attention_context.py`。源码、原始结果、动态库身份和失败日志在`prefill-gemm-20261207`对应runs/results目录。
- 模型驱动：`experiments/run_prefill_fa2.py`、`run_prefill_context.py`；对应`prefill-fa2-20261207`、`prefill-context-20261207`。服务器根为`/home/kanascale/Ember/experiments/runs/`，经原链接落data盘；本地结果在`experiments/results/<名称>/evidence/`。原工作区未覆盖，HEAD/dirty及Runtime/BLAS身份另存，二进制前后哈希一致。
- 基线源码包SHA256 `350d480535af7702aae38500494f0b80b55f90987d381abf88c7c2e9775be6a8`；固定FA2候选`4e4f37d342b4cbd25ab8a8f896126b67c0eae63cd73ddf6043d10525729c56f6`；自适应候选`b620199533ae1cd7f328205098df837207ed678a039e14a5a4fbdfeaf2d13d32`。本地HEAD仍为`70450d2`加累计未提交成果。
- 四个证据包SHA256依次为：诊断`800d53b4be28ba21c5b0e087ad0357d9cf32de390f6be4e0d13d7cd25229a0dc`，局部探针`1702d89774aef8a328d8fb11d1d575caab7cfcad330af897c7694cc56b934aa2`，固定FA2`f0118f0d0210339e69aeaf36d37ac651242a478b01d832482746f1b362716f9a`，自适应`b88461d5d05e079a51e36d4418642efb3c8ca5bee26debc047a0130404787bfd`。
- 使用已有预约`r_328931e8913148d0801ba0816b2d0b3b`，北京时间2026-12-07 18:00–20:00，GPU4–7；局部探针仅GPU4。无新claim，所有本任务GPU进程清空，reserve保留。

适用说明：固定模型/配置各组单次，+0.45%未证明稳定收益；profile下计时不混入LOAD对照，kernel时间总和不是关键路径收益，无kernel区间也不等于CPU可隐藏时间。局部探针只是筛选：attention相对L2约0.0014–0.0034，未宣称逐位一致；完整模型比较最终token。首次attention探针在完成GPU测量后因plan数组无法JSON序列化而报错，转list后补测，原错误日志保留。自适应形状和阈值未推广到其他模型；未恢复已暂停的图恢复加速、跨rank模板或资源schema研究。
