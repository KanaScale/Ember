# 前缀复用修复后：当前 Ember 与原始 SGLang + Foundry

结论：本轮重新测量两边，Ember吞吐高42.52%，进程启动短42.86%，请求后每卡显存少8.16–8.86 GiB。SAVE/LOAD、预热/正式及跨引擎4×32输出token全部一致。

配置：Qwen3-32B BF16、h20 GPU4–7、TP4、context4096、max batch64、bucket1/2/4/8/16/32/64、page16/chunk128、79872可用KV token（含padding共4993页）。C4，四条相同2048-token prompt，每条输出32 token，greedy/ignore EOS。两边原生前缀缓存开启，每批前清空；Ember累计保留workspace共享、自动KV、整数工作区定容、连续slab弹性KV及在途前缀复用。

两边各一次新SAVE/LOAD；LOAD预热一次，清缓存后正式请求一次。全部时间由服务器单调时钟采集，不启用归因插桩；SAVE准备不计LOAD启动。

| LOAD指标 | 原始SGLang + Foundry | 当前Ember |
| --- | ---: | ---: |
| 吞吐 token/s | 91.444 | 130.328 |
| 整批128输出token完成 s | 1.399757 | 0.982137 |
| 进程→Ready s | 31.613341 | 18.064322 |
| API构造→Ready s | 22.457418 | 18.006933 |
| 预热清缓存后NVML MiB/卡 | 26046 / 26190 / 26190 / 25470 | 16915 ×4 |
| 正式请求后NVML MiB/卡 | 26070 / 26214 / 26214 / 25494 | 17139 ×4 |
| 再次清缓存后NVML MiB/卡 | 26046 / 26190 / 26190 / 25470 | 16915 ×4 |

GPU按4/5/6/7顺序列出。请求后每卡节省8355–9075 MiB；清缓存后节省8555–9275 MiB（8.35–9.06 GiB）。API初始化短19.82%。Ember KV请求后及provider累计峰值均256 MiB，trim后32 MiB。SGLang本批cached_tokens仍为0/1920/2032/2032。

归因（只读复核，无新增GPU实验）：

- **显存**：SG全容量KV含padding为4993 MiB/rank，Ember请求后实际驻留256 MiB，资源账目差4737 MiB（4.63 GiB），约为总NVML差额的52–57%；这是schema生命周期合同与VMM provider共同实现的按需驻留。前缀复用消融再省192 MiB已包含其中，不重复相加。SG Qwen3共享float workspace为512 MiB，Ember为128 MiB，声明差384 MiB；Ember内部独占→共享的896 MiB是另一对照口径。整数工作区定容历史消融另确认少60 MiB。扣除KV资源差额后的3618–4338 MiB包含workspace和其他框架/Runtime分配。
- **吞吐**：同Ember消融中，前缀复用跳过5117个token，prefill RPC45→17、耗时少0.904s，decode RPC45→32、耗时少0.103s，吞吐+96.17%；这是调度优化的直接证据。当前SG命中5984 token，较Ember消融命中5117更多，跨框架优势应继续从batch组织、算子/通信执行及API调度效率解释；Ember行并行GEMM直接写通信buffer是已有机制差异。schema相关连续slab优化此前将映射代价从相对常驻−3.67%降至−0.21%，作用是保留显存收益并收窄速度代价；本轮相同可用KV容量，自动扩容的历史消除重算收益单独归账。
- **启动**：总计短13.549s，其中API构造前SG9.155923s、Ember0.057389s，差9.098534s，占总差额67.15%；API内部另差4.450485s。主要证据指向入口导入/构造前准备与初始化组织。SG原Foundry本轮每rank图恢复约53ms，Ember记录graph_build约79–102ms；启动优势落在整体框架生命周期，未显示schema或更快底层图构建的直接贡献。

身份与验证：本轮无生产代码改动，80份Ember源码与已通过120项CPU和模型验证的`prefix-refresh-20261206/source`逐文件一致，Runtime为合格v4。SGLang固定原始commit `b8eab207d843333be3a5a6739678dd59fe47e89a`，Foundry原始0.1.0rc5 wheel，沿用Custom AR关闭/Torch Symm开启及FlashInfer allreduce fusion关闭的原pins；SGLang进程没有Ember源码或Runtime路径。原SG/Foundry文件哈希、wheel RECORD前后通过，共用FlashInfer 0.7.4匹配安装RECORD。实际输入IDs和79872-token容量一致；SG四rank各恢复7图，Ember LOAD零capture；各组重复性及跨引擎完整输出一致。

证据：服务器`experiments/runs/current-stock-refresh-20261206/`保留四次运行、新归档、配置、身份、验收及清理状态；本地`experiments/results/current-stock-refresh-20261206/`保存精简证据。源包沿用`prefix-refresh-20261206/source-v1.tar.gz`，SHA256 `8aa8e9de5acb0af390322b48175bb21ef77bdb008391b6830152723588d675ad`；本轮证据包SHA256 `cf2e6e087c682a1586b69ecc2f3faa1612f215956495e59d01ef38d6e729a8f0`。GPU4–7已清空，无claim；北京时间2026-12-06 10:00–13:00预约`r_196bc402728349f6b0b208a1b6f60459`保留。修复归因见[在途前缀复用](2026-12-06-prefix-refresh.md)，修复前跨框架结果见[旧对照](2026-12-06-current-stock-long-comparison.md)。

适用说明：本轮两边各测一次，针对四条相同长prompt；不外推无公共前缀或其他负载。吞吐包含prefill、调度与API开销，NVML为阶段快照而非整卡采样峰值；未清磁盘/JIT缓存，启动不是机器冷启动。本次未修改代码或重新做调度消融，较上一轮122.09 token/s的变化不计作新增优化收益；整体差额包含框架、kernel、调度和Runtime差异，不能全部归给schema。资源字节差与NVML不逐项等同，384 MiB为workspace声明差额、60 MiB为历史Ember内部消融，不能直接凑成完整NVML归账；剩余分配、跨框架吞吐及API内部启动尚未做逐项消融。前缀减少192 MiB与VMM节省存在重叠，历史收益不可累加；rank内部阶段存在嵌套与并行，不能求和当端到端收益，图构建计时也不是统一kernel集合的微基准。
