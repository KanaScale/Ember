# 当前 Ember 与原始 SGLang + Foundry：长上下文同配置对比

后续：[在途前缀复用修复](2026-12-06-prefix-refresh.md)已保留，旧/新Ember吞吐62.239→122.094 token/s；下文保留修复前的跨框架测量。

结论：Ember请求后每卡显存少7.97–8.67 GiB，进程启动缩短41.28%；本轮吞吐低30.14%。两边SAVE/LOAD与预热/正式输出一致，跨引擎4×32个token也全部一致。保留首次测量，无追加GPU重测。

假设与配置：比较当前累计优化的Ember和原始SGLang+Foundry的整体效果。h20 GPU4–7，Qwen3-32B BF16、TP4、context4096、max batch64、bucket1/2/4/8/16/32/64、page16、chunk128；两边可用KV均79872 token（含padding共4993页）。C4，四条相同2048-token prompt，各输出32 token，greedy/ignore EOS；原生前缀缓存开启，每批请求前清空。Ember开启新版32 MiB连续slab弹性KV，原workspace共享、自动KV、整数工作区定容及非fused fastpath累计保留。

两边各新SAVE和LOAD一次；LOAD预热一次、清缓存后正式请求一次。服务器单调时钟记录Popen→Ready、API构造→Ready及阻塞API整批完成时间，SAVE不计入LOAD启动。

| LOAD指标 | 原始SGLang + Foundry | 当前Ember |
| --- | ---: | ---: |
| 进程→Ready s | 31.475596 | 18.483153 |
| API构造→Ready s | 21.993230 | 18.425116 |
| 输出吞吐 token/s | 89.129 | 62.264 |
| 128输出token整批完成 s | 1.436119 | 2.055762 |
| 预热清缓存后NVML MiB/卡 | 26046 / 26190 / 26190 / 25470 | 16915 ×4 |
| 正式请求后NVML MiB/卡 | 26070 / 26214 / 26214 / 25494 | 17331 ×4 |
| 再次清缓存后NVML MiB/卡 | 26046 / 26190 / 26190 / 25470 | 16915 ×4 |

GPU按4/5/6/7顺序列出。请求后每卡节省8163–8883 MiB，清缓存后节省8555–9275 MiB（8.35–9.06 GiB）；API初始化缩短16.22%。Ember实际KV请求后448 MiB、provider累计峰值576 MiB、trim后32 MiB；SGLang为全容量常驻KV。

核心解释：显存差距包含弹性KV及两套框架/Runtime的其他分配差异，不能全部归给schema。吞吐方面，SGLang本次四条请求报告`cached_tokens=[0,1920,2032,2032]`、retraction均0，在冷缓存起点仍利用了同批请求先后产生的前缀；Ember当前调度在入场时匹配前缀，已入场请求轮转prefill，不重新匹配其他在途请求新发布的前缀。这是明确的调度差异线索，后续更值得检查同批长前缀复用。上一轮同Ember源码布局消融中弹性KV仅比常驻慢0.21%，本轮30.14%跨框架差距不能直接算作VMM成本。

版本与验收：Ember的80份生产Python与上一轮`kv-mapping-model-20261206/source`逐文件一致，Runtime沿用合格v4。SGLang固定`b8eab207d843333be3a5a6739678dd59fe47e89a`干净导出源码，Foundry原始0.1.0rc5 wheel；实际导入只来自`stock-load-20261204/sglang-original/python`和`stock-runtime`，无Ember路径、优化补丁或Ember Runtime。运行前后源码/二进制哈希及wheel RECORD一致，共用FlashInfer 0.7.4也匹配安装RECORD。SG保持原pins：Custom AR关闭、Torch Symm开启、FlashInfer allreduce fusion关闭；原radix及overlap开启。SG四rank各实际恢复7图，Ember LOAD四rank零capture。实际KV容量、输入token IDs、两边各次输出和跨引擎完整输出全部核对通过。

证据：服务器`experiments/runs/current-stock-long-20261206/`保留四次运行、两组新归档、配置、身份与验收；本地`experiments/results/current-stock-long-20261206/`保存源码包与完整精简证据。入口为`run_current_stock_comparison.py --source … --long-context`及`compare_current_stock_api.py --long-context`。源码包SHA256 `2f3f25e7b09bd1dd7857b3ea9c4d8b47daf7ca1d39d368bcfd4618d367c824a9`，证据包`830cdb6c0d43ffcf6adc49f45be46d7c033e51d333b65634323367d439d6da15`。GPU4–7作业已清空，无claim；北京时间2026-12-06 10:00–13:00预约`r_196bc402728349f6b0b208a1b6f60459`保留。

适用说明：单模型、配置、每组一次；四条相同长prompt且原生前缀缓存开启，结果不能外推无公共前缀、短prompt或通用排名。两边相同chunk配置的内部调度预算、kernel和Runtime不同，未做调度消融，不能量化前缀复用占吞吐差距的比例；上述Ember入场行为来自源码审查，本轮未采集其逐请求缓存命中计数。NVML是阶段快照而非整卡峰值；吞吐含prefill、调度及API开销，不是纯decode或HTTP/SSE指标。启动未清磁盘/JIT缓存，不代表机器冷启动；本次未在测量进程追加teacher/资源污染诊断，与上一轮映射消融的显存数值不可直接拼接。冻结原始基线未追新，不将整体差异全部归因schema或图恢复。
