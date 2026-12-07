# 在途前缀复用：修复长相同prompt吞吐

结论：保留修复，原schema、连续slab弹性KV及其他优化累计保留。Qwen3-32B TP4/C4吞吐62.239→122.094 token/s（+96.17%），请求耗时减49.02%，请求后显存每卡再少192 MiB。修复前后与上一轮原始SGLang的4×32输出token全部一致。

原因：旧调度只在请求入场时匹配prefix。四条相同长prompt同时入场后，即使先行请求已经发布KV，其他在途请求仍从自己的进度重复计算。正式测量确认旧版prefill 8192 token、45次RPC、1.535s，占2.057s请求时间约75%；prefix命中为0。上一轮SGLang后续三条请求则复用了1920/2032/2032 token。

修复：`PrefixCache.generation`在新缓存节点发布时递增；chunk调度仅在缓存有新内容时为尚未完成prefill的请求重新匹配，只接入超过当前进度的已完成KV。`BlockAllocator.replace`先取得新页引用再释放旧页，继续沿用原prefix/COW引用、物理驻留tracker和worker完成边界。部分页继续COW，至少保留最后一个token执行以获得logits。decode不重新匹配，无新策略开关，生产只改`scheduler.py`、`prefix_cache.py`和`kv_cache.py`。

假设与配置：减少重复prefill可修复主要吞吐差距。h20 GPU4–7，Qwen3-32B BF16 TP4、context4096/max batch64、page16/chunk128、4993逻辑页；C4、四条相同2048-token prompt、每条32输出。旧/新源码各一次SAVE和LOAD；正式LOAD预热一次、清prefix后测一次，计时在服务器。两组共用实验脚本中的轻量RPC/调度计数器。

| LOAD指标 | 修复前 | 修复后 |
| --- | ---: | ---: |
| 吞吐 token/s | 62.239 | 122.094 |
| 整批完成 s | 2.056572 | 1.048370 |
| 实际prefill token | 8192 | 3075 |
| 新增prefix复用token | 0 | 5117 |
| prefill RPC次数 / 耗时 s | 45 / 1.535281 | 17 / 0.631183 |
| decode RPC次数 / 耗时 s | 45 / 0.462594 | 32 / 0.359494 |
| 调度计划累计耗时 s | 0.043392 | 0.042086 |
| 请求后NVML MiB/卡 | 17331 | 17139 |
| trim后NVML MiB/卡 | 16915 | 16915 |
| KV驻留峰值 / 请求后 MiB/卡 | 576 / 448 | 256 / 256 |
| 进程→Ready s | 18.113557 | 18.578562 |

归因：prefill减少5117 token（62.46%），对应RPC耗时减少0.904s，约占整批减少1.008s的90%；请求进入decode的进度更接近，decode RPC从45降至32，再节省0.103s。CPU调度时间没有增加。主要收益来自复用已完成KV、减少模型执行，不是VMM驱动进一步提速。更少的私有KV页也降低了物理驻留。上一轮同配置原始SGLang为89.129 token/s，本次修复后数值高36.99%。

验证与版本：120项CPU通过，新增在途部分页共享/COW pin、分歧前缀与压力回收重算、真实slot内容及映射引用检查。两组新SAVE/LOAD、预热/正式及跨版本完整输出一致，并与上一轮SGLang一致；四rank LOAD零capture。源码冻结于`prefix-refresh-20261206/source`，旧源码为`current-stock-long-20261206/source`；Runtime v4及模型保持原版本，完整身份见`identity.json`/`provenance.json`。源码tar SHA256 `8aa8e9de5acb0af390322b48175bb21ef77bdb008391b6830152723588d675ad`。

证据：服务器`experiments/runs/prefix-refresh-20261206/`，本地`experiments/results/prefix-refresh-20261206/`；含CPU日志、四组运行、阶段计数、原始输出与验收。证据包SHA256 `584333519dd55f60dd325c7c82bd78c0c4807b16055c75a507a0fe1643a962e7`。入口`run_prefix_refresh_validation.py`调用同一API脚本的`--long-context --profile-scheduler`。GPU4–7已清理，无claim；北京时间2026-12-06 10:00–13:00预约`r_196bc402728349f6b0b208a1b6f60459`保留。

适用说明：本次仅固定模型/配置、相同长前缀负载、每组一次；SGLang数字引用上一轮而非本轮重测，不能外推其他负载或稳定排名。RPC时间包含传输、worker及GPU完成，不是纯kernel时间；NVML为阶段快照，KV峰值仅为provider账目。启动变化不计作收益，未继续图恢复研究。修复用于原chunked prefill路径，未扩展token-step/full-prefill的调度策略；其他模型/形状及无公共前缀负载的GPU性能尚未验证。
