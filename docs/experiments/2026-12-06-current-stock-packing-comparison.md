# KV 紧凑分配后：当前 Ember 与原始 SGLang + Foundry

结论：本轮重新测量两边，当前 Ember 吞吐高 **28.09%**、进程启动短 **40.05%**，请求后每卡显存少 **8.25–8.96 GiB**，四卡合计少 **34.98 GiB**。各组 SAVE/LOAD、预热/正式及跨引擎全部4×32输出token一致。

配置：Qwen3-32B BF16、h20 GPU4–7、TP4、context4096/max batch64、bucket1/2/4/8/16/32/64、page16/chunk128、79872可用KV token。C4，四条相同2048-token prompt、各32输出，greedy/ignore EOS；两边原生prefix开启、正式请求前清空。Ember累计保留workspace共享、自动KV、整数工作区定容、连续slab弹性KV、在途prefix复用及最新物理组紧凑分配。

主要变量是当前完整框架/Runtime组合。两边各一次新SAVE/LOAD；正式性能为LOAD预热一次、清缓存后请求一次。服务器单调时钟记录进程→Ready、API构造及整批生成完成；无归因插桩，SAVE准备排除在LOAD启动之外。

| LOAD指标 | 原始 SGLang + Foundry | 当前 Ember |
| --- | ---: | ---: |
| 吞吐 token/s | 92.777 | 118.834 |
| 整批128输出token完成 s | 1.379652 | 1.077135 |
| 进程→Ready s | 31.029552 | 18.601588 |
| API构造→Ready s | 21.795467 | 18.543774 |
| 预热清缓存后NVML MiB/卡 | 26046 / 26190 / 26190 / 25470 | 16915 ×4 |
| 正式请求后NVML MiB/卡 | 26070 / 26214 / 26214 / 25494 | 17043 ×4 |
| 再次清缓存后NVML MiB/卡 | 26046 / 26190 / 26190 / 25470 | 16915 ×4 |

GPU顺序为4/5/6/7。请求后分别节省9027/9171/9171/8451 MiB；API初始化短14.92%。Ember KV请求后及provider累计峰值均160 MiB，trim后32 MiB。SG本批cached_tokens为0/1920/2032/2032。

相较[上一轮同配置跨框架记录](2026-12-06-current-stock-refresh-comparison.md)，Ember请求后显存17139→17043 MiB，KV256→160 MiB，差额均为96 MiB/卡；本轮吞吐118.834，上一轮130.328 token/s，跨框架优势由42.52%收窄至28.09%。最新紧凑分配的同版本消融及连续前缀负载收益另见[独立实现验证](2026-12-06-kv-packing.md)。

SGLang隔离核验：固定原始commit `b8eab207d843333be3a5a6739678dd59fe47e89a`，原始Foundry 0.1.0rc5 wheel；原SG源码和wheel RECORD在实验前后全部匹配。SG进程的PYTHONPATH仅为`stock-load-20261204/sglang-original/python`及`stock-runtime`，实际导入文件匹配；无Ember模块、源码或Runtime加载路径。沿用原始基线Custom AR关闭、Torch Symm开启、FlashInfer allreduce fusion关闭的pins。共用FlashInfer 0.7.4的14707项安装RECORD哈希核验通过；Torch2.14.1+cu130、CUDA bindings13.5.0。

验证与身份：本轮无生产代码改动，81份生产源码与已通过123项CPU及模型验证的`kv-packing-20261206/source`逐文件匹配。Ember使用合格Runtime v4；SG四rank各恢复7图，Ember四rank LOAD零capture。四组实际输入、可用KV容量相同，所有预热/正式输出精确一致。完整身份、命令、依赖和验收见`ember-identity.json`、`stock-identity.json`、`stock-postcheck.json`、`shared-packages.json`、`acceptance.json`。

证据：服务器`experiments/runs/current-stock-packing-20261206/`，本地`experiments/results/current-stock-packing-20261206/`。沿用源包SHA256 `1a40ffbbc2559c3d720f4f6f8a51a4f28e3c77bb395f6cf031e808a5f489969f`；本轮证据包SHA256 `3e6555b0377235ac0a4581b1d974b8c757f908689c2717dfd4fa6ddf4db8059b`。入口为`run_current_stock_comparison.py --source …/source --long-context`。GPU4–7已清空；claim `c_b17562fc8e5b43c88d8f5d4e83bdc4da` 使用北京时间2026-12-06 13:25:38–13:27:46，结束后已释放；14–18、20–22预约保留。

适用说明：固定配置、每组一次，吞吐包含prefill、调度及API开销；NVML是阶段快照，启动未清磁盘/JIT缓存，不是机器冷启动。整体差距包含框架、kernel、调度、Runtime及资源策略，不能全部归给schema。本轮未做新旧Ember同期吞吐消融，跨轮130.328→118.834的原因未隔离，不直接判定为紧凑分配回退，也不重测挑优；当前单批的96 MiB节省与连续16波的1216 MiB属于不同负载。原SG的合格版本与pins保持不变，结果不代表所有SGLang配置或其他模型负载。
