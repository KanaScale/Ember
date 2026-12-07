# 长上下文 KV 物理显存按需提交与回收

后续：[连续slab降低映射/回收成本](2026-12-06-kv-mapping-cost.md)已在本实现上累积保留；下文记录首版布局及当时数据。

结论：已在原schema、workspace共享、自动KV、整数工作区定容与fastpath上实现。Qwen3-32B TP4请求后每卡少3972 MiB（3.88 GiB），清理prefix后少4740 MiB（4.63 GiB）；对应吞吐下降4.24%。保留为`elastic_kv=True` / `--elastic-kv`显式选项，默认关闭。

假设与配置：固定图引用的虚拟地址，按真实KV引用提交物理页，可以回收未使用容量。两组使用同一源码、Qwen3-32B BF16 TP4、max_batch64/context4096、page16、chunk128；原自动预算将4097 blocks补到4993 blocks。实际负载C4、每请求2048输入/32输出；只切换`elastic_kv`，各一次新SAVE/LOAD。正式LOAD在h20以单调时钟测量，预热一次、清prefix后开始请求。

| LOAD指标 | 原预分配KV | 按需物理KV |
| --- | ---: | ---: |
| 请求后NVML MiB/卡 | 21919 | 17947 |
| 清prefix后NVML MiB/卡 | 21919 | 17179 |
| KV物理驻留 MiB/卡 | 4993 | 请求后1024；清理后256 |
| 输出吞吐 token/s | 62.572 | 59.917 |
| 请求完成 s | 2.045630 | 2.136284 |
| API启动 s | 18.369718 | 18.260368 |
| 进程→Ready s | 18.425256 | 18.316998 |

实现：`KVResidencyPlan`声明虚拟容量、映射粒度、零初始化与完成域；`KVResidencyTracker`消费原BlockAllocator引用的0↔1转换，保留请求、prefix和COW复制源。worker在既有串行完成边界接收增量，使用CUDA VMM提交/解除物理映射。图租约持有固定VA和provider owner；所有kernel继续原KV tensor/view路径，SAVE/LOAD记录布局、owner及digest，恢复重新绑定当前进程物理资源。

H20最小粒度2 MiB；每层K/V分别映射，256个逻辑页组成256 MiB/rank的组。虚拟预留5 GiB/rank，group0常驻作为padding及tensor基址。无引用组自动回收；有效prefix继续持有映射。空闲时`engine.kv_memory()`查看账目，`engine.trim_kv_cache()`逐出prefix并回收；依赖`pip install -e '.[elastic-kv]'`中的官方CUDA bindings。schema账目区分虚拟storage跨度和实际resident bytes，Torch allocator指标另列。

验证：117项CPU通过；独立GPU验证原地址unmap/remap后旧图重放及跨映射组COW复制。模型四rank七bucket、workspace污染、4096-token受控prefill logits、跨组4×32完整输出及回收后再生成全部逐位一致；LOAD零capture。候选正式请求驻留从256增至1024 MiB，trim回256，再请求增长至512、再次trim回256；地址保持不变。GPU4–7已清理，无claim；北京时间2026-12-06 10:00–13:00预约`r_196bc402728349f6b0b208a1b6f60459`保留。

证据：h20 `experiments/runs/elastic-kv-20261206/`保存CPU/映射探针，`elastic-kv-model-20261206/`保存四组运行、归档、identity、provenance、acceptance及清理状态；本地同名`experiments/results/`保存源码与证据包。模型实验源码tar SHA256 `652cbde25f4de3b07c72e8b88f886472f71fa86e497007a88685d8c477e58b0c`，最终生产Python与该快照一致，之后只补测试。沿用Runtime v4：hook `e011175215eac81c15029dd6a6d4dbc8b613887adb2263494931b0784ee16adc`，ops `61afdcf610d3ef3d44835b78c794736e8e58d5e372977f02918010a5be9a72e2`。CUDA VMM地址与映射语义依据[NVIDIA Driver API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__VA.html)。

适用说明：只完成上述单模型、配置、单次对照；吞吐包含长prompt prefill，不能解释为纯decode或稳定性能排名，启动变化不计作已证实收益。NVML为明确阶段快照，不是采样峰值；Torch allocated不统计外部VMM物理页。组粒度、FIFO页分布及prefix保活会保留部分闲置页；本轮未优化映射成本、碎片或所有模型组合。当前仅开放非fused FlashInfer fastpath，使用固定外部VA、原串行worker完成协议，需新SAVE；未改Foundry二进制，未恢复图启动加速研究。
