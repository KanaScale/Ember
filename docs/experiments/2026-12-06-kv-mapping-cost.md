# 降低物理 KV 映射与回收成本

结论：保留连续 KV 布局，替换旧弹性 KV 内部布局。Qwen3-32B TP4 本轮吞吐59.910→62.067 token/s（+3.60%），相对同期常驻KV的差距从−3.67%缩至−0.21%；请求后每卡再少576 MiB、trim后再少224 MiB。沿用原`elastic_kv`选项及schema、workspace共享、自动容量、整数工作区定容、fastpath和SAVE/LOAD主线。

假设：旧布局把一个物理组拆为64层×K/V的128个映射，驱动权限设置与解除映射构成主要成本；将同一批token的跨层K/V放在连续区域，可降低驱动调用次数。仅改变`kv_residency.py`和`kv_vmm.py`；逻辑页引用、prefix/COW保活、worker完成边界和零初始化保持一致。

实现：底层布局改为`[token, K/V, layer, head, dim]`，原Tensor接口通过stride表达，逻辑形状仍为`[layer, token, head, dim]`。schema布局版本升为2，记录`token-kv-layer-head-dim`。每个连续slab按CUDA粒度及完整逻辑页对齐，目标32 MiB；本配置每32页组成一个slab，每slab仅一次create/map/set-access/unmap。group0常驻从256降至32 MiB；4993逻辑blocks的虚拟预留为5024 MiB。

同机单次提交/回收相同768 MiB的探针（含GPU同步）：

| 指标 | 旧弹性KV | 新弹性KV |
| --- | ---: | ---: |
| 每类map/set-access/unmap调用数 | 384 | 24 |
| 提交完成 ms | 30.297 | 2.191 |
| 其中set-access累计 ms | 21.454 | 1.363 |
| 回收完成 ms | 22.396 | 1.688 |

模型配置：h20 GPU4–7，Qwen3-32B BF16 TP4，max_batch64/context4096，page16/chunk128，自动KV后4993 blocks；C4、每请求2048输入/32输出。常驻、旧弹性、新弹性各一次新SAVE和LOAD；一次预热后清prefix，正式请求一次。时间由服务器单调时钟采集。

| LOAD指标 | 常驻KV | 旧弹性KV | 新弹性KV |
| --- | ---: | ---: | ---: |
| 吞吐 token/s | 62.195 | 59.910 | 62.067 |
| 请求完成 s | 2.058034 | 2.136539 | 2.062300 |
| 请求后NVML MiB/卡 | 21919 | 17947 | 17371 |
| trim后NVML MiB/卡 | 21919 | 17179 | 16955 |
| 请求后KV物理驻留 MiB/卡 | 4993 | 1024 | 448 |
| provider累计驻留峰值 MiB/卡 | 4993 | 1024 | 576 |
| trim后KV物理驻留 MiB/卡 | 4993 | 256 | 32 |
| API启动 s | 18.448590 | 18.187079 | 18.553430 |
| 进程→Ready s | 18.505463 | 18.245374 | 18.610111 |

归因：同等物理容量下，驱动调用减少16倍，提交/回收分别缩短约13.8/13.3倍；完整模型请求缩短74.24 ms。更小的物理组减少边界浪费，并能在请求结束时及时释放更多无引用页，实际请求后较常驻少4548 MiB（4.44 GiB）/卡，trim后少4964 MiB（4.85 GiB）/卡。该实现同时改变KV stride和物理粒度，模型净结果包含访存与调度边界的共同影响。

验证：117项CPU通过；GPU原地址unmap/remap与旧图重放、跨组COW精确一致；独立attention探针覆盖逻辑页1/33/257/4992和层0/63，检验最远VA及新stride。三组四rank七bucket、workspace污染、4096-token受控logits、4×32完整输出、trim后再生成逐位一致；全部LOAD零capture。GPU作业已清理，无claim，预约`r_196bc402728349f6b0b208a1b6f60459`（北京时间2026-12-06 10:00–13:00）保留。

证据：服务器`experiments/runs/kv-mapping-cost-20261206/`和`kv-mapping-model-20261206/`；本地同名`experiments/results/`保存原始包及解包结果。测量源码为model目录`source/`，tar SHA256 `887b22a1f543d2b212340cb1e14342a122b20765be6e7bb60b13ba995cb75728`；旧源码固定`elastic-kv-model-20261206/source`。沿用合格Runtime v4，其二进制、源码身份及六组命令见`identity.json`、`provenance.json`、`commands.json`，输出验收见`acceptance.json`。模型证据包SHA256 `d2ad2131c393eedc0fb098cd75eb2987414f496b2f1aec4f89218f174fb04467`，探针包`42b9729fe87ff748d0b1ae4ea3b45503a813d4e72e60b74807e7140a8f3b7ff0`。

适用说明：单模型、配置、每组一次，0.21%差距只表明本次接近常驻性能，不宣称稳定等速；吞吐含prefill和调度，启动变化不计作收益。NVML为阶段快照，provider峰值只统计自身KV物理页，不是整卡采样峰值；Torch allocated不包含外部VMM。连续布局只验证上述非fused FlashInfer路径，仍显式开启；stride/合同变化要求新SAVE。初始探针`profile.json`回收调用明细被close计数污染，保留原文件，表中采用修正复制统计后的`profile-old.json`/`profile-new.json`，不混用初始数据；未修改Foundry二进制或恢复图启动加速研究。
