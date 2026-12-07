# Schema 驱动的 KV 物理页组紧凑分配

结论：在现有连续 slab 弹性 KV、在途前缀复用和 workspace 优化上累计保留。Qwen3-32B 连续保留 16 组前缀后，同样 2080 个有效缓存页，实际显存每卡再少 **1216 MiB（1.1875 GiB）**，四卡合计 **4.75 GiB**；单次 LOAD 吞吐 118.734→122.383 token/s（+3.07%）。

## 问题与实现

旧 FIFO 空闲页队列将释放页放在队尾。请求与 COW 私有页释放后，已有 32 MiB 物理组留下空洞；后续请求继续打开新组，少量长期 prefix 页使旧组无法回收。schema 已明确每组逻辑页数、物理字节数、引用寿命及固定 VA，因此优先解决这部分可归因的驻留浪费。

新增 `PackedFreePages`，优先填已有活页组的空位，再打开完全空闲的组；group0 常驻且优先使用。组与组内页均用位图选择，分配不扫描全量页、不搬迁存活 KV。`BlockAllocator.configure_residency` 在接纳请求前按已协商 schema 的 `blocks_per_group` 绑定策略；页回收仍由原请求/prefix/COW 引用归零驱动。原非弹性路径保持 FIFO，弹性路径自动使用新策略，无新增开关。

`KVResidencyPlan` 合同版本 3 增加 `allocation_policy=pack-live-physical-groups-v1`，沿用原 ExecutionResources/digest 和 SAVE/LOAD；物理布局仍为 token-major 连续 slab。生产差异仅 `kv_page_pool.py`、`kv_cache.py`、`kv_residency.py`、`tp_engine.py`。

## 一次针对性实验

假设：紧凑分配可在相同缓存内容下减少驻留组数和物理提交次数。主要变量仅空闲页分配策略；两组均保留已有全部启用优化。Qwen3-32B BF16 TP4，h20 GPU4–7，context4096/max batch64、page16/chunk128、4993 逻辑页、79872 可用 KV token；FlashInfer 非 fused fastpath、elastic KV。

预热 C4 后清缓存；正式单次 workload 为 16 波，每波 4 条相同的 2048-token 输入、每条输出 32 token。波间保留 prefix，16 波首 token 各异；之后回访首/末波并 trim。两组各新 SAVE/LOAD 一次，正式性能取 LOAD。服务器 monotonic 累计 16 次 `generate_many` 完成时间；每波完成后的 KV 采样、回访和 trim 不进入吞吐计时。

| LOAD 指标 | 原 FIFO | 新紧凑分配 |
| --- | ---: | ---: |
| 第16波后 NVML MiB/卡 | 20211 | 18995 |
| 第16波后物理 KV MiB/卡 | 3328 | 2112 |
| 第16波后驻留组数 | 104 | 66 |
| 有效缓存页 / KV 内容 MiB/卡 | 2080 / 2080 | 2080 / 2080 |
| 未被有效缓存页使用的物理容量 MiB/卡 | 1248 | 32 |
| 提交组计数（含预热，至第16波） | 112 | 71 |
| 吞吐 token/s | 118.734 | 122.383 |
| 16波生成耗时 s | 17.248579 | 16.734293 |
| 进程→Ready s | 18.378754 | 18.613434 |
| API 构造 s | 18.322110 | 18.557458 |
| trim 后 NVML / KV MiB/卡 | 16915 / 32 | 16915 / 32 |

归因：物理 KV 减少 1216 MiB（36.54%），与实际 NVML 差额逐卡相等；其他资源账目和 trim 后显存相同。相同有效页下，组内闲置容量从1248降至32 MiB，说明收益来自减少物理组碎片。两组 prefix 复用均81872 token、COW均48次、缓存驱逐/请求重算均0；节省没有依赖丢弃前缀或改变模型精度。提交组数减少36.61%，与本次吞吐改善方向一致；启动慢0.235s，记录为基本相同量级。

## 验证与证据

123 项远端 CPU 检查通过，新增活组空位优先、COW源pin与1000次随机分配/回收检查。四组 SAVE/LOAD 的全部 2048 个正式输出 token 及256个回访输出 token 跨版本逐位一致；首/末缓存回访均命中16376 token。四 rank LOAD 零capture、每波物理账目一致、trim 均仅剩group0。

基线冻结于 `current-stock-refresh-20261206/source`，候选为 `kv-packing-20261206/source`；沿用 Runtime v4、原 Qwen3-32B 权重及已核验 FlashInfer 0.7.4。完整源码/运行库身份见 `identity.json`，验收见 `acceptance.json`。源码 tar SHA256：`1a40ffbbc2559c3d720f4f6f8a51a4f28e3c77bb395f6cf031e808a5f489969f`；证据包 SHA256：`176bb5fd51910aebf251f182206ac46dad05a18639a4239c7ef769585380146c`。

服务器目录 `experiments/runs/kv-packing-20261206/`，本地目录 `experiments/results/kv-packing-20261206/`。入口 `run_prefix_refresh_validation.py --previous-source …/current-stock-refresh-20261206/source --model-check kv_packing_model_check.py`。GPU作业清空；claim `c_c5a60afaa4794ce2af4740170b75ae7a` 于北京时间13:12释放；14–18、20–22预约保留。

适用说明：本次固定模型/配置、连续保留前缀的单次 workload；16波是一次请求序列，不是16轮重复测量。+3.07%只作为本次吞吐趋势，未做驱动耗时归因或稳定性统计；NVML为完成后快照，不是整段峰值。无本轮 SGLang 对比，不能将此前单批130.328 token/s与本次吞吐直接比较，也不把4.75 GiB外推至所有请求模式。策略避免新碎片，不压实已存活页；其他模型、回收压力和不同并发的GPU收益待验。合同版本变化要求新SAVE；`elastic_kv`仍需显式开启。
