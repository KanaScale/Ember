# 跨请求合批与流水联合调度

2026-12-07：在末层裁剪合格基线上累计实现，无待执行decode时放大prefill合批，有decode时恢复原预算。各一次LOAD吞吐 **85.827→98.344 token/s（+14.58%）**，整批少3.037s。保留`--coalesce-prefill`，默认关闭，开启需新SAVE。

## 实现与对照

假设：此前GEMM/TP分块损失执行效率，较大跨请求GEMM配合已有准备流水可以减少批次与提交次数。Scheduler只合并已经接纳的请求，不等待凑批；单请求chunk仍128。没有ready decode（包括设备token relay）时，token预算192→512，相当于4个完整chunk；有decode则保持192、decode优先和原公平轮转。

Framework统一声明512行输入、activation及通信容量；原PrefillGraphs增加256×2、384×3、512×4双槽图，SAVE完成捕获与持久化，LOAD恢复绑定。capture诊断KV映射随seed扩至32块。沿用CPU一步前瞻、worker准备、独立prefill/decode执行和原完成event/VMM/COW边界。

Qwen3-32B BF16、H20 GPU4–7、TP4/C64、64个不同2048-token输入各输出32、greedy/ignore EOS；context4096、page16、chunk128，逻辑KV262144 token、物理KV固定240组/7680 MiB、设备预算24576 MiB。既有资源、权重布局、prefill/decode并发、权重加载流水、worker准备、整段/页尾图、QKV融合及末层裁剪全部开启。

两组使用同一候选源码，仅切换`coalesce_prefill`：关闭加载末层裁剪原合格归档，开启加载本轮新SAVE归档。均启用相同逐请求计时；各一轮，不重测。服务器单调时钟计量进程启动至Ready、同步生成API入口至返回（含tokenization/调度）；单请求预热与诊断均在正式计时外。

## LOAD吞吐与资源

| 指标 | 关闭合批 | 开启合批 | 变化 |
|---|---:|---:|---:|
| 吞吐 token/s | 85.827 | 98.344 | +14.58% |
| 整批生成 s | 23.862 | 20.825 | −3.037 |
| 进程至Ready s | 19.344 | 19.986 | +0.642 |
| 请求后NVML MiB/卡 | 24445 | 24555 | +110 |
| 平均TTFT s | 20.045 | 17.021 | −3.024 |

SAVE单列：进程至Ready22.544s，整个验证进程46.773s；SAVE不参与吞吐比较。

## Decode等待检查

同机`perf_counter`记录每个请求token发布时刻，正式64×31=1984个相邻token间隔；分位数采用nearest-rank。

| token间隔 | 关闭合批 ms | 开启合批 ms | 变化 |
|---|---:|---:|---:|
| 平均 | 43.446 | 43.763 | +0.317（+0.73%） |
| P50 | 38.891 | 37.417 | −1.474 |
| P95 | 79.962 | 87.985 | +8.023（+10.03%） |
| P99 | 118.589 | 113.991 | −4.597 |
| 最大 | 151.829 | 148.879 | −2.950 |

平均基本持平，P95有可见增加，P99/最大值下降；每请求平均TPOT的P95也从59.762降至58.737ms。因此有局部分位延迟代价，没有观察到平均及最坏间隔整体恶化。

## 验证与解释

144项CPU通过，包含真实/设备引用decode优先、无需凑批、公平轮转、归档身份、图seed容量及页压力输出oracle。首版测试因旧用例使用两个完全相同prompt、触发既有前缀去重而失败；在冻结原基线复现后改成不同prompt，原预算断言保留，失败日志单独保留，未启动额外GPU测量。

新SAVE和两LOAD的64×32完整输出与既有fixture相同，28个decode图检查通过；两LOAD各rank零capture，EOS/缓存复用通过。正式decode总量均1984，prefill含预热均133120 token，prefix命中/抢占均0，KV峰值均7680 MiB/卡。

含预热的每rank prefill批次781→410、worker命令843→472；512×4图实际重放221次，prefill图数12→18。原192×2重放590次变为0，大图替代了主体小批执行；图覆盖token124592→124432基本相同。并发迭代94→86、联合异步提交46→40，decode batch分布随请求完成顺序变化。证据支持较大合批减少执行/提交次数并改善实际模型效率，后续优先研究P95对应的调度阶段。

## 证据与版本

- 入口：[实验驱动](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_prefill_coalescing.py)、[模型测量](../../experiments/compare_c64_stock_load.py)。原始[comparison.json](../../experiments/results/prefill-coalescing-20261207/evidence/comparison.json)、[CPU记录](../../experiments/results/prefill-coalescing-20261207/evidence/cpu-tests.log)、[清理记录](../../experiments/results/prefill-coalescing-20261207/evidence/cleanup.json)与逐请求记录已下载。
- 服务器根目录：`/home/kanascale/Ember/experiments/runs/prefill-coalescing-20261207`，实际落在`/data/nvme2/kanascale/Ember/experiments/runs/`。候选及归档留原路径。
- 合格基线：`prefill-kv-only-20261207/candidate.tar.gz`，SHA256 `350d480535af7702aae38500494f0b80b55f90987d381abf88c7c2e9775be6a8`。当前94份生产源码只增改7份，与`candidate-v2.tar.gz` LF规范化一致；候选包SHA256 `6b90bcf1111e2985cebc4f8a6aaa0ff94cd65bcf71bfe7e00ead548841ec4de9`。
- 轻量证据包SHA256 `fc20378cb88a3ffad1a12c8d8c9adef9ea695791f67ab8cd0c470e9d88c06bcc`；旧失败候选和旧测试复现日志保留。Runtime v4/BLAS原二进制前后hash一致，详细身份在`identity.json`。
- 本地提交基线`70450d2`上累计未提交；服务器原checkout仍为dirty `5d244af`，实验在冻结目录执行。使用已有18:00–20:00有效reserve，无新claim；GPU作业清空，未取消reserve。

适用说明：固定C64突发负载、各一次LOAD的趋势；测得的是服务器token发布间隔，包含调度、执行与回收，不是独立GPU排队时间或客户端网络延迟。没有设置硬延迟SLO，不能将P95上升解释为完全无等待代价；未验证连续到达/混合长度负载。收益包含较大GEMM、批次/RPC减少及完成顺序变化，不全部归因GPU kernel重叠；新增256×2/384×3图已SAVE/LOAD但本轮无请求期重放，完整输出相同不代表所有BF16中间值逐位相同。
