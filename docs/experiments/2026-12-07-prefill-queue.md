# 连续 prefill 深度两批队列

2026-12-07：在合批和首token流水基线上，尝试将连续prefill的主机完成等待后移。各一次LOAD吞吐 **100.965→99.662 token/s（−1.29%）**，整批多0.265s，decode平均及尾部间隔上升。正确性通过，但没有收益；已撤回本次生产改动，保留冻结候选、测试与原始证据。当前主线仍为首token流水合格版本。

## 假设与实现

假设：连续非采样prefill逐批等待最新GPU执行完成，可能在图重放之间留下提交间隙；允许提前提交一批后继工作，可以用GPU stream顺序覆盖该间隙。

候选仅允许连续、非采样、已匹配持久化图的prefill进入深度两批队列。完成event双槽轮换；准备第三批前等待最老一批，保证attention双槽复用安全。输入DMA、模型执行和共享临时区仍由原prefill/compute stream的event依赖排序。遇到decode、采样、eager形状、COW复制或KV映射增量，先排空队列。运行时开关不改变归档、执行形状或设备buffer。

## LOAD对照与decode延迟

沿用Qwen3-32B BF16、H20 GPU4–7、TP4/C64、64个不同2048-token输入各输出32；context4096/page16/chunk128、逻辑KV262144 token、固定240物理组/7680 MiB、设备预算24576 MiB。此前累计优化、合批及首tokenrelay均开启。两组同一候选源码、同一合格合批归档，仅切换队列开关，各一次LOAD，无新SAVE。

服务器单调时钟记录进程至Ready及同步生成API入口至返回（含tokenization/调度），预热和诊断在正式计时外；`perf_counter`记录64×31=1984个token发布间隔，nearest-rank分位数。

| 指标 | 首token流水基线 | 加深度两批队列 |
|---|---:|---:|
| 吞吐 token/s | 100.965 | 99.662（−1.29%） |
| 整批生成 s | 20.284 | 20.549 |
| LOAD进程至Ready s | 19.687 | 20.617 |
| 请求后NVML MiB/卡 | 24555 | 24555 |
| 平均TTFT ms | 16773.534 | 16989.198 |
| decode平均间隔 ms | 35.121 | 36.722 |
| decode P50间隔 ms | 40.359 | 40.409 |
| decode P95间隔 ms | 51.446 | 58.164 |
| decode P99间隔 ms | 60.171 | 73.184 |
| decode最大间隔 ms | 60.171 | 80.877 |

平均间隔增加1.601ms（4.56%）、P95增加6.718ms（13.06%）；吞吐和延迟均未改善，显存相同。

## 验证与结论

152项CPU通过，包括队列深度、串行执行、planning槽复用、KV/COW强制边界与失败不越过完成边界。通过CPU验证后，仅在驱动增加跳过已完成CPU阶段的入口，确认生产与测试字节完全相同再进行两LOAD；没有重复GPU测量。

两LOAD完整64×32输出与既有fixture相同、各28个decode图检查通过、每rank零capture，EOS/缓存复用通过。正式decode batch分布及接纳/前缀/抢占统计相同；每rank含预热均410个prefill批次、133120 prefill token、357次prefill图重放、148个decode提交、2015个设备token直连，KV峰值同7680 MiB。

候选实际提前排入96批、最大深度2；另有222次连续图prefill被KV映射增量挡住。主机event同步总次数仍为472，其中96次改为等待最老一批，其余等待最新一批；逻辑完成数也同为472。说明本轮主要移动了等待位置，未消除大量完成边界；KV映射和双槽复用限制了排队窗口。

撤回四份生产增量、测量入口新增开关与本轮专用测试；专用测试仍完整保留在冻结候选中，实验驱动使用冻结目录。94份生产源码及测量入口恢复`prefill-relay-20261207/candidate-v3.tar.gz`合格版本。下一步若继续此方向，应先区分KV映射、规划槽/DMA复用与模型本体的实际关键路径，再考虑提交前移；暂不继续单纯加深队列。

## 证据与版本

- [实验驱动](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_prefill_queue.py)使用实验根目录下的冻结`candidate/`。本地[comparison.json](../../experiments/results/prefill-queue-20261207/evidence/comparison.json)、[工作量核验](../../experiments/results/prefill-queue-20261207/evidence/matched-work.json)、[CPU记录](../../experiments/results/prefill-queue-20261207/evidence/cpu-tests.log)、[清理记录](../../experiments/results/prefill-queue-20261207/evidence/cleanup.json)。
- 服务器根目录`/home/kanascale/Ember/experiments/runs/prefill-queue-20261207`，通过原符号链接落data盘；原dirty checkout `5d244af`保持，本地`70450d2`上既有累计成果未提交。
- 合格基线包SHA256 `7548520a963a7d62ffc4c55bee072872e3ec82e889669b77fb3bb948165195c4`。队列候选`candidate-v2.tar.gz` SHA256 `182e561ab05f969483cb20c5315bed0e73e97dea79441e742bf3d500996602f0`，生产增量仅CLI、TPConfig、worker及WorkerPipeline四份。原Runtime v4/BLAS前后hash一致，见`identity.json`。
- 轻量证据包SHA256 `67b0c8f54fbefb0766f72d8c228ae6952317810b82b21872d72899917cad8f53`。首个CPU候选也保留；GPU阶段启动前的目录比较被测试生成的`__pycache__`拦住，改为逐Python源文件hash比较通过后才启动，生产未改。
- 使用已有GPU4–7预约`r_328931e8913148d0801ba0816b2d0b3b`（北京时间18:00–20:00），无新claim、GPU任务清空、reserve保留。

适用说明：固定配置各一次LOAD的趋势，尚未单独归因吞吐/启动回退。同步次数不等于同步耗时；222次KV边界证明队列受限，不证明KV映射占据最多时间。decode指标包含执行、调度与发布，不是独立GPU排队。结论针对本次双槽/映射边界下的浅队列，不能据此否定其他负载或具有不同资源规划的GPU流水。
