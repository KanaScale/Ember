# 请求接纳时准备 KV：更新次数下降，但模型回退

2026-12-07：在合批与首token流水合格基线上，尝试按已批准预算提前分配请求KV页。各一次LOAD吞吐 **101.098→93.134 token/s（−7.88%）**，decode尾部延迟明显增加。已撤回本次实现，保留冻结源码、测试与记录；主线仍为首token流水合格版本。

## 假设与实现

上轮浅队列有222次被KV映射增量挡住，但不能据次数判断耗时。本轮假设：接纳逻辑已按请求最大长度计入物理预算，可以对没有共享前缀的新请求一次分配所需页，把逐chunk资源准备集中到接纳时，减少执行中间的映射增量。

候选仅在预算模式下，为无共享前缀请求分配`ceil(capacity_tokens/page_size)`页；前缀命中沿用原路径，未产生的KV不发布、attention仅读取已执行范围。保持原完成围栏、COW与映射生命周期，没有恢复失败的深队列，也没有新增图或设备资源合同。开关属于运行时页分配策略，原合格归档可直接LOAD。

## 配置与结果

沿用Qwen3-32B BF16、H20 GPU4–7、TP4/C64、64个不同2048-token输入各输出32；context4096/page16/chunk128，逻辑KV262144、物理KV固定240组/7680 MiB、设备预算24576 MiB。此前累计优化、跨请求合批和首tokenrelay均开启。同一候选源码、同一合批归档，仅切换接纳预备，各一次LOAD，无新SAVE。

服务器单调时钟记录进程至Ready、同步生成API入口至返回（含tokenization/调度）；预热与诊断在正式计时外。`perf_counter`记录64×31=1984个token发布间隔，采用nearest-rank分位数。

| 指标 | 合格基线 | 接纳时准备KV |
|---|---:|---:|
| 吞吐 token/s | 101.098 | 93.134（−7.88%） |
| 整批生成 s | 20.258 | 21.990 |
| LOAD进程至Ready s | 20.443 | 19.699 |
| 请求后NVML MiB/卡 | 24555 | 24555 |
| 平均TTFT ms | 16744.720 | 17595.433 |
| decode平均间隔 ms | 35.162 | 80.749 |
| decode P50间隔 ms | 40.526 | 39.777 |
| decode P95间隔 ms | 51.089 | 590.754 |
| decode P99/最大间隔 ms | 60.535 | 1197.048 |

160项CPU通过，覆盖已有预算接纳/前缀/COW/物理组回收，并检查提前分配不发布未写入KV、attention不读取未来页、共享部分前缀保留原COW。两LOAD完整64×32输出与既有fixture相同、各28个decode图检查通过、每rank零capture，EOS/缓存复用通过。

## 发生了什么

正式64请求提前分配8320页；两组prefix命中/抢占均0，接纳延迟计数同256、正式decode总量同1984，prefill含预热均133120 token，KV峰值均7680 MiB。请求结束时显存相同。

代表rank含预热/清理的KV更新命令244→4，实际commit/release组数均243/243；主机累计更新耗时0.191→0.117s，只少0.073s。这里在原围栏之后计时，没有新增CUDA同步。减少调用次数没有省掉逐组驱动操作。

更关键的是页分配与调度形状发生耦合：原Scheduler根据当前持有页和可用页裁剪chunk；提前分配改变这一可用量，即使chunk上限仍128，实际切分也会变化。每rank含预热prefill批次410→327，图重放357→242，未命中图的批次53→85，图覆盖token124432→118144；80×5页尾图116→0次，512×4图221→227次。decode batch分布也改变。执行总量相同，但更多prefill走eager，不能当作相同执行序列下的纯映射成本消融。

结论：本次预备策略节省的直接映射开销很小，同时破坏了已经取得收益的图覆盖和调度节奏，整体验收失败。已恢复五份生产增量、测量入口及本轮专用测试；94份生产源码与`prefill-relay-20261207/candidate-v3.tar.gz`再次一致，专用测试留在冻结包中。后续优先研究保持调度形状的准备方式，或把剩余采样prefill执行纳入持久化图；不继续仅围绕映射次数、队列深度调参。

## 证据与版本

- [实验驱动](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_kv_admission.py)使用实验目录中的冻结候选。[comparison.json](../../experiments/results/kv-admission-20261207/evidence/comparison.json)、[工作量和形状核验](../../experiments/results/kv-admission-20261207/evidence/workload-check.json)、[CPU记录](../../experiments/results/kv-admission-20261207/evidence/cpu-tests.log)、[清理记录](../../experiments/results/kv-admission-20261207/evidence/cleanup.json)。
- 服务器目录`/home/kanascale/Ember/experiments/runs/kv-admission-20261207`，通过原符号链接落data盘；原dirty checkout `5d244af`未覆盖。本地基线`70450d2`上此前累计成果保持未提交。
- 合格基线包SHA256 `7548520a963a7d62ffc4c55bee072872e3ec82e889669b77fb3bb948165195c4`；候选`candidate.tar.gz` SHA256 `b5005011d9844e7552cde9fff4376b6209c9ae2783726311313913903c51f365`，增改CLI、Scheduler、TPConfig、engine及worker五份生产文件。Runtime v4/BLAS二进制前后hash一致，见`identity.json`。
- 轻量证据包SHA256 `e6797b7225382471091afb4b7e0b8ba89dfab030257bd9fd96639e414ddf1c0d`。
- 使用已有GPU4–7预约`r_328931e8913148d0801ba0816b2d0b3b`（北京时间18:00–20:00）；无新claim，GPU任务清空，reserve保留。

适用说明：固定配置各一次LOAD的趋势；页布局、chunk切分、图覆盖和decode分布同时变化，尚未单独分离其各自耗时贡献。KV计时是代表rank主机调用时间，并非完整GPU影响或性能上限；请求后显存和KV峰值相同，不意味着提前分配的早期驻留曲线相同。decode指标包含执行、调度和发布；结论只否定本次提前逻辑分配方案，不否定保持执行形状的资源预备或其他流水设计。
