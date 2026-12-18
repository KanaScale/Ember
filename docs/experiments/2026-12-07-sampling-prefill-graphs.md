# 采样 prefill 持久化图与首 token 流水

2026-12-07：完成实现、新SAVE及同配置两组各一次LOAD。吞吐 **101.420→100.800 token/s（−0.61%）**，decode平均/P95/P99间隔略升，没有获得收益。已撤回本次增量，保留此前合批和首token流水；冻结候选、归档与实验记录保留。

## 实现与假设

剩余采样prefill走eager，假设将其整段持久化能减少提交开销，并让图输出直接进入已有TokenRelay。候选复用192×2非采样图的两套attention规划缓冲区，新增两张包含完整末层与greedy输出的采样图；两类图共用槽位轮转，复用原GraphManager/SAVE/LOAD和私有prefill图池。有效双请求、FA3采样批次补齐至192行，padding写入保留slot0；按实际采样行切取输出，由原首token流水消费。调度、页分配和完成围栏不变。

候选入口`--sample-prefill-graphs`进入归档身份；关闭继续兼容旧归档。此次新SAVE在服务器耗时48.132s（整个脚本），进程至Ready23.733s；LOAD无需capture。实现现保存在冻结包中，生产入口已撤回。

## 配置与结果

沿用Qwen3-32B BF16、H20 GPU4–7、TP4/C64、64个不同2048-token输入各输出32、greedy/ignore EOS；context4096、page16、chunk128、逻辑KV262144、物理KV240组/7680 MiB、设备预算24576 MiB。所有此前累计优化及首token流水开启。

同一候选源码仅切换采样图，基线使用合格coalescing归档，候选使用新SAVE归档。每组一次LOAD；服务器单调时钟记录进程至Ready和同步生成API入口至返回，预热/正确性检查不计入正式生成。decode为同机记录的1984个相邻token发布间隔，分位数使用nearest-rank。

| 指标 | 首token流水基线 | 加采样图 |
|---|---:|---:|
| 吞吐 token/s | 101.420 | 100.800 |
| 整批生成 s | 20.193 | 20.317 |
| LOAD进程至Ready s | 20.072 | 19.818 |
| 请求后NVML MiB/卡 | 24555 | 24561 |
| decode平均间隔 ms | 34.972 | 36.212 |
| decode P50间隔 ms | 40.457 | 39.592 |
| decode P95间隔 ms | 50.981 | 51.369 |
| decode P99/最大间隔 ms | 59.333 | 64.434 |
| 平均TTFT ms | 16697.797 | 16758.170 |

## 验证与结论

152项CPU检查、新SAVE和两LOAD完整64×32输出与fixture一致；各LOAD的28个decode图检查、零capture、EOS和缓存复用检查通过。两组decode batch分布、接纳/前缀/抢占统计完全相同；每rank含预热均410个prefill批次、133120个prefill token、49次采样prefill异步提交、148次decode异步提交、2015个设备token直连和86个重叠迭代，KV峰值均7680 MiB。

每rank持久化prefill图18→20，重放357→393；新增采样图命中36次，原各形状图次数保持。eager批次53→17。图统计tokens124432→131344，其中新增6912行是36×192的捕获执行行数，包含padding，不能当作真实新增token覆盖。

本次排除了“图没有实际命中”和“调度变化丢失旧图覆盖”这两个解释。更多采样图命中仍未转化为吞吐收益：已有首token流水可能掩盖部分eager提交时间，192行补齐又增加计算，二者是后续需分离的因素。下一步若继续此方向，应先确认采样批次的真实CPU提交与GPU执行关键路径，再考虑减少padding或压缩图内计算；不直接扩展更多图形状。

已恢复本轮五份生产增量、测量入口及修改的测试，新增专用测试保留于冻结包；94份生产源码与此前`prefill-relay-20261207/candidate-v3.tar.gz`逐文件LF归一核对一致。

## 证据与版本

- [实验驱动](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_sampling_prefill.py)使用实验目录中的冻结候选；[comparison.json](../../experiments/results/sampling-prefill-20261207/evidence/comparison.json)、[工作量核验](../../experiments/results/sampling-prefill-20261207/evidence/matched-work.json)、[CPU检查](../../experiments/results/sampling-prefill-20261207/evidence/cpu-tests.log)、[清理记录](../../experiments/results/sampling-prefill-20261207/evidence/cleanup.json)。
- 服务器`/home/kanascale/Ember/experiments/runs/sampling-prefill-20261207`经原符号链接落data盘；原dirty checkout `5d244af`未覆盖。本地`70450d2`上的此前累计未提交成果保留。
- 基线包SHA256 `7548520a963a7d62ffc4c55bee072872e3ec82e889669b77fb3bb948165195c4`；候选`candidate-v2.tar.gz` SHA256 `eb7842240babdec56960601501d777c96bb3a047fb4e15096c68e2cafa282b76`，仅5份生产文件变化。首包未执行实验，v2修正旧单测的attention模拟对象。Runtime v4/BLAS前后hash相同，详见identity.json。
- 轻量证据包SHA256 `38dc45531670d8da158c3137e38c7f9a398732bb0a574888df0c177f648b16de`。
- 使用已有GPU4–7预约`r_328931e8913148d0801ba0816b2d0b3b`（北京时间18:00–20:00），无新claim，GPU任务已清空，reserve保留。

适用说明：固定配置各一次LOAD趋势，−0.61%不作统计显著性判断。decode间隔包含执行、调度和发布，并非纯GPU排队；尚未分离padding、算法形状及被流水掩盖的提交开销。本次结论针对双请求FA3补齐图，不否定无padding采样图或其他Framework/Runtime联合执行方案。
