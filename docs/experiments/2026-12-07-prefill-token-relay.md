# 采样 prefill 首 token 直连与流水

2026-12-07：在用户保留的跨请求合批基线上，把首token采样接入已有设备relay和CPU一步前瞻。相同配置各一次LOAD，吞吐 **98.143→101.035 token/s（+2.95%）**，整批少0.597s，显存不变。保留`--prefill-token-relay`，默认关闭；运行时策略，不改变归档身份，可直接复用合格归档。

## 假设与实现

非采样prefill和decode已有提前回执，但采样prefill仍等待GPU结果回传后才返回；联合命令也因此延迟发布前一轮decode结果。假设将首token改为设备future，可以覆盖这一CPU调度间隙，同时改善结果发布时间间隔。

Worker接到采样prefill后先回复排队回执，GPU生成的token写入原TokenRelay双槽；同命令decode占前部行、prefill样本追加在后部，共用ticket且不覆盖彼此。Scheduler把最终prompt位置登记为待完成采样，下一步decode直接使用DeviceToken。复用原`resolve_decode`处理真实token、EOS、最大长度和请求退出；结果真实完成前不发布，worker完成event仍封住VMM/COW、输入及资源复用。没有新增图、设备buffer或新的持久化分支。

## 配置与计时

Qwen3-32B BF16、H20 GPU4–7、TP4/C64、64个不同2048-token输入各输出32、greedy/ignore EOS；context4096、page16、chunk128，逻辑KV262144、物理KV固定240组/7680 MiB，设备预算24576 MiB。跨请求合批及所有此前累计优化保持开启。

同一候选源码、同一`prefill-coalescing-20261207/archive`，仅切换`--prefill-token-relay`，两组都打开逐请求计时，各一次LOAD。服务器单调时钟记录进程至Ready及同步生成API入口至返回（含tokenization/调度）；单请求预热和正确性诊断在正式计时外。此次没有图/资源变更，不重新SAVE。

| 指标 | 合批基线 | 加首token流水 | 变化 |
|---|---:|---:|---:|
| 吞吐 token/s | 98.143 | 101.035 | +2.95% |
| 整批生成 s | 20.867 | 20.270 | −0.597 |
| 进程至Ready s | 19.507 | 19.953 | +0.446 |
| 请求后NVML MiB/卡 | 24555 | 24555 | 0 |
| 平均TTFT ms | 17045.273 | 16752.869 | −292.404 |
| TTFT P95 ms | 20269.108 | 19674.223 | −594.885 |

## Decode间隔

同机`perf_counter`记录正式请求token发布时刻，共64×31=1984个相邻token间隔，nearest-rank分位数。

| token间隔 | 合批基线 ms | 加首token流水 ms |
|---|---:|---:|
| 平均 | 44.072 | 35.193 |
| P50 | 37.686 | 40.216 |
| P95 | 87.983 | 51.155 |
| P99 | 116.226 | 63.261 |
| 最大 | 144.670 | 63.261 |

平均间隔下降20.15%、P95下降41.86%，P50上升2.529ms；每请求平均TPOT的P95也从59.240降至43.514ms。平均TTFT下降，未观察到整体完成变慢来换取间隔改善。

## 验证与归因

148项CPU通过，涵盖首token即EOS、只生成一个token、页压力/重算、联合提交、两种token来源的槽位隔离及异步错误传播。两LOAD完整64×32输出与既有fixture一致、各28个decode图检查通过、每rank零capture，EOS与缓存复用检查通过。

两组正式decode batch分布、接纳/前缀/抢占统计完全相同；每rank含预热均410个prefill批次、133120 prefill token、148个decode提交、357次prefill图重放（512×4图221次），KV峰值均7680 MiB。新增49次采样prefill异步提交，设备token直连1950→2015（增加64请求及1预热的首token），联合异步回执40→86。执行形状与总量保持，收益与消除采样边界等待的假设一致。

后续仍有空间：连续非采样prefill的逐批主机完成等待，可以在明确规划槽复用及VMM依赖后尝试受限GPU排队；其次是用持久化采样尾图缩短剩余eager提交。暂不继续拆小GEMM/通信来追求重叠次数，也不据局部kernel计时扩大实验矩阵。

## 证据与版本

- [实验驱动](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_prefill_relay.py)、[测量入口](../../experiments/compare_c64_stock_load.py)；本地[comparison.json](../../experiments/results/prefill-relay-20261207/evidence/comparison.json)、[工作量核验](../../experiments/results/prefill-relay-20261207/evidence/matched-work.json)、[CPU记录](../../experiments/results/prefill-relay-20261207/evidence/cpu-tests.log)、[清理记录](../../experiments/results/prefill-relay-20261207/evidence/cleanup.json)。
- 服务器根目录`/home/kanascale/Ember/experiments/runs/prefill-relay-20261207`，仍通过原符号链接落data盘；原dirty checkout `5d244af`未覆盖，本地基线`70450d2`上累计未提交。
- 合格基线为`prefill-coalescing-20261207/candidate-v2.tar.gz`，SHA256 `6b90bcf1111e2985cebc4f8a6aaa0ff94cd65bcf71bfe7e00ead548841ec4de9`；新候选`candidate-v3.tar.gz` SHA256 `7548520a963a7d62ffc4c55bee072872e3ec82e889669b77fb3bb948165195c4`，94份生产源码中6份增量。Runtime v4/BLAS二进制前后hash一致，详细身份保存在`identity.json`。
- 证据包SHA256 `efcba90976d9e40e32be6c59b97a71e31f99f613e44bcc4dc9703081bad73f04`。首包因CRLF造成字节hash差异被阻止；统一LF后，新增首token EOS用例的同步对照错误要求必须出现decode流水，修正该前置条件后148项通过。生产逻辑未因上述两次CPU前置失败改变，旧包及日志保留，未额外运行GPU性能组。
- 使用已有GPU4–7预约`r_328931e8913148d0801ba0816b2d0b3b`（北京时间18:00–20:00）；无新claim、GPU任务清空、reserve保留。

适用说明：固定配置各一次LOAD的趋势。token间隔包含调度、执行与结果发布，改善部分来自先前decode结果更及时发布，不代表独立GPU排队缩短相同比例；P50略升，启动多0.446s未单独归因。连续到达/混合长度负载和下一候选尚未验证，本轮不把整体吞吐收益全部归因GPU kernel重叠。
