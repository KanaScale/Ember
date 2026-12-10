# 执行路径对齐：mixed prefill 独立预算（CPU 完成）

后续GPU结果见[C16 LOAD 对照](2026-12-08-mixed-prefill-c16.md)：吞吐+1.41%、最大间隔增加，图覆盖未变，候选继续默认0。下文保留CPU阶段的假设和实现记录。

当前实现以服务器 `/home/kanascale/Ember` 为准，在 `a91a1bc` 累积优化上新增候选调度和诊断；没有运行 GPU。95 项执行/调度 CPU 检查、30 项 benchmark CPU 检查通过。

## 问题与实现

已有 coalescing 在没有 ready decode 时允许 512 行 prefill；出现 ready decode 后退回共享 192 token 预算。decode 数量改变时，剩余 prefill 行数也随之变化，可能破坏已持久化图的精确形状。GPU 空间足够并不能自动解决这个调度限制。

新增 `TPConfig.mixed_prefill_tokens` / `--mixed-prefill-tokens`：0 保持原策略，正值在选择和保护 decode 后，单独给 prefill 分配 token 预算。要求已有独立 prefill/decode 执行存储，预算不得超过准备好的 `prefill_capacity`。不等待新请求，不改变逐请求 chunk 上限、轮转、前缀共享和 KV 分配规则。没有 ready decode 时继续沿用已有 coalescing。

图形状规则移至 CPU-only `prefill_shapes.py`，SAVE 建图、LOAD 选择和诊断共用原规则。候选只改变调度，不扩大资源或增加图，运行期预算不进入归档身份；已对当前 comparison-v2 LOAD 配置核对 0/128/256/512 的 compatibility 完全一致。

## CPU 形状验证

使用真实 Scheduler，构造已就绪 decode 加 8 个不同的 512-token prefill，chunk=128、max_batch=64。以下是合成计划，不是模型耗时。

| ready decode | 原策略 prefill | 独立预算 256 | 独立预算 512 |
|---|---|---|---|
| 1 | 128+63，形状不匹配 | 128+128，符合 256×2 图 | 128×4，符合 512×4 图 |
| 16 | 128+48，形状不匹配 | 128+128，符合 256×2 图 | 128×4，符合 512×4 图 |

CPU 测试同时验证 decode 任务选择、设备 token relay、prefill 轮转、小批立即执行、EOS、页压力下的 COW/复用/重算及输出一致。修正两处已有测试 mock：RPC 的字符串 plan 改为真实 StepPlan；模拟 KV tracker 补齐既有 reserve 接口。

## 诊断与后续入口

`profile_report().scheduling` 新增 plan_iteration 的 coordinator 墙钟耗时、最大耗时、decode/prefill 行数及批次直方图；区分 graph eligible、sampling、shape miss、backend mismatch 和 graphs disabled。关闭 profile 时不采集这些计时或直方图。实际图重放仍以 `execution.rank_final` 的 worker 统计为准。

共用 benchmark runner 新增 `--ember-mixed-prefill-tokens 256` 和 `--ember-profile`。benchmark server 正常关闭后保存 `load-evidence/final.json`，含请求指标、调度统计和 worker 最终执行统计。保留已有 baseline 版本、同机 HTTP 计时、输出校验及 GPU 分配要求。

GPU 恢复后先沿用 C16 512/128 负载，基线预算 0 与候选 256 各一次 LOAD，其余配置相同，正式跑分不开 profile。检查完整 token 输出、零 capture、吞吐、TTFT、decode 内容间隔 P95/P99/最大值和显存。异常或归因需要时另开 profile 诊断，按真实批次统计决定是否值得继续测试 512；不默认扫描预算矩阵。若形状改善没有转化为吞吐，则对相同形状拆 GPU 执行和图外准备，不能继续仅凭图命中率调参。

CPU 证据：服务器 `experiments/results/mixed-prefill-cpu-20261208/` 中的 `cpu-tests.log`、`benchmark-tests.log`、`shape-contract.json`；可用 `python -m unittest tests.test_mixed_prefill_budget tests.test_dynamic_scheduling -q` 复现纯 CPU 核心检查。

状态：已实现、CPU 已验证、GPU 未验收、收益未知；默认仍为 0。CPU 归档身份一致不等于 LOAD/GPU 正确性已验证，形状符合不等于实际重放。更大的 mixed prefill 可能增加 decode 等待；本次没有证明它是 C16 剩余差距的主要来源，也没有完成最新 SGLang/vLLM 的同形状 GPU 算子对照。规划计时不含 RPC、GPU 或 HTTP 时间，不能与重叠阶段耗时直接相加。
