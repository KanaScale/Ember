# 核心实验与证据索引

维护日期：2026-12-05。图恢复加速暂时停止。表中数据属于不同冻结版本，单轮结果不能视为稳定排名；每份报告保留配置、原始证据位置、身份与失败记录。

## 核心数据

| 实验 | 对照 → Ember / 新实现 | 启动计时与限制 |
| --- | --- | --- |
| [TinyLlama 原始 SGLang 对照](2026-12-05-stock-tinyllama.md)，TP4、25→32、C1 | 423.71 → 571.47 token/s；两组 32 token 相同 | API 构造 15.804526 → 11.756603s，排除外部 import；Ember 引用上一轮，非同期 A/B |
| [TinyLlama 最终精度及性能](2026-12-05-bf16-residual.md) | C1 571.47；C8 冷/热 3334.24/4038.21 token/s | API 11.756603s；native build 最大 21.610ms；完整 materialize 1.135687s，不能相加 |
| [Qwen3 原始 SGLang 对照](2026-12-04-load-engine-comparison.md)，32B TP4、25→32、C1 | 102.782 → 124.465 token/s | HTTP Popen→health 34.613 → 19.372s；历史版本，与 TinyLlama API 口径不同 |
| [Qwen3 统一恢复回归](2026-12-04-restore-unified.md) | 126.467 token/s；TPOT 7.113ms | HTTP 启动 18.064508s；各 rank native build 39.966/85.411/41.956/79.141ms；无同期 A/B |
| [Qwen3 prefix/batched prefill](2026-12-05-prefix-batched-prefill.md)，C8 | 冷 474.487→743.595；热 471.712→825.937 token/s | 启动 17.963→23.373s 回退；单轮吞吐改善不能解释为启动改善 |

输出吞吐是输出 token 数除以请求完成时间，含 prefill/调度及相应 API 或 HTTP 开销，不是纯 decode kernel 吞吐。图恢复以并行墙钟及最慢 rank 观察，不对四 rank 求和。JIT/磁盘缓存、warmup、外部 import、SAVE 准备与 LOAD 均按各报告定义区分。

旧版 SGLang 基线固定 `b8eab207d843333be3a5a6739678dd59fe47e89a` 与原始 Foundry wheel：Custom AllReduce 关闭，Torch symmetric-memory AllReduce 开启。此前含我们新适配的对照不能称为原始基线；[Qwen3 对照报告](2026-12-04-load-engine-comparison.md)同时记录了两者，应读其中原始基线部分。

## 正确性与架构

- [TinyLlama BF16 修正](2026-12-05-bf16-residual.md)：最终 FP32 残差 kernel、独立 FP32 gate、多请求、SAVE/LOAD 和冷/热近分数边界。
- [TinyLlama 首轮失败](2026-12-05-tinyllama-gpu.md)：保留 max_abs 超门槛与停止吞吐的原始结论，不以之后修复覆盖失败。
- [第二模型 CPU 适配](2026-12-05-second-model-cpu.md)：共享 dense 模型、Llama/Qwen 差异、scaled RoPE、多 EOS；CPU 证据不外推 GPU。
- [Qwen3 decode 精度审计](2026-12-04-decode-accuracy-audit.md)：数值预算、BF16 并列 argmax 与质量边界。
- [Qwen3 decode 瓶颈与优化](2026-12-04-decode-bottlenecks.md)：阶段归因、实际吞吐及历史恢复计时；恢复接口现以统一路径为准。
- [三层架构与动态 KV](2026-12-04-native-engine-boundaries.md)：初始化合同、模型适配/执行计划/图生命周期分离。
- [prefix/COW 与 batched prefill](2026-12-05-prefix-batched-prefill.md)：页引用、压力调度、批量数值验收与吞吐代价。

## 恢复策略的最终选择

合格 Qwen3 TP4 fused 后端统一采用 InitPlan、CPU 权重双缓冲、提前 module/exec 预热、逐图交接；其他后端通用 warmup。详细回归见[统一恢复](2026-12-04-restore-unified.md)。这些机制已经进入实现，但不同负载下的独立净收益仍需分别证明。

中间策略没有保留为当前开关：完整 exec 重绑定遇 CUDA INVALID_VALUE；prepared 交接未获整体启动收益；完整 CUgraph 复用正确性通过，但单轮 rank 改善不一致。提前预热消融最慢 build 92.158→51.690ms，同时启动 18.298→18.460s；不能只引用局部改善。原文与其他中间记录见[阶段归档](native-engine-history.md)。

## 原始证据与历史

原始日志、logits、模型归档和冻结源码保留在各报告指定的服务器 `experiments/runs/` 与本地 `experiments/results/`，不自动随 Git 发布。文档 ZIP 只包含公开项目记录与整理前快照，逐文件 SHA256 已核对；私有 `docs/reports/` 保持原位。

- [原生引擎阶段文档归档](native-engine-history.md)：15 份中间记录及 5 份文档快照。
- [早期实验归档](history.md)：单卡及早期集成记录。
- [跨 rank 全图绑定](2026-12-02-batch-current-binding.md)、[LOAD 与重建对照](2026-12-03-load-vs-rebuild-recovery.md)：已暂停研究的核心证据，不能归给当前原生 TP 路径。
