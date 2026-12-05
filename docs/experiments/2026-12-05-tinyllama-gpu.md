# TinyLlama 真实权重 TP4 验证：恢复通过，BF16 精度尚未验收

2026-12-05，北京时间。用户已下载 TinyLlama-1.1B-Chat-v1.0，要求实验验证。本轮没有修改引擎、Runtime、精度策略或新增引擎开关；新增三个实验入口及原始证据。**不能把本轮写成第二模型全面验收通过，也没有吞吐成绩。**

## 假设、版本及边界

主假设：共享 dense/Llama 适配器可以在真实权重上复用原生 TP4 SAVE/LOAD、prefix/COW/batched prefill。主要变量是同一新归档的 SAVE 与新进程 LOAD。执行前固定 BF16 对独立 FP32 的 NRMSE ≤ 2%、max_abs ≤ 1.0；SAVE/LOAD 完整 logits 逐位一致，LOAD 零 capture。失败即停止性能测量，后续诊断不作为性能重复轮次。

- 模型：服务器 `/home/kanascale/models/TinyLlama-1.1B-Chat-v1.0`，原始非量化 safetensors；LlamaForCausalLM，22 层、hidden 2048、32 Q heads / 4 KV heads、head_dim 64、默认 RoPE theta 10000，无 Q/K Norm。
- BF16 配置：TP4、max_batch=16、max_context=64、block_size=16、num_blocks=40、prefill_chunk_size=128、FlashInfer、optimized/decode_fastpath=True、decode_fusion=False。5 个 bucket：1/2/4/8/16；每 rank 3 个 Template。各 rank 独立完整归档，未做跨 rank 模板研究。
- TinyLlama 不具备当前 Qwen3 fused 后端的免 forward InitPlan 合同，沿用通用 warmup 路径；零 capture 不等于零 warmup。
- 固定 Runtime：`restore-native-pipeline-20261204/runtime-v4`。hook SHA256 `e011175215eac81c15029dd6a6d4dbc8b613887adb2263494931b0784ee16adc`；ops SHA256 `61afdcf610d3ef3d44835b78c794736e8e58d5e372977f02918010a5be9a72e2`。未升级依赖或覆盖服务器 dirty 工作树。
- Torch 2.14.1+cu130，Transformers 5.19.0，FlashInfer 0.7.4。当前未提交工作树冻结到实验目录：source / source-audit / source-pressure；后两者仅追加诊断脚本，模型和引擎代码一致。初始 1451 文件 SHA 清单包含历史实验源码，并非全部都参与执行。
- 独立参考：Transformers FP32 eager，TF32 禁用，不导入 Ember 模型；4 个自然语言 prompt，各贪心展开 32 步并保留完整词表 logits。主 prompt 精确 25 token；混合长度验证取四条 prompt 前 8 步。压力验证为 16 条相同 prompt，各 32 步 teacher forcing，共 512 个位置。
- 原计划在数值通过后测 25→32 的 C1 和 C8 冷/热前缀，各一次。由于精度门槛未通过，均未执行。

## 结果与失败保留

首轮 SAVE 成功创建归档，4 rank × 5 bucket 的 graph/eager logits 逐位一致。混合 prompt 检查通过，压力检查 max_abs 超过 1.0 后停止。原失败结果保持 `passed=false`，没有修改阈值或将其覆盖为通过。

| 路径 | 对独立 FP32 的 NRMSE | 最大绝对误差 | top-1 一致率 |
|---|---:|---:|---:|
| Transformers BF16，同一主 prompt 的 32 位置 | 0.89299% | 0.546919 | 30/32 |
| Ember BF16 LOAD，C1，无回收重算 | 1.01166% | 0.921919 | 29/32 |
| Ember BF16 C16，串行 prefill 调度 | 1.06923% | 1.296919 | 466/512 |
| Ember BF16 C16，batched prefill 调度 | 1.03132% | 1.296919 | 464/512 |
| Ember FP32 C16，串行 prefill 调度 | 0.00008342% | 0.000036955 | 512/512 |
| Ember FP32 C16，batched prefill 调度 | 0.00008584% | 0.000034571 | 512/512 |

BF16 最大误差位于 step=17（从 0 起）、request=15、vocab ID=29966：独立 FP32 logit=22.921919，Ember=21.625，Transformers BF16=22.375。该极值在串行与 batched prefill 都存在，不能仅归因于新 batched prefill。

为排除其他解释，追加两项有界诊断，均不测吞吐：

1. **模型与权重审计。** Ember 原生 TP4 FP32、未融合 Torch 路径，在四条 prompt 的指定位置（包括最差位置）对独立参考检查；最大误差 2.77e-5，NRMSE 最大 1.35e-6，全部通过预先固定的 FP32 NRMSE≤1e-4/max_abs≤0.002 门槛。
2. **压力与持久化隔离。** 原 BF16 归档 LOAD 的 C16 serial/batch 完整 logits 与 SAVE 逐位一致，5 bucket 的 graph/eager 检查与 SAVE 一致，四 rank capture_calls/cuda_capture_calls 全为 0。同一 16 请求调度改用 FP32，串行和 batched 路径均对独立 FP32 通过。各路径实际触发 20 次回收重算、4 次 COW、15 次 prefix hit，结束清空前缀后全部 39 个可用页归还。

这些证据支持：本样例的模型结构/权重分片、调度页映射和 SAVE/LOAD 没有引入被检测到的错误；**BF16 优化执行路径仍有超过原定标准的数值差距，具体算子来源未定位，不能直接宣称是正常误差或精度无损。** FP32 压力通过并不能单独证明 BF16 的 FlashInfer/融合/归约实现全部正确。

压力验证使用实际 Scheduler 和 worker 模型执行的受控 teacher forcing。首轮在其后之前停止，原计划的自由生成序列、coordinator 多请求 API、EOS/复用验收及正式吞吐尚未完成，不能将 teacher-forced 通过等同完整服务验收。

## 诊断运行中的启动计时

时间来自 h20 进程内 `perf_counter` / Runtime 原生计时，不以 SSH 消息到达时间计算：

- 首次 SAVE 启动 **76.989158 s**，含新的 head_dim=64 FlashInfer JIT；不能当作暖缓存 SAVE 基线。
- BF16 LOAD 启动 **11.511693 s**。此为诊断实测，尚非精度验收后的性能结论。
- 四 rank 原生 graph_build：**16.447 / 16.795 / 20.812 / 21.755 ms**。
- 最慢完整 graph materialize **906.648 ms**，其中 warmup 约 **880.635 ms**；原生构图已与 warmup 重叠，不能将 21.755 ms 当作全部图准备时间。
- 没有同期 SGLang 对照，不能与 Qwen3-32B 历史成绩计算加速比；也不能把首次编译与缓存命中差异全归为 Persistence 收益。

SAVE 日志有 CUDA attr 11 查询 `CUDA_ERROR_INVALID_VALUE`，记录同时说明无 kernel 缺少全部属性数据；LOAD 数值/图检查通过。该查询提示与此前 LOAD setter 失败不是同一事件，不隐去原日志。

## 分配、清理及证据

使用用户指定 GPU0–3，启动前每次查询 scheduler，复用当前有效 reservation `r_569cb3a5063a45e291b3cf8d8442c5dc`（2026-12-05 10:00–13:00 北京时间），每次确认无人占用且覆盖有界作业。无新 claim；按用户要求保留 reserve。

| 作业 | 北京时间 | 墙钟 | 退出 |
|---|---|---:|---|
| oracle + 首轮 SAVE 验收 | 11:14:20–11:15:51 | 91.098 s | 精度门槛停止，exit 1 |
| 独立 BF16/FP32 审计 | 11:17:25–11:17:41 | 15.803 s | exit 0 |
| LOAD/压力隔离 | 11:19:56–11:20:20 | 23.684 s | exit 0 |

三次作业结束后本任务/GPU 进程均清空。每次有 570 s 工作截止及 600 s 有界清理策略。本轮仅进行一次首轮正确性验收、两项不同假设的诊断，没有正式吞吐轮次。

- 本地精简证据：`experiments/results/h20-2026-12-05-tinyllama/evidence/`，54 文件 SHA256 核验通过。
- 服务器根目录：`/home/kanascale/Ember/experiments/runs/tinyllama-20261205`；包含完整 oracle/pressure logits、初始失败、三份冻结源码、新归档、分配和清理记录。`raw-evidence-sha256.json` 记录 61 份证据，`provenance.json` 保存模型文件身份及依赖版本；完整权重哈希是实验来源记录，不加入引擎启动。
- 入口：[验收](../../experiments/native_tp_llama_acceptance.py)、[独立数值审计](../../experiments/native_tp_llama_audit.py)、[压力隔离](../../experiments/native_tp_llama_pressure_audit.py)。

下一步先做固定 teacher-forcing 的层级数值定位，分别隔离 BF16 TP 归约、融合 add-RMSNorm、RoPE/attention；依据证据修正或明确数值合同，再补自由生成、EOS 和单轮吞吐。暂不迁移 Qwen3 专用融合 kernel，也不为绕过本次失败新增实验开关。
