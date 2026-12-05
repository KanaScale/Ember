# Prefix cache/COW 与 batched prefill

## 有界实现与验证计划

保持固定物理 KV tensor、原生 CUDA Graph SAVE/LOAD、统一 InitPlan 和当前合格 Runtime。不增加实验开关。前缀缓存只发布已经完成的模型计算，进程内使用，不将旧请求 KV 当作可恢复初始化状态。

实现页边界前缀树、引用计数、LRU 叶节点回收及 partial-page COW；COW 源页保活到所有 rank 完成复制。多请求 chunk 展平为一个 forward，显式各请求 RoPE positions、query/KV indptr、最后有效 token 的采样行。通信 capacity 按总 token budget 预分配，因此需要新 SAVE。

可证伪假设：共享/分叉/回收不污染其他请求的 KV；batched attention 不跨请求泄漏；LOAD capture=0；多请求同配置相对上一版顺序 chunk 获得端到端输出吞吐收益。正确性先于性能，失败不统计收益。

先做 CPU 引用计数/COW/物理slot oracle，以及小模型不同长度/已有prefix的batch对串行logits/KV对照。GPU使用用户指定0–3并取得有效分配；Qwen3-32B BF16 TP4，旧版源码冻结为2026-12-04 engine-boundaries快照，Runtime保持v4。新旧各自SAVE/LOAD，检查完整图logits、受控token、共享前缀及混合长度/压力/EOS；同一套多请求配置各测一轮，服务器monotonic计时。旧组无新实现开关或适配，收益仅归因于这一组框架改动；冷缓存和热缓存分开报告，不把缓存命中当作batched GEMM的独立收益。

参考接口：[vLLM prefix cache](https://docs.vllm.ai/en/stable/design/prefix_caching/)、[FlashInfer paged batch prefill](https://docs.flashinfer.ai/api/attention.html)。部署依赖以服务器已安装版本源码为准，不升级库。

## 实现边界

- `PrefixCache` 是页边界前缀树，保存完整页和 terminal partial 页；最长命中至少留一个 token 重新产生 logits。只在 GPU 完成后发布。缓存与请求、尚未执行的 COW copy 共用页引用计数；优先回收 LRU 叶节点，再考虑请求重算。
- 共享尾页写入前分配私有页，复制已有有效 token。源页的请求引用转为 copy pin，所有 rank 完成复制后释放。复制在 decode replay/prefill forward 前执行，不进入捕获图，不改变 KV tensor 地址。
- `PrefillExecutionPlan.batch` 一次展平 token/position/write slot，FlashInfer 使用多请求 query/KV indptr、物理页表和每请求最后页长度。投影、MLP、TP 通信不再逐请求调用；仅最终 chunk 的末行进入 LM head。Torch 后端以逐序列 SDPA 实现可移植参考，但投影/MLP 同样一次执行。
- 通信 storage 按 `max_batch + prefill_chunk_size` 总预算准备；归档身份变为 `execution_layout=batched-prefill-v1`、`restore_protocol=backend-init-plan-v3-batch-prefill`，需要新 SAVE。无新引擎/CLI 实验开关。
- LOAD 后前缀树为空；旧请求的 KV 内容不是归档初始化状态。idle 数值诊断先清空前缀元数据，再允许覆盖 KV。当前只支持单引擎固定模型生命周期，没有跨模型/跨进程 prefix 共享。

## 首轮失败与独立数值审计

首轮新 SAVE/LOAD 七 bucket 的完整 logits/历史 token 回归通过；旧组同配置 SAVE/LOAD 对照完成。新组在混合长度生成检查中停止，尚未测量新组吞吐：四个请求中 `The capital of France is` 从第三个生成 token 分叉，其他三条一致。保留首轮 `job/candidate-save` 与全部日志，不能将其标为逐 token 一致。

定位依次检查串行冷/热缓存、batch 冷/热缓存、相同 graph 下的 teacher forcing：串行冷/热完全一致，batch 冷/热一致；分叉来自 batch 形状变化，不是 prefix/COW 重写。32个受控位置的新旧 BF16 logits 最大逐位置 NRMSE 4.30%，超过原先直接对旧 BF16 的2%检查界限，因此增加独立 FP32 参考，没有直接把旧路径当作真值并放宽阈值。

独立参考使用 Transformers Qwen3、FP32 参数/计算、TF32关闭、eager attention，四卡按层放置；保持同 checkpoint 与4条固定 teacher-forced 序列。

| 相对独立 FP32，32个位置 | 原串行 prefill | 新 batched prefill |
|---|---:|---:|
| 全 logits NRMSE | 2.2042% | 1.7457% |
| 中心化 RMSE | 0.06334 | 0.06094 |
| argmax 与 FP32 一致 | 31/32 | 31/32 |
| 相同固定目标的 NLL | 0.63914 | 0.63493 |

分叉位置 FP32 的 `3555` 和 `220` logits 分别14.00526和13.99063，分差0.01463，小于该量级 BF16 的相邻间隔；原串行选3555，新batch选220。该有限样本支持近分数 BF16 分叉，未显示新路径精度退化；不证明所有输入的生成序列或任务质量不变，也未单独隔离 GEMM 与 collective 的误差贡献。

上述短样本审计后曾保留正式吞吐fixture全部32 token精确一致的检查。该检查在8并发冷缓存处再次停止；本次失败保留在 `final-job`，没有将不完整冷/热测量发布为收益。没有修改数学kernel、降低dtype或减少输出长度来绕过检查。

随后用真实 Scheduler 的分块 prefill、错开进入decode、COW及页增长，分别执行串行与batched prefill，强制相同32步历史；独立 FP32 参考扩展到完整25+31 token上下文，共8×32=256个位置：

| 相对独立 FP32，256个位置 | 串行 prefill | Batched prefill |
|---|---:|---:|
| 全 logits NRMSE | 0.9988% | 1.3482% |
| 中心化 RMSE | 0.03434 | 0.03862 |
| 最大绝对误差 | 0.3490 | 0.5833 |
| argmax 与 FP32 一致 | 240/256 | 245/256 |
| 相同旧版生成目标的 NLL | 0.59919 | 0.60278 |

完整审计说明新路径不是每个误差指标都更好，也不是bitwise稳定；两组仍在既有FP32 NRMSE≤2%、最大绝对误差≤1.0界限内。旧版生成token的NLL并非独立任务标注质量，只作为诊断保留。最终以独立FP32数值界限、CPU严格隔离/COW检查和GPU压力检查验收，不再把固定BF16 batch形状的逐token一致当成通用正确性定义。所有实际生成序列及一致性标志仍保存；性能只计完整32-token请求，不宣称通用质量或确定性排名。

## 最终验收与单轮吞吐

最终 `delivery-job` 使用上述 FP32 标准通过，未改变计算内核、精度或执行策略。67项CPU测试66通过、1因Node.js缺失跳过；包含960随机请求物理slot oracle，以及实际小型Qwen3/ResidualBackbone在混合长度、非连续页、已有prefix下的FP32 logits/KV严格对照。GPU新SAVE/LOAD七bucket的历史图/eager logits、teacher/chunk/split及32token回归通过。最终两个LOAD作业四rank均capture=0、cuda_capture=0、decode warmup=0。

吞吐配置为Qwen3-32B BF16 TP4、H20 GPU0–3、max_batch=8、max_context=64、64物理页、page16、chunk128、25输入/32输出、8个相同prompt。计时是服务器 `perf_counter` 围绕 `generate_many` 至全部返回，256个输出token/墙钟，含prefill、decode、协调器与结果解码，不是纯decode或HTTP SSE指标。预热实际执行后清空prefix元数据测冷缓存，随后测热缓存；两组各一套完整冷/热数据，不做重复择优。

| 条件 | 旧Ember token/s | 新Ember token/s | 单轮变化 | 旧→新完成时间 |
|---|---:|---:|---:|---:|
| 冷prefix | 474.487 | 743.595 | +56.72% | 539.530→344.274ms |
| 热prefix | 471.712 | 825.937 | +75.09% | 542.704→309.951ms |

新组冷缓存prefix命中0、9个chunk、1次COW；热缓存命中192token（8×24，保留最后token重算）、8个chunk、8次COW。旧组两次均9chunk、无prefix。冷缓存提升支持合批机制的实际收益，热缓存还包含prefix命中收益；没有独立拆分每项优化贡献，不外推其他prompt、并发或长上下文。新增batch路径为每迭代一个forward，chunk计数仍是逻辑请求chunk数，不等于forward数。

所有实际请求均完整生成32token，但新组冷缓存仅3/8与串行精确一致，热缓存8/8一致。最终256位置FP32审计重现上表NRMSE1.3482%、最大误差0.5833、argmax245/256。32位置混合长度NRMSE1.7457%；partial-prefix三请求KV及logits相对串行完全一致。原始完整序列、精确一致性标志和logits均保留。

独立压力作业max_batch=64、32物理页、16请求：实际生成触发6次preemption、27次prefix hit、23次COW，11/16序列与串行精确一致；之后页复用输出恢复为串行序列，4请求EOS正常，缓存清空后31个可用物理页全部归还。另以512位置teacher forcing覆盖15次preemption、14次prefix hit、8次COW；新路径相对FP32 NRMSE1.1927%、maxabs0.5585、argmax95.70%，通过同一数值界限。这支持本配置下COW/重算/页生命周期正确，未发现串请求污染，不等价于任意输入的任务质量保证。

## 启动与剩余限制

本轮启动旧17.962694s→新23.372744s（+5.410s），没有启动收益。rank0从model_storage_and_kv_ready到communication_ready由1.2445s增加到7.2373s，四rank均在约11.295s通信就绪；权重流水线5.458→4.754s，prefill准备约2.26→2.35s。额外时间主要在通信准备窗口，可能涉及初始化/同步/系统状态，但没有隔离实验，不能归因于某一个操作或声称是固定开销。

四rank native graph_build旧50.644/25.014/30.824/31.511ms，新25.839/25.411/53.212/31.476ms；最慢50.644→53.212ms，图恢复机制保持原样。max_batch8只有4个bucket，不能与历史7bucket的44ms直接排名。初轮新七bucketLOAD的17.663s只用于正确性背景，不能替换本轮较慢的启动值。

当前缓存匹配在一个页边界没有精确匹配时扫描该节点的子边；在本次小cache有效，超大分叉数还需索引优化。前缀内容只在进程内复用；尚未验证长上下文、第二个真实模型、跨迭代异步执行、开放负载服务P99或任务质量集。不新增功能开关来掩盖这些边界。

## 版本、证据与GPU清理

- 基线：服务器 `engine-boundaries-20261204/source`，由其 `source-sha256.json` 核验。最终候选 `prefix-batch-20261205/source-delivery`，359文件快照。共同git基点 `5d244af84a7161af69cad218601badfcf7c2cc32`，工作树含此前未提交成果，不能仅用commit代表运行代码。交付后只修正实验脚本一行过时注释和更新文档，Python AST与GPU快照一致。
- Runtime保持合格 `restore-native-pipeline-20261204/runtime-v4`，无重编/依赖升级。hook SHA `e011175215eac81c15029dd6a6d4dbc8b613887adb2263494931b0784ee16adc`；ops SHA `61afdcf610d3ef3d44835b78c794736e8e58d5e372977f02918010a5be9a72e2`。新旧各自新SAVE；候选后续仅改数值诊断/验收脚本，执行布局与首次SAVE一致。
- 服务器证据根 `/home/kanascale/Ember/experiments/runs/prefix-batch-20261205`；本地 `experiments/results/h20-2026-12-05-prefix-batch/evidence`。基线 `job/baseline-load/summary.json`；最终 `delivery-job/candidate-load/summary.json`、`delivery-job/dynamic/summary.json`；独立参考 `oracle-job`/`workload-job`。原始大张量留服务器，大小/SHA记录在 `raw-logits-sha256.json`。
- 首轮 `job/candidate-save`、随后 `final-job` 的精确序列失败、数值审计 `audit2-job`、FP32参考及所有调度日志全部保留；`audit-job`只有失败的前置路径核验、未运行GPU。两次停止针对不同上下文长度，之后完整审计获得新信息；没有连续盲目重跑同一失败。
- GPU按用户本轮指定0–3取得有效分配。早期短claim `c_51667cb756e0451bb0c3c3894de7b778` / `c_f1d1074a7f434356b5e250d29610a5d8` 已释放；最终直接使用有效reserve `r_569cb3a5063a45e291b3cf8d8442c5dc`（12-05北京10:00–13:00）。最后作业10:15:53–10:16:50，57.677s退出0，remaining_task_processes和gpu_processes_after均空，reserve保留。未提交或推送现有dirty工作区。
