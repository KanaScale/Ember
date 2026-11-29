# 新版 Foundry Graph 切换策略验证

## 问题与边界

旧版 Ember [同一 batch 序列诊断](2026-11-28-h20-ember-http-streaming.md)定位到 LOAD 的 bucket 切换调用约 3.4–4.2 ms。本轮先检查上游 `8ebf121eb0a6503da0d672eb34ba6b295bf3f7a1` 的实现：默认 LOAD 为成员各自建立 executable，显式 `FOUNDRY_ENABLE_EXEC_SHARE=1` 才在切换时改写共享 executable。优先验证现有机制，不先写自己的缓存或切换策略。

**合成实验通过：默认 LOAD 无明显的额外切换调用成本，共享 executable 有切换代价。** 不能把小图数值直接与旧版整模型的毫秒数相除，也不能据此宣称 Ember 服务已加速。

## 合成实验

脚本 [`foundry_graph_switch_probe.py`](../../experiments/foundry_graph_switch_probe.py)使用 H20 GPU 4、Torch 2.14.1、隔离的 Foundry 8ebf121。两张图分别处理 16,384 / 32,768 个 FP32 元素，包含一次 copy 和 128 次 add，共 129 个节点；SAVE 日志确认 1 个 topology group、1 个模板和 1 个成员。

独立进程按 native → SAVE → LOAD 默认 → LOAD shared 执行。每臂七轮固定序列 `1,1,2,2,1,1,2,2`；第一轮只热身，测量段各 24 次切换和 24 次重复。每轮改变输入值，并对每次输出的全部元素检查预期值，保存输出 hash；四臂 56 次检查全部通过。

服务器同机分别记录 `replay()` 调用时间，以及调用开始至 `cuda.synchronize()` 返回的时间。输入修改、同步和输出验证在各次测量之外。后者含主机提交和同步开销，**不是纯 GPU kernel 时间**；这也不是异步 serving 吞吐。

| 模式 | 重复调用 μs | 切换调用 μs | 重复至同步完成 μs | 切换至同步完成 μs |
| --- | ---: | ---: | ---: | ---: |
| Native | 3.45 | 3.54 | 167.67 | 167.53 |
| SAVE | 3.52 | 3.48 | 167.60 | 167.45 |
| LOAD 默认 | 4.70 | 4.75 | 168.85 | 168.78 |
| LOAD shared | 5.22 | 179.14 | 183.38 | 378.28 |

表中为步级中位数，仅一轮进程顺序，不提供置信区间。默认 LOAD 日志显示为成员实例化 1 个 exec；shared 日志显示实例化 0 个成员 exec，使用真实 `cuGraphExecUpdate` 并按 DAG 细化分组。因此这是实际路径对照，不只是环境变量标签。

没有测显存收益，没有扫描更多 bucket 或节点规模。默认路径已有正确性和切换开销证据，停止在合成负载上扩大参数扫描，转入现有 Ember 模型的独立进程功能验收。

完整结果与日志：[graph-switch](../../experiments/results/h20-2026-11-29-graph-switch/)。GPU claim `c_c14aa6ae2d564a83a901f3c0d2d7e7cb`，北京时间 **18:58:01–18:58:29**；四进程结束且监测为空后释放。

## Ember 整模型验收与同序列诊断

随后使用已有 Qwen3-1.7B BF16、FlashInfer decode、full prefill 和 bucket 1/2/4 验收实际模型。环境为 Torch 2.14.1+cu130、FlashInfer 0.7.4、Transformers 5.19.0，隔离 Foundry 8ebf121，`FOUNDRY_ENABLE_EXEC_SHARE=0`。未修改原 SGLang TP2/TP4 的已验收运行库。

第一轮独立 eager/native/SAVE/LOAD：每臂四组、9 请求、36 个生成 token，全部与三个 Hugging Face 参考一致；KV blocks 全部归还，Graph 三种模式均实际 replay bucket 1/2/4。这里只做功能验收，进程总时长不作为启动性能结论。

第二轮按 native → LOAD → LOAD → native 顺序运行；每臂四次重复四组请求，36 请求、144 token 全部与参考一致。剔除第一轮九个完成请求作为热身后，每臂 36 个 decode step、12 次 bucket 切换，实际 batch/bucket 序列完全一致。计时来自 h20 进程内 `perf_counter()`，取回文件后分析，无 SSH 传输计时。

| 臂 | 重复 replay 调用 μs | 切换 replay 调用 μs | 切换后采样/同步 μs | 切换 step 总计 μs |
| --- | ---: | ---: | ---: | ---: |
| Native 0 | 19.33 | 47.93 | 5208.75 | 5582.27 |
| LOAD 1 | 22.23 | 54.09 | 5218.49 | 5585.24 |
| LOAD 2 | 22.98 | 55.43 | 5215.60 | 5600.51 |
| Native 3 | 19.74 | 47.91 | 5209.25 | 5572.34 |

步级中位数显示：**当前配置没有再出现旧版本的毫秒级 LOAD bucket 切换成本，因此复用上游默认策略，停止自行实现 executable 缓存。** `sample_sync` 含采样和等待 GPU 完成，不是单个 kernel 时长。当前 full-prefill 固定组负载与旧 chunk/HTTP 负载不同，不能据此给出旧→新倍速、异步 serving 吞吐或跨框架排名。

分析入口：[`analyze_ember_bucket_profile.py`](../../experiments/analyze_ember_bucket_profile.py)；[完整结果、实际源码哈希及日志](../../experiments/results/h20-2026-11-29-ember-new-foundry/)。此轮使用格式 1 归档，后续新增的格式 2 检查不会追溯改变这些运行证据；请用新目录重新 SAVE，勿给历史归档补写当前指纹。

GPU 4 claims（北京时间）：`c_f474cdac3e8649b9af37ff90b7a0fbdb` **19:00:43–19:02:11**，`c_3fe19056f2de4d6aa24d07f588e781c6` **19:04:20–19:05:20**，均完成清理和释放。随后[归档运行库校验](2026-11-29-h20-archive-runtime-identity.md)另做了一次新格式 SAVE/LOAD 验收。
