# EP 本地专家 fused MoE（2026-12-11）

借鉴 vLLM/SGLang 将路由、局部专家计算和合并分层的设计，Ember 保留自己的 router、rank 分片、all-reduce、worker 与 SAVE/LOAD 图生命周期，仅使用 FlashInfer 0.7.4 的 SM90 BF16 底层 MoE 算子替换局部专家计算。现有 EP 对所有 top-k 路由执行矩阵乘法、再将非本地结果置零；新路径只计算本 rank 专家，并使用确定性两阶段合并。`--ep-fused-moe` 显式开启，进入归档身份，需新 SAVE；默认关闭。

门控权重直接以 `[local_experts, I/32, 2, 32, hidden]` 最终布局分配，checkpoint 的 up/gate 分片写入对应的交错视图；forward 只作无复制 view。没有额外的 rank 权重文件或运行期交错副本。限制在 BF16、SM90、专家宽度可被32整除、hidden 可被8整除，当前 GPU 验收为纯 TP1×EP4。

假设：消除非本地路由空算可改善真实请求速度，交错权重直接加载可控制显存与存储成本。单模型 Qwen3-30B-A3B、H20 GPU4–7、BF16/FlashInfer、batch4/context4096/KV1025块/prefill chunk128，各一次新 SAVE/LOAD。对照为已保留 EP 权重流水+InitPlan，候选仅增加 `--ep-fused-moe`，其余 tokenizer overlap、early CUDA、meta prewarm、权重读取/H2D overlap 等保持开启；权重打包关闭。计时均在 h20 同机。

| 指标 | 保留 EP | fused EP | 变化 |
|---|---:|---:|---:|
| SAVE Popen→Ready | 9.631 s | 11.326 s | +1.695 s |
| LOAD Popen→Ready | 8.125 s | 9.924 s | +1.800 s |
| LOAD Ready 显存/卡 | 19,857 MiB | 19,551 MiB | −306 MiB |
| 首次 16-token 请求 | 0.414 s | 0.177 s | −57.1% |
| 四并发各 16-token 墙钟 | 1.061 s | 0.303 s | −71.4% |
| 四并发聚合输出吞吐 | 60.33 token/s | 211.09 token/s | 3.50 倍 |
| LOAD capture/rank | 0 | 0 | 持平 |

单层 H20、4 token、128专家/本地32、top8 的诊断：原计算1.019ms，fused 0.841ms，最大绝对差0.000977；交错201MiB权重耗时约7ms。全模型五条16-token请求与保留 EP 的 token IDs 全同，新 SAVE 与 LOAD 一致，四 rank 零 capture。新 LOAD rank0模型存储3.410s、开始图物化4.076s、权重就绪5.878s、prefill就绪8.429s；主要启动回退集中在首次 fused prefill warmup。定向 CPU 32 passed、15 subtests passed。实验前后源码身份一致，GPU/编译进程清空，原预约保留。

聚合输出吞吐按两组各四个请求实际生成的 16 token、共 64 token，除以同机四请求提交至全部完成的墙钟计算：64/1.060754876=60.33 token/s；64/0.303190808=211.09 token/s。这是该短请求批次的端到端输出吞吐，包含请求处理和 prefill，不等于长时间稳态 decode 吞吐。

服务器证据：`experiments/runs/ep-fused-qwen3-30b-a3b-20261211/`、`experiments/runs/ep-fused-probe-20261211.log`；入口 `experiments/runtime_ep_fused_acceptance.py` 和 `experiments/runtime_ep_fused_probe.py`。新归档 `complete.json` SHA256 `f9e38ab758e6d719fff6359a22338ca73b8c4c39095ee0ac444694d7dce4213d`。源码 HEAD 为 `b95805039828cc7091abbbb8705f81e63eac64b3`，未提交 diff/Runtime 哈希在身份文件中。GPU 验收后仅增加了启动阶段 SM90 资格校验，执行算术未变。

结论：保留 fused EP 作为吞吐优先 opt-in；启动优先默认路径不变。后续应减少 fused 算子的 LOAD 首次 prefill warmup 成本，再考虑默认开启。

适用范围：全模型只有一组配置各一次；首请求与吞吐收益尚未扩展到其他模型、批大小或混合 TP4+EP4。独立 HF BF16 严格逐 token 等价仍存在旧 EP 的分叉；本轮证明的是新旧 Ember 在五条请求上的输出一致。首次 FlashInfer JIT 编译发生在诊断阶段，冷部署需另计该成本。
