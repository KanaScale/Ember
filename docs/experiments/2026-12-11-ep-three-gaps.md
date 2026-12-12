# EP 数值、启动与长输出验收（2026-12-11）

单模型 Qwen3-30B-A3B，H20 GPU4–7，纯 TP1×EP4，BF16、FlashInfer 0.7.4、batch4/context4096、KV1025块、prefill chunk128。保留已有 tokenizer/early CUDA/meta prewarm、权重流水/H2D 重叠和 EP InitPlan；权重打包关闭。只切换 `--ep-fused-moe` 和其内的 `EMBER_EP_EAGER_PREFILL=1`。计时和请求均在 h20 本机完成，四请求同时提交并各生成 128 token。显存由 NVML 在请求期每50ms采样。

| LOAD 指标 | 默认 EP | 完整 fused EP | eager prefill + fused decode |
|---|---:|---:|---:|
| Popen→Ready | 8.221 s | 9.920 s | 8.424 s |
| Ready 显存/卡 | 19,857 MiB | 19,551 MiB | 19,819 MiB |
| 请求期峰值显存/卡 | 20,375 MiB | 20,065 MiB | 20,337 MiB |
| 四请求各128 token墙钟 | 6.331 s | 1.528 s | 2.004 s |
| 聚合输出吞吐 | 80.877 token/s | 335.152 token/s | 255.430 token/s |
| LOAD capture/rank | 0 | 0 | 0 |

三组均实际输出512 token。请求期显存与吞吐在同一独立诊断 RUN 采集；未加显存采样的四并发长输出吞吐另为默认80.382、完整 fused342.845、混合261.576 token/s。混合模式相对默认将长输出吞吐提升3.16倍、启动持平；完整 fused 提升4.14倍、启动多约1.7秒。同一 fused 归档受控 LOAD 消融：完整 fused Ready10.329秒、混合8.525秒，相差1.804秒；首次16-token请求0.184/0.319秒，四并发各16-token墙钟0.317/0.724秒。混合模式通过环境变量选择，原完整 fused opt-in 保留；两者复用同一 SAVE 归档，不增加权重或图产物。

LOAD 预热 cProfile 显示 rank0 的3.87秒 prefill 中，48次 MoE forward 占2.98秒，5次 CuTe 编译占2.76秒。后台预编译与权重/H2D/图恢复重叠的单次 LOAD Ready 为10.027秒，无端到端启动收益，已撤回。CuTe IR 磁盘缓存新 SAVE/LOAD Ready10.024秒，缓存目录未生成文件；未接入生产。混合模式在 prefill 用同一交错权重视图恢复 `[gate; up]`，执行已有 BF16 路由/局部专家路径；decode 继续使用 fused MoE，因而 LOAD 不再为 prefill 首次编译 CuTe。相关 CPU 17 passed；新 SAVE/LOAD、旧 fused 归档的两种 LOAD 和长输出都通过。

数值证据：独立 Transformers 5.19.0 BF16 在真实首层9-token输入中，rank0命中18条路由。原 EP 局部输出对 HF 的相对 RMSE 为0.104%，完整 fused 为0.388%；fused 路由分数转 BF16 后为0.378%。交错权重拆读的 eager 输出与原 EP **逐元素相同**。HF 按专家顺序 BF16 `index_add_`，原 EP 按 top-k 槽归约，完整 fused 用确定性 FP32 合并；这些算术边界可解释局部差异。固定24-token同上下文，全模型混合模式 teacher logits 与旧 EP 逐元素相同，二者对 HF full 的相对 RMSE 均3.558%，top1相同。四条128-token自由生成与 HF 的共同前缀：默认 `[10,37,16,55]`、完整 fused `[10,43,72,55]`、混合 `[10,43,52,55]`；混合的一条独立16-token提示与原 EP 在第6 token开始分叉，其余四条16-token输出相同。

首层边界直接对照同一24-token输入：embedding 输出逐元素相同；输入 RMSNorm 后相对 RMSE 0.288%，attention 输出0.299%，MoE 输入0.441%，MoE 输出0.500%，层输出0.352%。首个可观察数值分叉就在 RMSNorm：HF 把 FP32 归一化值先转 BF16 再乘权重，FlashInfer 0.7.4 的 CuTe RMSNorm 将归一化值与权重在 FP32 相乘后才转 BF16，归约/rsqrt 实现也不同。把 **Ember 的 MoE 输入原样交给 HF 首层 MoE**，所得输出与 Ember 的相对 RMSE 为0.236%。因此整模型差异在 MoE 前已出现，MoE 算术也另有贡献；不能把自由生成分叉唯一归因于 EP。诊断期间的临时层张量插桩已撤回，生产 `dense.py` 恢复 GPU 验收版本的 SHA256 `4f97e45fc3186eea24f4ec0e6615629f7d3f9232163172f6a86294a2a155a573`。

结论：保留 `--ep-fused-moe` 的原有完整 fused 模式；新增 `EMBER_EP_EAGER_PREFILL=1` 启动优先模式，共用原归档和 decode 图，在请求期以约24%的吞吐代价换取约1.8秒 LOAD 启动收益。默认非 fused EP 路径不变。GPU4–7 已清空，提前 claim 已释放，14:00–17:00 reserve 按用户要求保留。

证据：`experiments/runs/ep-long-output-20261211/`、`experiments/runs/ep-request-memory-20261211/`、`experiments/runs/ep-numeric-probe-20261211/`、`experiments/runs/ep-layer0-boundary-20261211/`、`experiments/runs/ep-exact-prefill-logits-20261211/`、`experiments/runs/ep-eager-prefill-ab-20261211/`、`experiments/runs/ep-eager-prefill-memory-20261211/`、`experiments/runs/ep-cute-cache-qwen3-30b-a3b-20261211/`。脚本为 `experiments/runtime_ep_long_output.py`、`experiments/runtime_ep_request_memory.py`、`experiments/runtime_ep_moe_numeric_probe.py`、`experiments/runtime_ep_layer0_boundary.py`、`experiments/runtime_ep_eager_prefill_ab.py`。原始结果与身份哈希存放于各 run 目录。

适用范围：每组一次、仅上述模型与配置。首层定位明确数值差异早于 MoE，48层后续误差传播尚未逐层拆分；自由生成共同前缀不能替代同上下文 logits。混合模式在长输出吞吐和显存诊断中使用50ms NVML采样，与无采样计时分开解释；其他模型、硬件及混合 TP/EP 尚未验收。
