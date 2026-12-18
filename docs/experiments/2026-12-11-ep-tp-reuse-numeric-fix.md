# EP 组合融合数值修复（2026-12-11）

结论：修复新融合路径引入的误差并保留吞吐收益。GPU0–3、Qwen3-30B-A3B BF16、TP1×EP4、四并发各128 token，LOAD 吞吐472.862→514.169 token/s（+8.74%）；528个生成token与累计基线全同，固定24-token上下文的全部logits也逐元素相同。组合已在此配置验收，使用显式开关和v4新归档。

## 根因与修复

此前只恢复BF16残差舍入边界仍不够。真实输入诊断发现第0层QKV已有1个元素不同，后续残差norm也出现低位差异。CuTe RMSNorm采用vector8分配、线程内顺序累加、线程间升序butterfly；Triton默认树形求和改变了FP32舍入。RoPE也必须保持原CUDA实现的FMA项次序。

共享路径保留延迟残差、add-norm和prefill/decode QKV融合；增加CuTe算术次序选择。2048维add-norm用Gluon显式单warp/vector8布局，64个值在线程本地顺序累加。初版精确实现单行约7.77μs、整模型468.870 token/s；调整布局后约2.76μs、整模型514.169 token/s。TP原默认算术路径保持，EP准备阶段绑定精确选择；热路径无诊断或同输入参考计算。

## LOAD 验收

| 指标 | 累计基线 | 修复后 |
| --- | ---: | ---: |
| Popen→Ready | 10.327 s | 11.233 s |
| 首次16 token墙钟 | 174.143 ms | 156.946 ms |
| 四路128 token吞吐 | 472.862 token/s | 514.169 token/s |
| Ready / 请求峰值 MiB每卡 | 19,263 / 19,777 | 19,263 / 19,777 |
| LOAD capture每rank | 0 | 0 |
| 与基线相同的生成token | — | 528 / 528 |

相同24-token上下文的rank0真实层边界：48次QKV的Q/K输出、96次add-norm逐元素一致；最终完整logits最大差0，top1=6649，与独立HF相同。相对HF的logits RMSE恢复为基线3.606%，此前BF16边界修正版为4.705%。新增GPU回归覆盖257行残差norm、位置0–4095、非连续slot及跨stride KV写入，2项通过；最终CPU相关套件39通过，GPU项在CPU运行中2项跳过。

SAVE单独记录：Ready15.944s，19,221MiB/卡，每rank capture一次。使用FlashInfer0.7.4 / Torch2.14.1 / CUDA13、context4096、KV1025×16、chunk128；累计fused MoE/prefill、attention DP、设备relay、64行tactic、精确归一化路由和既有启动流水开启。operator resources/prefill持久化图尚未接入EP，本次沿用基线状态。

## 复现与证据

设置 EMBER_EP_EXECUTION_FUSION=1，默认仍为0以保留旧归档入口。ep_execution合同v4标记精确vector8残差与CuTe次序QKV；须重新SAVE，不使用此前v1/v2/v3归档。验收归档为服务器 experiments/runs/ep-tp-reuse-fix-layout-20261211/archive-tp-reuse-cute-vector8，complete SHA256为975407e51928d840460dd8633d4f2e0d344beb1687fe3c0ac2f12287c8dfafd3。

最终驱动：[runtime_ep_tp_reuse_fix_layout_ab.py](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_tp_reuse_fix_layout_ab.py)；数值回归：[test_ep_execution_numerics.py](../../tests/test_ep_execution_numerics.py)。源码位于[residual_norm.py](../../ember/models/residual_norm.py)、[prefill_prepare.py](../../ember/models/prefill_prepare.py)、[dense_tp.py](../../ember/models/dense_tp.py)。最终runs目录保存comparison-exact、numerical-summary、CPU/GPU日志、SAVE/LOAD前后身份及dirty.patch；定位输入和算子日志位于相邻ep-tp-reuse-fix-20261211/，teacher张量位于原ep-tp-reuse-20261211/teacher-vector8-tensors.pt。

服务器主工作区HEAD仍为b95805039828cc7091abbbb8705f81e63eac64b3，保留既有dirty。测量前后身份一致，GPU0–3任务已清理；直接使用既有北京时间21–23点reserve r_5c67800633b14b2aacd8f1140f173c4b，无新增claim，保留reserve。

范围与代价：单模型/配置、每组一次，基线复用本日同GPU0–3的累计基线；Ready增加0.907s，未宣称启动收益。这里修复的是新组合引入的额外误差，原EP对HF的3.606%差异仍在；不能据此外推其他模型、硬件或模型质量，也未重测vLLM/SGLang。后续性能测试应开启此已验收组合及对应v4归档。
