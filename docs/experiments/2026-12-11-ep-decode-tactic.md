# EP decode SAVE 固化 CuTe tactic（2026-12-11）

结论：保留64行tile优化，LOAD四并发吞吐362.616→441.963 token/s（+21.88%），完整输出一致，请求峰值显存不变。策略在模型准备阶段确定，SAVE完成kernel准备与图capture，并纳入现有执行资源合同；LOAD直接恢复，不新增decode调优、搜索或capture。

## 配置与结果

Qwen3-30B-A3B BF16，h20 H20 GPU4–7，TP1×EP4，attention DP、每rank batch1图、最多四并发、context4096、KV1025×16、prefill chunk128、FlashInfer0.7.4。保留完整fused prefill（`EMBER_EP_EAGER_PREFILL=0`）、`--ep-fused-moe --ep-attention-dp --ep-decode-relay --overlap-weight-loading`，以及tokenizer/early CUDA/meta预热、权重CPU/H2D流水、EP InitPlan和图恢复重叠；权重打包关闭。TP专用operator resources/词表分片/prefill流水仍不适用于当前EP布局。唯一生产变量为decode专家tactic。

同一服务器工作区先运行旧归档LOAD，改动后新SAVE，再运行候选LOAD；两组LOAD各一次，计时在服务器本机`perf_counter_ns`，请求期NVML每50ms采样。首请求16token后，四条不同短提示同时各输出128token，聚合吞吐按实际512token除以首发至末响应墙钟。

| LOAD指标 | 基线 | 候选 |
| --- | ---: | ---: |
| Popen→Ready | 10.633 s | 10.426 s |
| 首次16token请求 | 0.207767 s | 0.182289 s |
| 四路128token聚合吞吐 | 362.616 token/s | 441.963 token/s |
| Ready显存/卡 | 19,265 MiB | 19,265 MiB |
| 请求峰值显存/卡 | 19,779 MiB | 19,779 MiB |
| LOAD capture/rank | 0 | 0 |

五条请求共528个输出token与基线逐token一致；SAVE首请求4token也与LOAD相同前缀一致。最终CPU回归51 passed、19 subtests passed。四rank归档均核验48层tactic合同；运行前后各组源码/Runtime身份一致，所有本任务服务进程已清理，GPU4–7监控为空，无新增claim，原20:00–21:00与次日10:00–13:00北京时间reserve保留。

SAVE成本独立记录：Popen→Ready12.428s，Ready显存19,221MiB/卡，每rank capture一次。SAVE期间临时峰值未采样；该数据不与LOAD性能混比。新归档文件总大小120400583字节，`complete.json` SHA256 `66b4c6ea28a4eb3e789816ffa6e97583e4442084b9fea299e974eb950e948e73`。

## 实现与使用

`ExpertParallelMLP`准备时仅为fused attention-DP、EP4、hidden2048、专家宽度768、128专家/top8选择`(64, ((64,64),1), ((64,64),(1,1),False))`。只有`forward_decode`显式传入此tactic，普通forward/prefill仍使用原策略，确定性finalize保持。资格通过现有BF16/SM90模型约束；不增加运行时开关。其他形状不改变策略。

`DecodeExecutionPlan`沿用`ExecutionResources`新增`ep_decode_moe`合同，包含backend、tokens、确定性合并及48层tactic映射，进入资源digest并保存到每rank `ember.json`。新SAVE必需；旧attention-DP归档因执行资源身份不同不能作为新版本归档使用。InitPlan LOAD只恢复已记录的kernel图；prefill原有初始化成本保持。

生产改动仅[expert_parallel.py](../../ember/models/expert_parallel.py)和[execution_plan.py](../../ember/execution/execution_plan.py)；CPU形状/相位选择测试位于[test_expert_parallel.py](../../tests/test_expert_parallel.py)。验收入口[runtime_ep_decode_tactic_ab.py](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_decode_tactic_ab.py)。当前服务器HEAD `b95805039828cc7091abbbb8705f81e63eac64b3`，既有dirty保留。本轮归档：`/home/kanascale/Ember/experiments/runs/ep-decode-tactic-20261211/archive-tile64`；后续沿本轮candidate命令与环境使用。

原始证据：数据盘`experiments/runs/ep-decode-tactic-20261211/`下`baseline/`、`save/`、`candidate/`的命令、日志、profile、summary、cleanup，各阶段identity-before/after及dirty.patch，`comparison.json`、`persisted-tactic-check.json`、`cpu-final.log`、`cleanup-status.json`。SAVE后将内存合同中的tuple规范化为JSON数组，序列化产物和digest不变；候选LOAD已通过最终代码验收，阶段源码哈希分别记录。

边界：单模型、单配置、每组一次；本轮证明该配置的LOAD请求收益，不外推其他批量/模型/硬件或长期稳态排名。当前自动策略仅此签名，其他expert-kernel与Triton候选未接入。LOAD启动少0.207s不单独宣称稳定启动收益；本轮未重新运行SGLang/vLLM。历史小tile微探针未见收益不能替代本轮真实输入图重放及整模型验收，原证据保留。
