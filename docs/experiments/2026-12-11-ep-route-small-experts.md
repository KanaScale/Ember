# EP 完整路由融合与原生小行数专家（2026-12-11）

结论：两项累计优化使LOAD吞吐514.169→541.683→567.965 token/s，总提升10.46%；528个生成token全同。同GPU0–3复测最新稳定版vLLM为533.304、SGLang为621.732 token/s，Ember本次高于vLLM 6.50%，仍低于SGLang 8.65%。保留路由融合与原生小行数专家，撤回无收益的Tensor Core attention尝试。

## 差距定位

修复后旧累计路径的稳定trace含868个kernel/步。截取23次完整稳定重放、1104层后，专家两次GEMM平均占kernel时间36.5%；AllReduce到达差21.825μs、专家耗时差21.289μs，相关系数0.99854。最后rank到达后归约仅5.796μs，优先项仍是专家计算及不同rank耗时差。请求后profile采集已补齐，调度147轮的规划总耗时仅3.70ms。

既有同输入对照确认Ember/vLLM专家路径约53.1μs，SGLang约38.5μs。此次没有将所有框架的差距都归给通信：vLLM差距主要通过减少公共执行开销消除，SGLang还保有小行数专家与其他整步执行优势。

## 保留的两项改动

1. 完整路由融合：把BF16→FP32、完整128专家softmax、top8及归一化合入一个kernel。按当前PyTorch实现保留每线程4项顺序累加、递减warp归约、exp和精确除法，不改成选中项softmax。真实4行＋随机/零/并列4096＋4＋32行，共4136行ID和权重逐元素一致，局部图内耗时7.527→3.931μs。
2. 原生小行数专家：四token/128专家/top8/每rank32专家/hidden2048/intermediate768的decode准备阶段选择Triton路径；第一GEMM用16×32×64、第二用16×64×64，空专家跳过，保留FP32 SwiGLU、BF16激活/输出边界、固定slot顺序FP32 FMA合并。直接使用已有交错权重，prefill沿用CuTe，共用原通信和SAVE/LOAD生命周期。真实首层同输入四分区均逐元素相同，最慢分区52.886→42.464μs；其余分区结果和计时见small-expert-probe.json。

最终trace含724个kernel/步，31次稳定重放/1488层：图跨度6.318→5.562ms，最慢rank的两次专家GEMM平均56.531→46.609μs，AllReduce到达差21.825→13.365μs，最后到达后的归约5.796→5.757μs。剩余专家第一GEMM平均26.988μs，图间间隙约1.371ms，仍需后续对照整层与调度重叠。

## LOAD 结果

配置：Qwen3-30B-A3B BF16/H20 GPU0–3，纯TP1×EP4、attention DP、每rank batch1图，四并发各128token，context4096、KV1025×16、chunk128。Ember沿用Torch2.14.1/CUDA13/FlashInfer0.7.4；完整fused prefill、设备relay、精确残差/QKV融合及已验收启动流水全部开启。新增消融只叠加被测项。服务器单调时钟计时，NVML每50ms采样。

| 路径 | Ready秒 | 首次16token秒 | 四路128吞吐 token/s | Ready/请求峰值MiB每卡 |
| --- | ---: | ---: | ---: | ---: |
| 本轮起点 | 11.233 | 0.156946 | 514.169 | 19,263 / 19,777 |
| ＋完整路由融合 | 10.728 | 0.163412 | 541.683 | 19,261 / 19,775 |
| ＋原生小行数专家 | 10.928 | 0.157768 | 567.965 | 19,221 / 19,735 |
| vLLM 0.35.0，同卡组复测 | 60.124 | 0.163199 | 533.304 | 39,655 / 40,169 |
| SGLang 1.0.0，同卡组复测 | 232.106 | 0.100535 | 621.732 | 20,392 / 20,908 |

三条Ember路径528token全部一致、LOAD四rank零capture。请求峰值较起点每卡少42MiB。最终SAVE单列：Ready12.029s、19,201MiB/卡、每rank capture一次。44项CPU通过；4项GPU回归通过，覆盖norm、长位置/strided KV、路由，以及全部专家命中/每专家多行/无本地路由的专家边界。旧attention资源测试替身补齐named_modules/modules接口，无相关生产语义改动。

外部最新稳定发布通过[官方vLLM release](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)及[官方SGLang release](https://github.com/sgl-project/sglang/releases/tag/v1.0.0)核实，独立旧环境保留。实际依赖和启动参数写入current-external的versions.json与command.json。两者使用与历史相同的四条提示、输出长度及HTTP计时边界，未更改负载提高Ember批量。

## 放弃的 attention 方向

尝试将已有TP Tensor Core FA2 attention资格迁入EP，保持其他累计优化。SAVE/LOAD可运行，但吞吐514.169→502.379 token/s，五条输出相同前缀仅13/16、10/128、92/128、11/128、128/128。已完整撤回workspace_plan改动并核对原哈希，候选与新归档仅作为失败证据保留。成熟TP路径并非在EP batch1上自动更优。

## 使用与证据

最终需设置 EMBER_EP_EXECUTION_FUSION=1、EMBER_EP_SMALL_EXPERTS=1，完整路由融合随已合格decode路径生效。ep_execution沿用v4；ep_decode_moe升级v5，记录原生专家tile与固定顺序合并。关闭小专家开关可使用路由融合v4归档；不混用旧v3路由归档。最终归档为服务器 experiments/runs/ep-next-small-20261211/archive-small-experts，complete SHA256为e9b5370515bdaef3134f6c87ff81511408e682cb8123b1ea5d507a0228134c10。小专家默认0，保留已有路径；后续此配置性能实验须显式开启两项已验收能力。

生产：[moe_route.py](../../ember/models/moe_route.py)、[small_moe.py](../../ember/models/small_moe.py)、[expert_parallel.py](../../ember/models/expert_parallel.py)、[execution_plan.py](../../ember/execution/execution_plan.py)。
入口：[路由对照](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_route_logits_ab.py)、[最终对照](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_small_experts_ab.py)、[外部复测](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_current_external.py)、[trace分析](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_decode_breakdown.py)、[GPU回归](../../tests/test_ep_execution_numerics.py)。

服务器runs：ep-next-gap-20261211保存初始trace/分解、同输入探针、最新release及原始源码备份；ep-next-tc-20261211保存失败attention；ep-next-route-20261211保存路由SAVE/LOAD；ep-next-small-20261211保存最终comparison、身份/dirty.patch、CPU/GPU测试及清理；ep-next-small-profile-20261211保存最终trace；ep-current-external-20261211保存两套独立对照。服务器主工作区HEAD为b95805039828cc7091abbbb8705f81e63eac64b3，既有dirty保留，各测量阶段前后身份一致。GPU0–3已清空，无新增claim；既有北京时间21–23点reserve保留。

边界：单模型单配置、每组一次；起点复用本日同GPU累计结果，trace为完整稳定重放子集且含profiling开销，图间间隙不直接视为无profiling CPU耗时；kernel时间含依赖重叠，不能相加估算收益。跨框架生成文本及路由不同，尚未闭合同一上下文完整decoder层的全部差距；不能将剩余8.65%全部归给专家。operator resources/prefill持久化图尚未迁入EP；本次不扩展模型质量结论，原EP对独立HF的既有数值差异仍按前轮记录保留。
