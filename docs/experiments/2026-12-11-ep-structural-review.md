# TP/EP 吞吐差距的结构复核（2026-12-11）

结论：此前将“耗时最大的专家GEMM”持续作为“相对其他框架差距最大的部分”，优先级依据不足。相同输入/tactic下，Ember与vLLM的专家路径已约53.1μs、基本等速；SGLang约38.5μs则确有局部差距。下一步应先闭合整层/整步差距，并让EP复用已有成熟执行机制。当前源码证实多项TP优化被fastpath/模型资格耦合挡在EP之外，尚未测出各缺口的端到端贡献。本轮只读复核，无新GPU实验、无生产修改。

## TP 的优势为何不能直接迁移

此前TP接近或领先主要来自两类收益：其一是执行链优化，包括延迟残差、add-norm融合、QKV准备融合、已验收attention路径、通信/资源复用、prefill图与准备流水；其二是资源和调度收益，相同物理预算下给KV更多空间，维持更大的有效批量、减少抢占。

固定24GiB、Qwen3-32B TP4/C64/2048输入1024输出的记录中，Ember最终KV6.031GiB，vLLM5.375、SG4.311GiB；Ember无抢占、vLLM记录13次。Ember吞吐1505.4、vLLM1313.5、SG1216.6。这证明特定资源约束下的整体优势，不表示每个kernel均更快。另一C16记录Ember仅比vLLM高4.03%，平均TTFT仍慢305ms。[预算证据](2026-12-09-fixed-memory-comparison-results.md)、[C16证据](2026-12-08-current-vllm-c16.md)。

当前EP为Qwen3-30B-A3B、四并发、短输入128输出，KV容量远未形成同等压力。模型、负载、瓶颈不同，TP的容量红利无法自动转为这组EP吞吐优势。CUDA Graph持久化主要解决LOAD成本，不能自动改善所恢复图的运算与同步路径。

## 源码证实的执行缺口

| 机制 | Ember TP成熟路径 | Ember当前纯EP attention-DP |
| --- | --- | --- |
| 残差与norm | `ResidualBackbone`延迟残差、fused add-norm | `DenseForCausalLM/Backbone`分别add、norm |
| Q/K norm、RoPE、KV写 | 合格签名复用融合准备kernel | 独立Q/K norm、RoPE与KV写 |
| attention选择 | 已验收Tensor Core/dynamic split路径 | 未命中该资格签名，不能视为同一后端配置 |
| prefill执行 | 可用operator resources、准备流水、持久化图、合批 | MoE资源布局未接入；prefill仍复制到所有rank |
| decode组织 | 多bucket与已有执行资源 | 固定每rank一请求、batch1图，空闲rank哑行 |
| MoE边界 | dense TP不含动态专家路由 | gather全部行→各rank重复router→本地专家→AllReduce全部行→取本rank行 |

直接入口：[模型构造](../../ember/models/dense_tp.py)、[TP残差执行](../../ember/models/tp_fastpath.py)、[EP通用层执行](../../ember/models/dense.py)、[MoE边界](../../ember/models/expert_parallel.py)、[资格约束](../../ember/distributed/config.py)、[模型资格](../../ember/models/adapter.py)、[attention资格](../../ember/resources/workspace_plan.py)。

纯EP禁止`decode_fastpath`，该开关同时选择词表分片和残差执行；MoE禁止`operator_resources`，又连带挡住prefill图、准备融合及流水。这里有接口/资源布局未迁入的工程问题，并不意味着add-norm等数学操作不能用于EP。此前“完整累计配置”应解释为当前EP已支持的累计集合，不能等同于TP成熟路径的全部能力已迁入。

既有完整EP图的一个稳定重放含97次hidden2048 norm、96次head128 norm、48次RoPE、96次index kernel。当前路由改动未修改这些执行路径。仅靠继续融合router无法消除整层这些独立工作。

## 两个外部框架必须分别解释

**vLLM 0.35.0：**历史日志明确为`AgRsAll2AllManager`、`MoEPrepareAndFinalizeNaiveDPEPModular`、`FlashInferCuteDSLSm90Experts`、FA3。安装源码证实本地top-k随hidden一起all_gatherv、输出reduce_scatterv；专家采用与Ember相同的确定性`use_fused_finalize=False`。此前相同输入和T4 tactic的专家计时约53.1μs，不能用“第一GEMM最大”解释剩余全部vLLM差距。其Qwen3MoE层维护residual并调用add-norm；相对差距应重点检查整个非专家层、dispatch/combine、prefill与图间空隙。这里没有证据支持DeepEP或原子finalize是它本次更快的原因。

**SGLang 1.0.0：**历史日志显示Triton专家路径，`moe_a2a_backend=none`、`enable_two_batch_overlap=False`、`enable_eplb=False`，普通overlap scheduler开启、attention DP开启。源码通过layer boundary组织通信与residual；具备QK/RoPE准备融合，但日志中的`enable_fused_qk_norm_rope=None`不足以证明本次选中了该kernel，须实际trace确认。已有同输入专家计时38.5μs对Ember53.1μs，说明SGLang确有另一类小token专家执行优势；数值差异仍需独立验收。

四token×top8合计32条专家路由，分布于128专家；固定fixture的四分区只命中7/7/7/4个专家，每专家有效行很少。这种稀疏、小行数、rank不均衡问题不同于dense TP的大矩阵分片。三框架都面对该问题，后端适配水平不同；动态不均衡本身不能单独解释相对落后。

Ember当前最多四并发是扩展能力缺口，但在这组本来就只有四请求的测试中，不能把放宽上限直接当作解释或通过增加负载来宣称追平。

## 测量和优化优先级调整

当前Ember478.292 token/s、四请求墙钟1.070476s；历史vLLM533.132/0.960363s，差0.110113s。SG首轮428.612/1.194553s、另一轮621.068/0.824386s，波动尚未归因。相同输出长度并不保证生成的token、专家路由负载相同；跨框架因果对照必须固定同一步hidden、top-k或teacher-forced上下文。

现有[runner](../../experiments/runtime_ep_three_framework_comparison.py)在Ready后、请求前保存`profile.json`，所以其中零调度计数不能代表请求期。它有端到端吞吐和NVML证据，但没有本轮三框架统一的TTFT/稳定TPOT/图间空隙分解。此前局部专家耗时不能直接补足这个缺口。

下一阶段按以下顺序推进，不继续无方向扫描tile：

1. 固定同模型、同四请求与累计配置，修正请求结束后的profile采集；服务器采集首token与稳定decode，统一拆分prefill/接纳、图内非专家、路由/专家、通信等待、图间CPU空隙。外部运行若重测，按项目规则先核实最新稳定版本。
2. 在相同上下文/hidden下比较完整MoE decoder layer，而不只比较专家函数；对vLLM优先定位非专家执行，对SG保留专家后端差异这一独立问题。先对齐有效/填充行数、图覆盖与路由负载。
3. 解耦残差执行与TP词表布局，将已验收的执行准备和残差融合迁入EP共有主线；SAVE完成资源与图规划，LOAD直接绑定。新能力验收前明确为“已实现未验证”，保持已有能力叠加。
4. 依据整层差距再决定是否开发小token专家kernel或改dispatch/combine。旧Ember逐token一致是回归标准之一，但旧EP对独立HF本就未完全一致；需要独立层参考和teacher-forced误差支撑数值判断，不能只因输出变化便认定错误，也不能未验证就接受变化。

原始复核清单为服务器`experiments/runs/ep-architecture-review-20261211/audit.json`，记录实际安装源码SHA256、日志选择、指标来源与commit `b95805039828cc7091abbbb8705f81e63eac64b3`。本轮不运行GPU，不申请claim、不改变reserve。

边界：已确认的是实际后端、源码路径和能力缺口，未测出各缺口各占多少吞吐差；当前不能声称迁入这些能力即可追平。旧trace和不同阶段局部数据不合并成新版本性能账本，SG621.1不能视作已证明稳定上限；TP与EP历史负载不同，不据此推出通用并行效率排名。
