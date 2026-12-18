# EP 词表分片与受控请求接纳（2026-12-11）

结论：当前完整累计LOAD为647.162 token/s，同GPU0–3复测SGLang 1.0.0为621.551 token/s，当前配置高4.12%。主要剩余差距来自请求接纳造成的prefill合批碎片；复用既有5ms有界接纳窗口后，旧词表路径已达到640.766。相同合批下，新增EP词表分片再提升1.00%整批吞吐、稳定token间隔缩短2.01%，每卡请求峰值减少444MiB。完整528token全同、四rank LOAD零capture，保留词表分片与该四并发配置的接纳窗口。

## 成本依据与实现

前轮trace显示复制LM head约169.6μs；151936×2048 BF16权重每rank约593.5MiB，接近H20带宽下限。单调GEMM难有大收益，改为复用TP VocabHead：embedding与attention继续请求本地/复制；decode先AllGather四行最终hidden，每rank只计算四分之一词表，再用既有精确FP32候选归约选全局token，返回所属rank行。每卡读取LM head约148.4MiB，代价是两次小型gather。prefill hidden本就复制，不重复gather，但四rank都须参加词表候选归约。

实现复用VocabParallelModel、VocabHead、local_candidate/select_candidates、原checkpoint分片加载和图生命周期。输出权重直接按rank加载，embedding保持完整；对称通信存储通过dtype view兼容BF16 hidden和FP32候选，不对token ID做BF16转换。model_output合同记录词表分片与decode/prefill布局，现有资源digest区分新归档。

真实LM head权重、相同四行输入：全投影+argmax181.570μs；分片投影+本地候选每rank51.447–52.286μs，四分区logits逐元素相同，全局token和全词表并列规则一致。完整trace中最后一次AllReduce之后的最慢rank尾段192.185→70.573μs，符合约0.1ms/步的净收益预期；图内kernel724→727，增加节点仍能因权重读取减少而变快。

## 合批混杂与受控结果

第一组保持原0ms接纳窗口，LOAD599.563→635.062 token/s（+5.92%）。已有请求记录揭示首段不同：旧路径先接纳1个请求，再接纳3个；新路径先2个、再2个。此组不能把全部增益归于词表分片；稳定区间平均仅5.654→5.498ms（−2.75%）。

因此针对这个异常只补一组受控LOAD配对：两端均使用既有 --admission-window-ms 5，凑满max_batch=4立即结束等待，其他累计开关不变。两端调度记录完全相同：同一个32token/4请求采样prefill，随后127个decode=4步骤；首次独立16token检查相同。四请求在服务器客户端的原始提交差仅约0.44ms，不改变输入、并发上限或输出长度。

配置：Qwen3-30B-A3B BF16/H20 GPU0–3，TP1×EP4、attention DP、每rank batch1图，四路各128token，context4096、KV1025×16、chunk128。完整fused prefill、设备relay、精确router、小行数专家、残差/QKV融合、pinned输入、页表计划复用及累计启动/H2D流水全部开启。Torch2.14.1+cu130、FlashInfer0.7.4、Runtime沿已验收环境。

| 受控配置 | LOAD Ready秒 | 首次16token秒 | 四路128 token/s | Ready/请求峰值MiB每卡 |
| --- | ---: | ---: | ---: | ---: |
| 旧词表＋5ms接纳窗口 | 10.730 | 0.149036 | 640.766 | 19,221 / 19,735 |
| 分片词表＋5ms接纳窗口 | 10.733 | 0.153182 | 647.162 | 18,777 / 19,291 |
| SGLang 1.0.0本次同卡组复测 | 227.833 | 0.098526 | 621.551 | 20,152–20,392 / 20,666–20,906 |

受控稳定区间统一去掉每请求前后各8个间隔，共444个间隔：平均5.622→5.509ms（−2.01%），中位数5.600→5.467ms。当前结果相对本轮起点599.563高7.94%，其中包含接纳组织变化，词表单项的受控整批收益为1.00%。不再用首组+5.92%代表词表的独立收益。

最终未改attention/专家计算。trace31次完整稳定重放/1488层：图跨度5.628→5.426ms；第一/第二专家GEMM26.847/12.893→27.021/12.866μs，最慢rank专家46.324→46.427μs；图提交前202→202μs基本不变。trace支持词表尾段改善，不把节点profiling间隙直接外推端到端收益。

## 正确性、启动与故障修复

61项CPU测试通过，新增覆盖decode行所有权、复制prefill、仅LM head权重切片、FP32候选位模式和四rank prefill参与条件。真实权重局部logits逐元素一致；两组LOAD配对及前轮累计路径的528token全部一致，LOAD与SAVE首4token一致，四rank零capture。SAVE单列：Ready12.033s，18,757MiB/卡，每rank capture一次。

首版SAVE已捕获decode图，但prefill预热沿用“仅rank0投影”，造成单侧候选gather阻塞。已停止本任务作业，新增distributed_output准备属性，让分片头的全部rank在chunk/batch prefill参与投影；补测试后生成v2归档通过。失败日志、源码身份和未完成归档保留，不计入有效性能结果。

SGLang使用既有独立sglang-upstream-1.0.0环境，Torch2.14.1/FlashInfer0.7.4/Transformers5.19.0；相同模型、GPU、四条提示、输出长度、请求计时范围和之前启动参数，只运行一组。GitHub官方latest再次确认[v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0)，版本/命令/环境与原始结果已保存。无新版本可升级，旧环境保留。本轮未重测vLLM，其本日同卡组历史结果533.304 token/s仍保留。

## 使用与证据

新增 EMBER_EP_VOCAB_SHARD=1（默认0），并保持 EMBER_EP_EXECUTION_FUSION=1、EMBER_EP_SMALL_EXPERTS=1、EMBER_EP_INPUT_STAGING=1、EMBER_EP_PLAN_REUSE=1、EMBER_EP_EAGER_PREFILL=0及原relay/启动优化。当前四并发吞吐配置使用 --admission-window-ms 5；这是已有运行时策略，可直接复用归档。后续本配置性能实验按这一完整累计组合进行。

新归档：服务器experiments/runs/ep-vocab-shard-20261211/archive-vocab-shard-v2，complete SHA256为0efc4bdac1826630fffcece5b7dedafea9d2812023599d4ee4f76cd86257b52e。词表开关改变参数存储和模型图，必须使用对应SAVE；ep_execution v4与ep_decode_moe v5保持。operator resources/prefill持久化图仍未迁入EP。

实现：[tp_fastpath.py](../../ember/models/tp_fastpath.py)、[dense_tp.py](../../ember/models/dense_tp.py)、[tp_collective.py](../../ember/distributed/collective.py)、[execution_plan.py](../../ember/execution/execution_plan.py)。入口：[同输入投影](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_vocab_probe.py)、[初始SAVE/LOAD](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_vocab_ab.py)、[受控配对](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_vocab_control.py)、[SGLang复测](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_vocab_external.py)、[最终trace](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_vocab_profile.py)、[CPU测试](../../tests/test_ep_vocab.py)。

runs：ep-vocab-shard-20261211含理论、备份、局部对照、初始配对、失败/修复与SAVE；ep-vocab-control-20261211含受控配对、调度/稳定间隔分析、GPU清理；ep-vocab-profile-20261211含trace、图间分解、词表尾段对照；ep-vocab-external-20261211含SGLang独立环境及新复测。服务器HEAD仍b95805039828cc7091abbbb8705f81e63eac64b3，既有dirty保留，各有效测量阶段源码身份前后一致。GPU0–3已清空，无新增claim；reserve r_96515aca851b4ca593a89c78234d0d38（北京时间12月11日23:00至12月12日00:00）与其他预约保留。

边界：单模型单配置、每组一次，因发现首段合批混杂才增加受控配对；647.162/621.551为相同外部负载下两框架各自调度策略的端到端结果，不是同路由/同文本算子排名。接纳窗口在未凑满批量时最多增加5ms等待，不能外推到单请求低延迟场景。分片头当前只支持untied权重；跨框架输出/路由不同，原模型质量结论未扩展。PyPI补充查询超时，稳定版依据官方GitHub release和安装元数据；未静默回退。
