# 原三轮 C64 的 HTTP/SSE 长间隔复核

2026-12-08：按dot建议离线复核原三组×三轮共9份C64记录。**普通SG与SG+Foundry的巨大首末token跨度主要来自第1→2token的共同等待，不是每个decode步都慢。** 本轮不运行GPU、不修改生产源码，结果属于原decode优化之前的冻结版本。

| 三轮均值 | 普通SG | SG+Foundry | Ember |
|---|---:|---:|---:|
| TTFT s | 31.964 | 31.273 | 16.812 |
| 首token→末token s | 31.275 | 30.588 | 1.121 |
| 第2token→末token s | 0.543 | 0.544 | 1.078 |

两种SG每轮1984个相邻token间隔中，均有63个超过100ms，全部属于不同请求的第1→2token间隔；这63个间隔占累计等待约98.2–98.3%。各请求首token随prefill先后出现，63条请求的第二token却在约3.6–3.9ms窗口内一起到达；最早请求的首段等待约59.8–62.2s。它们是跨请求、持续时间不同但结束时间集中的等待，不能描述成整段decode以约1s/token运行。普通SG间隔中位数约16.4ms。

六份SG服务日志均记录1026条prefill batch日志，唯一decode batch日志出现在最后一条prefill日志之后；靠近末尾时running请求已达63、仍继续处理第64条prompt的128-token chunks。日志顺序与上述客户端现象一致，支持“该配置下prefill阶段延后了已有请求的decode推进”的解释。日志并非逐step全量trace，不据此断言具体scheduler分支或每个GPU kernel的执行时刻。

全部9份记录共18432条SSE事件，**每条只新增1个token**，未见多token合并事件。Ember第1轮有30个约103–109ms的间隔，集中在约17.285–17.398s同一时段，分布于不同输出位置；第2/3轮没有超过100ms的间隔。它仍有共同短停顿，不能只报告有利均值。

因此原C64优势应表述为：**更早完成/推进prefill，并在长prefill负载下保持decode服务进度，避免首token后的长时间等待。** 31.275/1.121≈27.9不能称为decode kernel倍率；去掉首段长等待后，原SG的剩余输出反而比原Ember更快，但两者batch和prefill干扰不同，同样不能解释成kernel快2倍。

截图提到短请求、热前缀Ember慢6–7%，准确对应原三轮报告。此后TC decode、准备融合、页表调度和物理KV前瞻已完成，当前状态见[最新KV前瞻结果](2026-12-08-kv-lookahead.md)；不要把旧反例当成当前差距，也不能把新的两场景结果冒充C64重测。后续若做新的C64对照，优先核对原SG实际prefill/decode调度策略，并分开报告入场、首→次token、后续decode与GPU时间。

证据：原始本地目录 `experiments/results/three-way-review-20261208/runs/round-0{1,2,3}-long_prefill_c64-{sglang_plain,sglang_foundry,ember}`；对应服务器 `three-way-metrics-20261208e/results/runs/`。可复算[分析脚本](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/analyze_c64_streams.py)及[逐轮结果与原始文件SHA256](../../experiments/results/c64-stream-review-20261208/analysis.json)，原始[三组报告](2026-12-08-three-way-metrics-results.md)。

适用说明：旧版本、固定配置、客户端SSE证据；时间包含调度与HTTP发布，未证明kernel级因果或排除网络/发布合并独立SSE的可能。计数只排除了单个SSE新增多个token，不能证明每条SSE即时发送；服务日志为调度解释提供旁证。本轮不新增GPU数据、不修改原始测量或替换历史排名。
