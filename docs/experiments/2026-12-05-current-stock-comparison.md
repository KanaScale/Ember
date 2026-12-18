# 当前 Ember 与原始 SGLang + Foundry

假设：同 KV 容量和负载下，当前 Ember 在启动、显存或吞吐上取得可见收益；比较两套引擎/Runtime整体，不单独归因 schema。

配置：Qwen3-32B BF16、H20 GPU0–3、TP4、context64、max batch64、bucket1/2/4/8/16/32/64、page16、chunk128、4096可用KV token（含padding共4112）、C16、25输入/32输出、greedy。两边均启用原生前缀缓存，预热后清空再测一次。Ember 使用已冻结的非 fused fastpath 与自动KV；SGLang使用固定原始commit和wheel，不加载任何Ember补丁或Runtime，保留原pins。

两组各新SAVE并LOAD一次。h20单调时钟记录Popen→Engine ready和API构造→ready；吞吐是单次blocking批量生成512 token/完成时间。显存以相同外部nvidia-smi口径，记录就绪及预热清缓存后的每GPU占用。SAVE准备不计LOAD启动；各组SAVE/LOAD及预热/测量token必须一致，核对真实图恢复。结束清理本任务进程、保留reserve；超过预约或检查失败即停止该组。

## 结果

| 同配置 LOAD，单次正式测量 | 原始 SGLang + Foundry | 当前 Ember |
| --- | ---: | ---: |
| 进程启动→Engine ready / s | 32.2332 | 18.7612 |
| Engine API构造→ready / s | 22.4720 | 18.7044 |
| C16请求输出吞吐 / token·s⁻¹ | 929.82 | 1155.53 |
| 整批512 token完成时间 / s | 0.55064 | 0.44309 |
| 预热清缓存后显存 / MiB·GPU⁻¹ | 21244 / 21388 / 21388 / 20668 | 17199 / 17199 / 17199 / 17199 |

本次观测中 Ember 吞吐高24.27%，完整进程启动短41.80%，API初始化短16.77%，每GPU显存少3469–4189 MiB（3.39–4.09 GiB）。显存为同机 `nvidia-smi memory.used` 外部快照，非Torch allocated；GPU0–3顺序列出，不相加作为单GPU容量。两边均实配4096可用KV token；SGLang `max_total_num_tokens=4096`、page16，Ember 257页含一页padding。

## 优势归因

- **schema 已量化的直接收益来自 Ember 内部对照**：上一轮独占 workspace 1024→共享128 MiB/rank，节省896 MiB；其中217 MiB转为KV（40→257页），allocated净减679 MiB，重算21→0，吞吐+66.39%。API启动18.6792→18.7625 s，未显示启动收益。见 [自动KV实验](2026-12-05-auto-kv-capacity.md)。
- **本次显存差额3469–4189 MiB/rank**：两边KV均为257 MiB/rank。冻结SGLang的 `flashinfer_backend.py` 对Qwen3设512 MiB并通过 `get_buffer` 共享，默认 `init_new_workspace=False`；Ember共享128 MiB。主workspace声明差额384 MiB，约占总差额9–11%，属于大小策略差异；896 MiB是旧Ember到新Ember的节省，不是相对SGLang的节省。剩余3085–3805 MiB需归入尚未拆解的引擎/Runtime分配差额；SG图准备日志显示约1.72–2.19 GiB占用增量，可作为后续检查线索。
- **本次吞吐+24.27%**：相同KV容量，SG正式16请求均零retraction，因此上一轮消除容量压力重算的机制不能解释此次差距。已有架构机制包括Ember行并行GEMM直接写通信buffer，原SG TorchSymm路径先把GEMM结果复制到通信buffer；另有请求提交与调度差异，Ember一次入队整批，SG正式prefill分为1/4/8/3条。它们是执行/调度归因候选，早于本轮schema预算优化；当前测试没有启用Ember fused decode或借用reduce输出。
- **本次完整启动少13.472 s**：其中API构造前差额9.704 s，占72.03%（SG 9.761 s，Ember 0.057 s），对应进程启动、模块导入及构造前准备；API内部另差3.768 s。SG原Foundry加载7图约54–59 ms/rank，Ember graph_build约85–95 ms/rank；框架图准备阶段则各约1.62–1.78 s和1.40 s。主要优势落在启动入口与初始化组织，现有证据不支持将其归为schema或底层图重建加速。

## 原始基线与输出检查

- SGLang：固定 `b8eab207d843333be3a5a6739678dd59fe47e89a` 的干净导出源码；Foundry原始0.1.0rc5 wheel。执行前后6972个源码文件、26个Foundry文件哈希一致，Foundry另匹配wheel RECORD。实际导入仅来自 `stock-load-20261204/sglang-original/python` 和 `stock-runtime`，没有Ember路径、优化补丁、Custom AR恢复overlay或Ember Runtime。
- 原始Foundry pins保持Custom AR关闭、Torch Symm开启；沿用合格接线关闭FlashInfer allreduce fusion。SGLang原生radix与overlap均开启，Ember原生prefix开启；预热后各自调用缓存清理API。两边使用同一Python环境和checkpoint。
- Ember生产源码固定 `auto-kv-20261205/source`，与当前 `ember/` 逐文件相同；Runtime为已验收v4。完整来源、启动命令、解析后的SG参数和二进制SHA在证据中保存。SGLang原hook为 `e6644408…`，Ember hook为 `e0111752…`，不混用。
- SGLang四rank各实际恢复7图，LOAD预热输出与SAVE一致；Ember四rank零capture，SAVE/LOAD及预热/正式输出全部一致。两组正式请求均完成16×32 token；跨引擎11/16条输出完全相同。
- 初始验收在SGLang正式请求与预热的逐位比较处失败：7/16条从第26个token分叉。首次性能结果及 `passed=false` 原样保留，没有重测选优。仅追加一次原生 `return_logprob/top_logprobs_num` 诊断，在该位置观察到token374/4977的top-2平分或相差0.125，符合此前Qwen3近分数边界；没有给SG注入Ember诊断代码或修改采样实现。

## 证据与清理

服务器 `/home/kanascale/Ember/experiments/runs/current-stock-20261205/` 保存原始SAVE/LOAD、首次失败、logprob诊断、两组归档、命令及哈希。外部入口为 [API测量](../../experiments/compare_current_stock_api.py) 和 [有界驱动](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_current_stock_comparison.py)。本地 `experiments/results/current-stock-20261205/` 保留精简证据；包SHA256为 `9a42be6920550291a85781b93df9fb50a03ef4b21043a815dd59d3a173755e54`。未改引擎或原始基线；GPU0–3作业已清理，原15:00–18:00预约保留，无新增claim。

限制：这是固定模型/配置的单次观测，SGLang首次逐位重复性门槛未通过，logprob诊断支持近分数解释但不等于独立FP32质量验收；不能声称两引擎输出等价或通用性能排名。两套Runtime、kernel和调度不同，VMM预留分别为SG256GB/Ember64GB，虚拟地址预留差不是物理显存收益；未清磁盘/JIT缓存，SAVE不计LOAD启动。指标是阻塞API完成吞吐，不是HTTP/SSE或纯decode速率；SGLang失败后未采集请求后的显存，本表使用两边均已取得的预热清缓存后快照。归因基于已有日志和冻结源码，没有追加GPU实验或算子/分配器profile；workspace声明差额不是NVML逐项归账，SG图准备增量也不是相对Ember的净差额。启动内部计时存在嵌套和边界差异，不能直接相加；执行/调度候选尚无单独消融，不能给出各自占吞吐收益的百分比。
