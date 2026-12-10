# 执行路径对齐：统一 mixed 前向与大批次 prefill

主要结果：将 SAVE 规划的跨请求合批上限从4增至16，C16吞吐 **851.33→870.55 token/s（+2.26%）**，输出间隔P99 **39.04→29.89ms**，每卡峰值显存增加246MiB。保留实现和新归档；统一mixed前向另外保留为默认关闭的候选，未叠加到该结果。

## 参考机制与实现

检查服务器安装的SGLang 1.0.0 `ScheduleBatch.mix_with_running`：decode作为单token请求并入mixed前向，输入可来自设备future buffer；vLLM 0.34.0 scheduler按请求的已计算token和目标token数量统一分配预算。源码路径、行号、SHA256及相关片段记录在首轮`mechanism-reference.json`，仅参考机制，不引入框架运行依赖。

Ember新增 `mixed_forward`：原来两stream各执行一个模型前向，现在可将decode行放在同一次paged prefill前向前部，保留KV页表、COW、设备token relay和EOS处理。所有mixed输出共享原ticket，decode与采样prefill仍按原顺序回收。

进一步对齐批次容量：外部对照SG/vLLM使用2048 token预算，原Ember无ready decode时最多4×128=512。新增 `coalesce_requests=16`，保留逐请求chunk128和decode优先规则，SAVE扩大现有资源并增加1024×8、2048×16双槽图；图数18→22，沿用原执行/持久化合同，LOAD零capture。默认4兼容旧归档，16必须使用新SAVE。

## 统一 mixed：异常、定位与修正

首轮原预算下，原策略/统一mixed各一次LOAD：**846.73→820.14 token/s（−3.14%）**，最大内容间隔45.55→107.06ms。原有prefill图覆盖、prefill token与21个批次保持；候选实际统一8次前向、62个decode行。

随后两组各一次诊断LOAD，预先建立CUDA events，仅在关闭时读取，没有逐步新增同步。候选多数FA3 mixed批的stream区间约33–35ms，基线prefill区间约35–43ms；host提交与GPU区间重叠，不能求和或当kernel独占时间。107ms尖峰未复现。Triton新生成的 `_select_candidates` 缓存中，IR明确特化`ROWS=13`；文件生成时刻位于首请求后1225.21ms，落在1126.79–1233.85ms的最长停顿内。原始异常保留，不用诊断吞吐替代正式结果。

修正只将每行4个FP32的采样候选表补到2的幂桶，复用SAVE已有decode桶的选择kernel，模型输入和LM head GEMM仍为实际行数。CPU验证1/3/5/7/8/9/10/13/16/63/64行输出完全一致、投影行数不变。移除插桩后重新各一次LOAD：

| 指标 | 原策略 | unified + candidate bucket |
|---|---:|---:|
| 吞吐 token/s | 849.587 | 854.574 |
| 平均 TTFT ms | 1056.192 | 1044.589 |
| 内容间隔 P95 ms | 10.166 | 10.642 |
| 内容间隔 P99 ms | 39.002 | 33.962 |
| 最大内容间隔 ms | 45.065 | 39.087 |
| 峰值 GiB/卡 | 17.633 | 17.633 |

吞吐仅+0.59%，主要体现为该波次尾部改善，未默认启用。基线prefill 8102token、候选8096token，少量差异来自动态前缀复用/入场时序，不能归为严格相同图形状算子消融。

## 大合批：正式 LOAD 对照

Qwen3-32B BF16、H20 GPU0–3/TP4、context4096、16条不同prompt同批C16、512输入/128输出、greedy/ignore EOS。用户授权本轮使用GPU0–3，源码始终为服务器 `/home/kanascale/Ember`，HEAD `a91a1bc`加累计实现。旧512容量与新2048容量各新进程、各一次LOAD，profile关闭，不加请求预热。两组都关闭`mixed_forward`，`mixed_prefill_tokens=0`。

| 指标 | 4请求/512容量 | 16请求/2048容量 |
|---|---:|---:|
| 输出吞吐 token/s | 851.325 | 870.548 |
| 整批时间 s | 2.406 | 2.353 |
| LOAD引擎启动 s | 19.753 | 21.538 |
| 平均 TTFT ms | 1057.247 | 1038.114 |
| TTFT P99 ms | 1208.293 | 1119.466 |
| 内容间隔均值 ms | 10.333 | 10.044 |
| 内容间隔 P95 ms | 10.096 | 10.374 |
| 内容间隔 P99 ms | 39.042 | 29.894 |
| 内容间隔最大 ms | 44.664 | 45.687 |
| Ready GiB/卡 | 17.006 | 17.246 |
| 峰值 GiB/卡 | 17.633 | 17.873 |
| prefill batch / worker命令 | 21 / 148 | 7 / 134 |

新SAVE端到端25.606s，含启动、28项decode图检查和关闭；归档约375MiB。请求期NVML峰值每卡增加0.240GiB，KV驻留均672MiB。大图不是全部收益来源：原prefill图覆盖6144/8096token，新方案2176/8176token，仅一次2048×16和一次128×1重放，其余批次走eager；真实prefill多80token。采样及不规则形状可能限制图覆盖，下一步应按批次形状定位，而非简单继续加大容量。

全部请求收到首token后、起点晚于该边界的内容间隔，P99 10.165→10.853ms、最大10.752→17.720ms。整体P99下降并不表示纯decode尾部全面改善。

## 最新稳定版同负载对照

北京时间2026-12-08 21:44启动前查询PyPI：SGLang 1.0.0、vLLM 0.35.0。原vLLM 0.34.0环境及基线配置保留，新0.35.0独立安装在data盘；依赖检查、CPU导入/CLI检查通过。新包从本地下载上传并核对PyPI SHA256，其余依赖复用此前离线包。Ember环境/归档不随外部框架升级。

同GPU0–3、同16条prompt和原外部框架参数，各新进程测一次，计时均在h20。外部框架使用native，Ember沿用上方候选LOAD结果。SGLang的Torch/FlashInfer为2.14.1/0.7.4，vLLM为2.14.0/0.7.6.post1；完整版本在各组`server.json`。

| 指标 | Ember大合批 | SGLang 1.0.0 | vLLM 0.35.0 |
|---|---:|---:|---:|
| 吞吐 token/s | 870.548 | 798.124 | 882.353 |
| 平均TTFT ms | 1038.114 | 1123.562 | 789.235 |
| 内容间隔P50 ms | 9.485 | 8.928 | 9.058 |
| 内容间隔P99 ms | 29.894 | 133.617 | 209.360 |
| 最大内容间隔 ms | 45.687 | 281.272 | 268.922 |
| Ready GiB/卡 | 17.246 | 34.467 | 39.031 |
| 峰值 GiB/卡 | 17.873 | 35.383 | 39.197 |

Ember吞吐对SG **+9.07%**、对vLLM **−1.34%**，接近但未确认追平vLLM。其平均TTFT仍比vLLM高248.879ms，常见内容间隔也仍较长；整体尾部与显存优势保留。不能把旧0.34结果到本次0.35结果的变化全部算作Ember优化收益，本轮受控Ember增量为+2.26%。大合批的LOAD引擎启动增加1.784s，需结合服务寿命评估；该计时为引擎启动，不含HTTP客户端准备。

外部32条完整输出一致，SSE规范化与NVML摘要从原始记录重算一致。新环境首次启动包含算子编译、自动调优，均在正式请求计时前；启动日志单独保留。vLLM日志显示默认启用allreduce_rms融合，属于后续可测量的decode候选，尚未在Ember实现。

## 验证、产物与接续

111项执行/调度CPU检查及42项benchmark、decode fastpath/greedy输出检查通过。三组正式LOAD对照各32条请求、诊断两组32条请求均通过文本/重新分词token ID、实际token数和结束标记检查，LOAD四rank零capture。正式数据的SSE P95/P99/最大值及NVML摘要均从原始数据重新计算一致。新SAVE的4rank×7 decode桶重放检查通过，新prefill图由实际C16完整输出验证。

服务器证据目录：

- `experiments/runs/mixed-forward-c16-20261208/`：初版异常、`jit-evidence.json`、框架机制源码证据。
- `experiments/runs/mixed-forward-diagnostic-20261208/`：独立诊断，`probe/rank*.json`记录host及stream区间。
- `experiments/runs/mixed-forward-bucketed-c16-20261208/`：采样候选分桶后的正式对照。
- `experiments/runs/wide-prefill-c16-20261208/`：新SAVE、旧/新容量LOAD、`comparison.json`及新`archive/`。
- 同目录`upstream-latest-latest/`及`latest-comparison.json`：本轮最新外部对照、原始SSE/NVML、实际版本。`upstream.log`保留因版本检查发现0.35.0而在启动前中止的旧尝试。
- `/data/nvme2/kanascale/Ember/maintenance/vllm035-20261208/`：新包哈希、安装日志、freeze及依赖检查；旧0.34环境保持。

当前较优C16配置用 `benchmarks.compare --ember-archive experiments/runs/wide-prefill-c16-20261208/archive --gpus 0 1 2 3`，其余参数沿用此前C16入口；不追加统一mixed或独立mixed预算。所有实验源于服务器主目录，未使用隔离源码快照。诊断hook已从生产worker移除，实验脚本与初版证据保留。

本地/服务器115份源码及benchmark配置一致；baseline配置更新后31项benchmark检查再次通过。全部本任务GPU进程清理、claims释放，22:00–00:00北京时间的GPU0–3预约`r_e932d2c1b45842b191d4f726b581bb60`保留。最后外部对照claim `c_cf3dc09ca40c40659719fa11ab45a091`使用21:44:03–21:53:21，清理证据为`upstream-latest-cleanup.json`。

边界：每组一次固定短波次，只报告趋势；额外诊断和修正后重测因明确异常而执行，未挑选重复轮次。其他用户在GPU4–7运行，可能共享主机资源；HTTP内容间隔含调度/发布，不是GPU kernel耗时。外部框架KV预算、依赖与显存预留不同，不是等资源极限或长期稳态排名。新容量的长上下文、高并发、EOS GPU专项及与统一mixed组合尚未验收，默认4请求与候选默认关闭保持旧配置兼容。请求期编译的时间证据强烈支持异常归因，但未通过删除公共缓存复现实验，也不声称107ms全部来自该kernel编译。
