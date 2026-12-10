# Decode 通信与残差归一化融合

2026-12-08：借鉴当前 vLLM 的 FlashInfer NVLink all-reduce＋残差 RMSNorm 融合，已接入 Ember 的原生 SAVE/LOAD。固定同批入场吞吐 **+2.75%**，decode 中位间隔 **−5.94%**；正式 HTTP C16 吞吐 **−0.17%（持平）**。保留候选 `decode_reduce_norm`，默认关闭。下一优先级是请求接纳与 prefill 合批的一致性。

## 判断依据与实现

旧算子对照关闭了通信融合，不能用于判断当前 vLLM 0.35.0。此次先采集实际 C16 decode：Ember 每步129次通信约0.983ms、128次残差归一化约0.412ms、图内拷贝约0.147ms；vLLM 实际执行129次 `oneshotAllreduceFusionKernel`，合计约0.924ms。两边四类主干 GEMM 的选择与耗时接近，优先优化反复执行的通信边界。

Ember 原环境 FlashInfer 0.7.4 的小型检查：batch1/16/64数值误差检查通过，128组通信＋归一化从1.501降至1.101ms。随后在已有 TPCollective 与残差模型路径中推迟 row GEMM 的归约，把归约、残差相加、RMSNorm合成一次kernel；覆盖64层attention输出、层间MLP输出及最终norm，embedding仍独立归约。prefill继续使用原私有collective。

新增 `ember/reduce_norm.py`；SAVE捕获融合图，资源合同记录后端源码哈希、工作区容量、阶段与输出所有权。LOAD创建本进程NVLink映射及peer表，重绑multicast/local/table指针，重置Lamport状态；工作区由图资源租约保活，图销毁后释放。禁用PDL，未引入vLLM/SG模型执行器。新选项进入归档身份，需要新SAVE，旧归档兼容。

## HTTP 正式对照

Qwen3-32B BF16、H20 GPU0–3/TP4、不同prompt的512输入/128输出、16请求C16单波、greedy/ignore EOS。沿用16请求合批归档、chunk128、max batch64、context4096，mixed预算0、统一mixed前向关闭；仅切换decode融合。h20同机AIPerf计时、20ms NVML采样，每组一次LOAD，profile关闭。

| 指标 | 原版 | 融合 |
|---|---:|---:|
| 吞吐 token/s | 882.339 | 880.869 |
| 平均TTFT ms | 1033.740 | 1065.295 |
| 内容间隔P50 ms | 9.421 | 8.864 |
| 内容间隔P99 / 最大 ms | 36.852 / 40.134 | 37.900 / 42.697 |
| 全部首token后间隔P99 / 最大 ms | 10.272 / 12.032 | 9.644 / 10.186 |
| Ready / 请求峰值 GiB每卡 | 17.246 / 17.873 | 17.744 / 18.371 |
| LOAD引擎启动 s | 21.202 | 21.472 |
| prefill批次 / 实际token | 7 / 8160 | 14 / 8082 |
| prefill图覆盖token | 4096 | 4224 |

融合版更早出现小批decode，入场被拆为更多prefill批次。客户端发起16条请求的跨度分别仅0.674/0.590ms；客户端同时发起并不保证引擎同批接纳。GPU稳定段改善没有转化为本轮HTTP整批吞吐改善。

## 固定入场归因检查

为区分执行收益和入场形状，另外用现有 `submit_many` 将相同16条prompt一次入队，两组新进程各一次LOAD。两边均4批prefill、8192token、127次batch16 decode；计时包括tokenization到所有future返回，使用服务器单调时钟。

| 指标 | 原版 | 融合 |
|---|---:|---:|
| 吞吐 token/s | 903.206 | 928.075 |
| 平均首token ms | 1061.065 | 1061.888 |
| token发布间隔P50 ms | 9.429 | 8.869 |
| token发布间隔P99 / 最大 ms | 10.065 / 13.623 | 10.697 / 18.434 |

固定入场吞吐+2.75%，两种计时路径的decode中位间隔均改善约5.9%。固定入场P99回退，最大停顿均在首token到第二token，不能宣称全面改善尾延迟。此结果作为执行收益证据，不能替代HTTP benchmark，也不与外部框架HTTP跑分直接比较。

## 验证与证据

服务器主目录 `/home/kanascale/Ember`，HEAD `a91a1bc`加累计dirty源码；115份生产/benchmark Python文件与本地哈希一致。57项相关CPU检查通过。新SAVE端到端25.862s，4rank×7 decode桶的graph/eager输出检查通过；32条HTTP输出的文本/重新分词token ID、32条固定入场输出的实际token ID均与参考一致，四rank LOAD均零capture。HTTP raw SSE、NVML与摘要独立重算通过。

- `experiments/runs/decode-mechanism-20261208/`：Ember `diagnostic/ember`、vLLM `diagnostic-v3/vllm` 的Nsight原始轨迹及kernel摘要；`micro/`含四rank数值及计时。前两轮vLLM钩子未触发采集，记录保留，不用于性能结论。
- `experiments/runs/decode-reduce-norm-c16-20261208/`：`archive/`、SAVE检查、`baseline/`、`candidate/`、`comparison.json`、`cohort-*`、`cohort-comparison.json`、源码哈希和清理记录。
- `experiments/results/decode-mechanism-20261208/`：候选增量patch、实验/分析脚本、CPU日志及本地证据包。

使用有效预约 `r_e932d2c1b45842b191d4f726b581bb60`，GPU0–3，北京时间22:00–00:00；本轮无新claim，作业全部清理，预约保留。

边界：各组一次，只说明所选Qwen3/TP4/C16配置的趋势；候选仅支持BF16 Qwen3 fastpath，未做其他并发、持续到达或长上下文验收。Nsight数值取rank0内部13次图的均值，包含同步等待且profiler会扰动；vLLM的LM head/采样在主图外，不能直接比较两边图总跨度。HTTP批次差异与固定入场实验支持入场形状影响收益，但未精确分摊tokenization、HTTP线程调度和GPU竞争的贡献。FlashInfer工作区约512MiB/卡，实际NVML增加510MiB/卡。固定入场尾部回退未归因，本轮未重测外部框架的正式吞吐，不据旧数字宣称追平。
