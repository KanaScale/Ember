# 整批 token 预算与统一 mixed 前向

2026-12-08：保留decode通信融合和4ms接纳窗口，新增整批2048-token预算，将可变长度prefill与decode合入已有mixed前向。同C16各一次LOAD，平均TTFT **1064.747→709.082ms（−33.40%）**，吞吐 **902.407→917.437 token/s（+1.67%）**，请求完成P99 **2266.123→2231.455ms**；但全程内容间隔P99 **29.237→263.408ms**。保留实现为默认关闭的候选，现有合格配置不变：本轮同时改善平均TTFT和吞吐，尚未保住流式尾延迟。

## 实现与假设

上一轮4请求工作集仍固定chunk128，每批只有512行。此次目标是既提前完成部分prompt，又维持大批GEMM效率。新增运行期 `batch_token_budget`，decode先按原顺序选择并保护页，再把剩余预算分配给最早未完成的prefill；单请求不再受128-token轮转上限限制。预算包含decode行，必须不超过已有 `prefill_capacity`，与独立 `mixed_prefill_tokens` 互斥。

候选预算2048：无decode时可一次处理4×512-token prompt；有4条decode时，剩余2044行可容纳512/512/512/508。部分完成的prompt在后续批优先继续。沿用原prefix/COW/页压力、EOS、设备token future和完成围栏。已有 `mixed_forward` 将decode行放在prefill行前部，通过统一模型前向执行；纯decode仍使用原持久化融合图。

该字段只改变调度，排除在归档compatibility之外，默认0保持旧策略。既有归档已有2048行存储，动态attention规划支持长查询，无需新SAVE。未命中现有形状的采样/mixed批走原eager前向，LOAD不capture，不扩展归档图。本轮未改变GEMM/kernel或图生命周期。

## 正式对照

Qwen3-32B BF16、H20 GPU0–3/TP4、context4096、max batch64；16条prompt、512输入/128输出、C16单波、greedy/ignore EOS。两组均使用 `decode-reduce-norm-c16-20261208/archive`、16请求接纳上限、4ms窗口、mixed独立预算0，保留所有既有优化。基线为固定chunk128及分离执行；候选为2048总预算及统一mixed。各一次新进程LOAD，无请求预热、无profile；AIPerf0.14.0、raw SSE和NVML均在h20本机采集。

| 指标 | 基线 | 候选 |
|---|---:|---:|
| 输出吞吐 token/s | 902.407 | 917.437 |
| 整波窗口 s | 2.269485 | 2.232306 |
| 平均 TTFT ms | 1064.747 | 709.082 |
| TTFT P99 ms | 1117.498 | 1090.594 |
| 请求完成时间 P99 ms | 2266.123 | 2231.455 |
| 内容间隔 P50 ms | 8.905 | 8.904 |
| 内容间隔 P99 / 最大 ms | 29.237 / 37.561 | 263.408 / 267.949 |
| 全部首token后间隔 P99 / 最大 ms | 9.993 / 13.724 | 10.242 / 11.948 |
| prefill批次 / 实际token | 6 / 8184 | 4 / 8128 |
| prefill图重放 / 覆盖token | 2 / 2176 | 0 / 0 |
| 统一mixed批次 / decode行 | 0 / 0 | 3 / 23 |
| Ready / 请求峰值 / 后3秒 GiB每卡 | 17.744 / 18.371 / 18.371 | 17.744 / 18.371 / 18.371 |
| LOAD引擎启动 s | 21.541 | 21.581 |

两组空闲窗口均约4.069ms，首次均接纳15条，最后1条随后到达；客户端请求开始跨度分别0.364/0.673ms，不等于引擎入队跨度。与此前16条全部一起接纳的932.231 token/s波次形状不同，此次917.437不能宣称优于历史最好结果。两组首批接纳数量相同，prefill推进和前缀复用随新策略改变：候选多复用56个token。

候选首token分四批约在整波开始后294/559/827/1091ms出现；基线15条约1060–1061ms、最后1条1127ms。候选23个超过50ms的内容间隔全部在所有请求拿到首token之前结束。稳定decode中位数不变、P99接近，回退来自已开始输出的请求与大prefill同批执行：decode优先入批不等于它能提前完成本次前向。

最近vLLM0.35.0参考为896.124 token/s、平均TTFT754.807ms、内容间隔P99 209.275ms。候选吞吐/平均TTFT数值较好，但流式P99更差，且vLLM未在本轮重测；不能据此宣称全面追平。

## 验证与使用

80项服务器CPU检查通过，覆盖整批上限、完整/部分prompt、混合attention页表、device future、原策略兼容、prefix/COW/页压力重算、EOS及HTTP协议。Windows无Torch，相关mixed模型检查转到服务器完成。32条正式请求文本与重新分词token ID全部匹配参考，SSE结束和usage通过，四rank零LOAD capture；raw SSE/normalized/NVML独立重算一致，测量期间生产身份未变。

保留五份生产/benchmark入口增量及两个测试文件。复现候选在原命令上使用：

```text
--ember-archive experiments/runs/decode-reduce-norm-c16-20261208/archive
--ember-admission-window-ms 4
--ember-batch-token-budget 2048
--ember-mixed-forward
```

原生CLI对应 `--batch-token-budget 2048 --mixed-forward`，同时保持原合格资源和relay配置。默认预算0、mixed关闭；不开候选仍为原先低间隔配置。

服务器证据 `experiments/runs/token-budget-c16-20261208/` 含两组完整命令/config、原始流、输出验证、NVML、LOAD诊断、`analysis.json`、CPU日志和源码哈希。脚本、修改前备份、候选patch及轻量副本在 `experiments/results/token-budget-20261208/`。沿用服务器主目录HEAD `a91a1bc`加累计dirty源码，115份Ember/benchmark Python文件本地与服务器一致，未用隔离源码。有效GPU预约 `r_e932d2c1b45842b191d4f726b581bb60`覆盖本轮，无新claim，进程已清理、reserve保留。

边界：各一次C16短波次，+1.67%仅为本轮趋势，调度与统一mixed联合变化未单独消融；动态前缀和入场形状影响实际工作量。HTTP间隔包含GPU执行、回收及发布，不是单kernel耗时；后首token窗口不代表全程尾延迟。未验证长prompt持续到达的公平性或其他配置，不默认启用；后续需解决大mixed批的输出等待，而非仅扩大预算或补采样图。
