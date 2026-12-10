# 空闲请求接纳与 prefill 合批

2026-12-08：保留decode通信融合，去掉HTTP重复分词并增加有界空闲接纳窗口。同C16各一次LOAD，HTTP吞吐 **899.380→932.622 token/s（+3.70%）**，内容间隔P99 **39.025→10.241ms**。prefill批次10→4、持久化图覆盖5120→6144token；平均TTFT增加51.535ms，TTFT与请求完成时间P99改善。保留实现和4ms实验配置，窗口默认0，继续复用原归档。

## 诊断与改动

独立诊断记录HTTP分词、引擎提交、接纳和规划的服务器单调时钟。16次提交开始相差1.49ms，首末入队相差3.06ms；首次规划时只接纳8条。后8条已能复用8token前缀，但prefill进度落后；前8条开始decode后，剩余prefill受到192token共享预算约束，被拆成多批。每条HTTP请求实际执行两次encode。

- 新增 `submit_token_ids`，文本入口共用同一请求/EOS/队列路径；HTTP将用于长度校验和usage计数的token ID直接传入，复用一次分词结果。
- `admission_window_ms`仅在引擎无活动请求且已回收pending decode时生效。本次4ms，从第一批出队开始计固定截止时间；不因后续到达延长，达到 `min(max_batch, coalesce_requests)` 提前结束。已有prefill/decode工作时仍立即收取可用请求，不等凑批。
- 保留关闭标记、诊断、取消和EOS的原顺序。参数只影响主机接纳，排除在归档compatibility之外；模型、GPU图、资源容量和首token流水不变。

## 正式对照

Qwen3-32B BF16，H20 GPU0–3/TP4，16条不同prompt、512输入/128输出、C16单波，greedy/ignore EOS。两组均启用decode通信融合、16请求合批、chunk128、context4096、max batch64，mixed预算0、统一mixed前向关闭，使用 `decode-reduce-norm-c16-20261208/archive`。基线为改动前源码，候选为分词复用＋4ms窗口，各一次LOAD，不开profile；AIPerf、raw SSE和20ms NVML均在h20采集。

| 指标 | 基线 | 候选 |
|---|---:|---:|
| 输出吞吐 token/s | 899.380 | 932.622 |
| 平均TTFT ms | 1007.886 | 1059.422 |
| TTFT P99 ms | 1143.986 | 1060.063 |
| 请求完成时间P99 ms | 2275.273 | 2194.273 |
| 内容间隔P50 ms | 8.869 | 8.894 |
| 内容间隔P99 / 最大 ms | 39.025 / 39.946 | 10.241 / 11.708 |
| 全部首token后间隔P99 / 最大 ms | 9.767 / 10.913 | 9.775 / 10.558 |
| prefill批次 / 实际token | 10 / 8128 | 4 / 8192 |
| prefill图覆盖token | 5120 | 6144 |
| mixed迭代 | 6 | 0 |
| Ready / 峰值 / 结束后3秒 GiB每卡 | 17.744 / 18.371 / 18.371 | 17.744 / 18.371 / 18.371 |
| LOAD引擎启动 s | 21.537 | 20.879 |

候选窗口实际仅0.904ms，16条请求凑齐后提前结束。三批2048×16非采样prefill重放持久化图，最后一批采样prefill后统一进入decode，随后127次均为batch16。基线有小批decode和混合执行，候选的稳定decode中位间隔基本不变；吞吐增量来自入场组织和更少的prefill批次。候选多计算64个prefill token，仍缩短了整批完成时间。

平均TTFT上升源于首token发布更集中：原本较早完成的一部分请求现在随整批完成prefill。实际窗口不足1ms，不能将51.535ms平均TTFT差异解释成固定等待。保持原decode优先和活跃请求接纳策略，未以增加已有decode等待换取收益。

## 验证与使用

81项服务器CPU检查通过，覆盖绝对截止时间、提前满批、关闭/诊断顺序、取消、错误传播、EOS冻结、活跃工作不重入等待以及HTTP流协议。32条正式请求输出文本及重新分词token ID与参考一致，SSE结束标记和实际token数通过；两组四rank LOAD零capture。raw SSE/NVML及归档配置差异已独立重算核对，115份生产/benchmark Python文件本地与服务器哈希一致。

直接在服务器 `/home/kanascale/Ember`、HEAD `a91a1bc`加累计dirty源码执行，无隔离源码目录。后续沿用本次配置时，对 `benchmarks.compare` 使用：

```text
--ember-archive experiments/runs/decode-reduce-norm-c16-20261208/archive
--ember-admission-window-ms 4
```

原生CLI对应 `--admission-window-ms 4`。分词复用已进入HTTP默认路径；接纳窗口默认0，不需要新SAVE。

证据：`experiments/runs/admission-c16-20261208/`包含 `admission-trace.json`、`diagnostic-v2/`、正式 `baseline/` / `candidate/`、`comparison.json`、源码哈希和清理记录。首次诊断因SSH复制失败未装入钩子，保留为 `diagnostic/`，不用于时间线归因。脚本、候选patch、原文件备份及CPU日志在 `experiments/results/admission-20261208/`。

GPU0–3使用有效预约 `r_e932d2c1b45842b191d4f726b581bb60`，北京时间12月8日22:00至次日00:00；无新claim，任务进程全部清理，预约保留。

边界：每组一次C16短波次，只报告趋势；未测持续到达和其他并发，孤立请求启用窗口可能额外等待至配置上限。正式对照联合改动分词复用和接纳窗口，未分别消融，不能精确分摊两者贡献；到达顺序和前缀复用仍影响工作量。HTTP内容间隔包含执行、回收和发布，LOAD启动差异不归因于此次主机接纳改动。本轮不重测外部框架，不据旧结果宣称跨框架排名。
