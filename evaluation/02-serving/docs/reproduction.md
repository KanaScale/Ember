# 2.6 数据与复现

**原始数据已下载并校验。** 本地和 h20 均从专题目录的 `data/raw/` 读取，7 个原始文件合计 445,890,546 字节。h20 实际存放在 `/data/nvme2/kanascale/Ember/experiments/runs/evaluation-serving-20261229/raw/`。仓库忽略原始文件，保留[固定版本、下载地址及源摘要](../data/sources/sources.json)与[本地 SHA-256](../data/sources/SHA256SUMS)。

## 固定样本与累计完成时间

主实验使用[固定清单](../data/inputs/traces/)。[配置副本](../config/qwen3-32b.config.json)来自 h20 实验实际使用的 Qwen3-32B 目录，路径和 SHA-256 在[实验配置](../config/serving.json)中。以 `max_position_embeddings` 为准，先保留输入和输出均为正、两者之和不超过模型默认上下文的请求。输入按 ID 直接提交，禁用额外模板和特殊 token。五组共用[清单摘要](../data/inputs/traces/SHA256SUMS)、[配置与采样信息](../data/inputs/traces/metadata.json)及[排除记录](../data/inputs/traces/excluded.csv)。后者逐行列出正长度请求中超出模型范围的记录，`in_window` 标识是否影响在线回放。

| 离线负载 | 请求数 | 抽取方式 |
|---|---:|---|
| Azure LMM | [4,096](../data/inputs/traces/azure.csv) | 联合长度分层 |
| Mooncake Conversation | [2,048](../data/inputs/traces/conversation.csv) | 取可处理序列的中间连续区间 |
| Mooncake Tool & Agent | [2,048](../data/inputs/traces/toolagent.csv) | 同上 |
| BurstGPT | [4,096](../data/inputs/traces/burst.csv) | 按可处理记录数用最大余数法分配，卷内分层，三卷各 567 / 1,528 / 2,001 条 |

[抽样脚本](../scripts/sample_traces.py)按输出、输入长度向下取整的以 2 为底的对数分层，层内按实际输出长度稳定排序。若池中有 M 条、需取 K 条，按零基位置 `floor((2i+1)M/(2K))` 选取，i 从 0 到 K−1。最后按时间、卷、行号还原顺序。Mooncake 的起始位置为 `floor((M-K)/2)`，不打乱前缀。全过程确定性，无随机种子。见[各源分布偏差](../data/inputs/traces/stats.csv)，各源样本与本源可处理池比较，另报相对于全部正长度请求的请求、输入和输出覆盖率。

每份文件的 `request` 从 1 开始，`trace` 和 `row` 唯一定位原始记录。调用 `workloads.input_ids(trace, row, input_tokens, hashes)` 重建输入，Mooncake 将 `hash_ids` 解析为整数列表，其他源传入 `None`。校验 `input_sha256` 后按 `output_tokens` 生成。两条 Mooncake 仅在筛选后的序列中连续。BurstGPT 离线按时间跨卷拼接，较早完成点主要反映第一卷。独立的[六个在线窗口](../data/inputs/traces/online.csv)保留原始到达间隔。

将离线终态记录传给 [metrics.completion_times](../scripts/metrics.py)。每条包含一基 `request`、布尔 `ok` 和同机单调时钟的绝对 `done_ns`。成功要求收到完整文本且长度和输出校验通过。传入同一进程的 `process_ns`（父进程发起 Popen 前）、`ready_ns`、`expected`（清单总数）。输出每个 N 的完成请求号、距启动秒数和距 Ready 秒数，另报失败和缺失条数。所有统计在计时后完成。

## Azure LMM 离线实测

[五组报告](azure.md)使用同一份 [4,096 条清单](../data/inputs/traces/azure.csv)。[运行证据](../data/azure/evidence.json)逐组记录原始事件目录、时间、运行命令、模型上下文、权重驻留、验收、归档与文件摘要。表中 A、B、V、S、C 分别代表 Ember + Native Ops、Ember + vLLM Ops、vLLM、SGLang、SGLang + Foundry。Ember 使用 Foundry v4，Native Ops 混合注意力使用分流策略，vLLM Ops 采用 FA3 按步共享调度、切分上限 32、Q 视图和解码归约 PDL。外部引擎版本为 vLLM 0.36.0、SGLang 1.0.1 和 Foundry 0.1.0。

[离线驱动](../scripts/run_offline.py)启动[工作进程](../scripts/offline_worker.py)。两组 Ember 的[部署入口](../scripts/azure_cases.py)负责绑定对应的 LOAD 参数。实测证据保留采集时的命令和路径。

在 h20 仓库根目录执行下列命令，用 CPU 从原始事件复算。首条命令读取五组证据中的目录和哈希，输出到独立目录。第二条从论文数据目录生成 PDF、SVG 和 PNG，需要 ReportLab、pypdfium2 和 Pillow。

```sh
python evaluation/02-serving/scripts/azure_report.py evaluation/02-serving/data/azure/evidence.json experiments/runs/azure-verify
python evaluation/02-serving/scripts/azure_plots.py
```

[逐请求记录](../data/azure/requests.csv)中各时间戳相对进程创建前，以纳秒计。前缀、首 token 和完整 ID 的对照以 A 组为参照，[输出核对](../data/azure/agreement.csv)另列所有十组配对。[累计时间全表](../data/azure/completions.csv)各列分别将完整回复时间排序后转为秒。[八个观测点](../data/azure/milestones.csv)另含距 Ready 的时间和累计输出数。[排空分解](../data/azure/breakdown.csv)用倒数第三、第二和最后一条完整回复的时间划分阶段。[显存记录](../data/azure/memory.csv)按逻辑 rank 排列。[验收](../data/azure/controls.csv)来自独立进程，不计入整批时间。

## 排期怎么算

[估时脚本](../scripts/estimate.py)输出[五组排期](../data/paper/schedule.csv)和[在线、离线逐项耗时](../data/paper/costs.csv)，时间列单位为秒。后者有 50 行，按 `set`、`mode` 和 `dataset` 区分。各组独立使用自己的实测值。

1. 从 [C64 分段](../data/c64/segments.csv)取无请求开始或结束输出的第 2、3、6 段，以总 token 数除以总时长估计解码速率。用[整批耗时](../data/c64/summary.csv)扣除按此速率推算的解码时间，剩余时间摊到输入，得到含调度成本的预填充速率。
2. 以输出数量加权的平均上下文 `x+(y−1)/2` 估计 KV 可容纳的并发数，上限为该组 C64 最大重叠输出流数。按有效并发占比线性折算解码速率。Mooncake 按请求顺序模拟 131,072 token 的 LRU 缓存，键包含父前缀，按 512 token 整块计入连续命中。总长超过历史 C64 测量范围时，按未命中输入成本的 1.25 倍排期。该系数仅影响估时，所有选中请求保持原长。
3. 离线累加预填充和解码耗时。在线按每条到达更新剩余工作量，下一条从原计划到达与前一条估计完成的较晚者开始累加，至少计 300 秒，超出部分记为排空。两者的 `wall_s` 均另加一次 [2.5 独立预热](../../01-end-to-end/warmup.csv)和[正式短测进程总耗时](../../01-end-to-end/processes.csv)的正反序均值。离线 `pre_popen_to_last_s` 仅加 Ready 时间，用于估算实验计时本身。
4. 慢速情景 `stress_s` 取消前缀抵扣，将全部输入按基准成本的 1.5 倍、解码按并发修正后成本的 2 倍计算。上述系数是排期假设。估时不包含首次编译、长上下文适配、SAVE、故障重试或等待卡组的时间。慢速情景不构成耗时上限，排期数值不能用于比较引擎性能。

## 人工 C64 实测

2026-12-29 北京时间 17:50:35–17:59:44，h20，分配 `c_f3b1075a42174415b02e3d970c9bb2e0` 已释放。服务器根目录 `/home/kanascale/Ember`，提交 `0d2268b` 加当时未提交改动。原始目录为 `experiments/runs/evaluation-serving-20261229/c64`，子目录 A、B、V、S、C 分别对应 Ember 原生、Ember 复用 vLLM 算子、vLLM、SGLang、SGLang + Foundry。五组前后的 `identity.before` 与 `identity.after` 共十份摘要一致，完整差异见各组 `workspace.diff`。原始目录中的 `run.py` 绑定该次分配的截止时间，仅作执行记录。

| 文件 | 内容 |
|---|---|
| [工作簿](../data/c64/results.xlsx) · [汇总](../data/c64/summary.csv) | 正式测量、延迟分位数、按时间加权的在途数、首末 token 区间最大重叠数、每卡 KV 物理预算折合的 token 数。缺失计数留空 |
| [逐请求](../data/c64/requests.csv) · [逐 token](../data/c64/tokens.csv.gz) | 每组 request 从 1 开始，prompt_index 按原数组从 0 开始，输出 position 从 1 开始。纳秒相对本组首条正式请求提交，指标单位 ms |
| [分段](../data/c64/segments.csv) · [预热](../data/c64/warmup.csv) | 每段 16,384 个输出，首段从首次提交开始，边界为左开右闭。分段结束于最后一个 token，整批结束于完整文本返回。预热 positions 从 1 开始 |
| [逐卡峰值](../data/c64/memory.csv) · [采样序列](../data/c64/nvml.csv.gz) | 每卡分别保留全部请求、正式长请求和进程全程峰值。采样时刻相对首条正式请求提交，warmup 覆盖首条短请求到最后一条短请求结束 |
| [执行证据](../data/c64/evidence.json) · [实验配置](../config/serving.json) | 运行参数、环境、引擎实际选择、归档、文件摘要、输出 ID 摘要与分配回执。Ember 的容量按每卡 KV 字节预算除以每页字节数再乘页长，外部基线读取实际 KV 容量 |

在 h20 的 `evaluation/02-serving/` 中复算，无需占用 GPU。第一步读取五组原始事件、参考输出和显存序列，核验输出并对照运行时统计。第二步在安装了 ReportLab 的环境中运行，[绘图脚本](../scripts/c64_plots.py)只读取 [summary.csv](../data/c64/summary.csv)，生成 SVG 与嵌入字体的 PDF。论文图使用 ReportLab 4.4.9 和 Arial，吞吐、延迟两图宽 514 pt，分段耗时图宽 252 pt。工作簿是测量结果的独立快照。

```bash
PY=/home/kanascale/ember-baselines/envs/sglang-foundry-seeded-b8eab/bin/python
"$PY" scripts/c64_report.py ../../experiments/runs/evaluation-serving-20261229/c64 --out /tmp/ember-c64-recalc
python scripts/c64_plots.py
```

## 来源及引用

| 来源 | 取数与解释 | 引用 |
|---|---|---|
| [Azure LMM 2025](https://github.com/Azure/AzurePublicDataset/blob/77ed9f007086c68a9780a2091a1259523fef508d/AzureLMMInferenceDataset2025.md) | `AzureLMMInferenceTrace_multimodal.csv.gz`。UTC 到毫秒，输入取 ContextTokens，输出取 GeneratedTokens。1,000,000 条中 500,000 条带图像。保留 NumImages 供分层分析，按总上下文长度重建语言模型输入。 | Qiu 等，ModServe，SoCC 2025。[署名许可](https://github.com/Azure/AzurePublicDataset/blob/77ed9f007086c68a9780a2091a1259523fef508d/LICENSE) |
| [Mooncake FAST ’25](https://github.com/kvcache-ai/Mooncake/blob/d44ebc29d1a784dac1f199e6afa3246a33499ce6/FAST25-release/README.md) | `traces/` 下 Conversation 和 Tool & Agent 各自回放。毫秒时间戳，input_length、output_length，hash_ids 每块 512 token。另存 Synthetic 的 3,993 行，仅作备选合成对照。 | Qin 等，[Mooncake，FAST ’25](https://www.usenix.org/conference/fast25/presentation/qin) |
| [BurstGPT v2.0](https://github.com/HPMLL/BurstGPT/releases/tag/v2.0) | 下载 `BurstGPT_1/2/3.csv` 三个含失败的原始分卷，按卷报告。Timestamp 秒转毫秒，使用 Request tokens 和 Response tokens，逐行核对 Total tokens。第三卷另有 Session ID 与 Elapsed time。 | Wang 等，[BurstGPT，KDD 2025](https://doi.org/10.1145/3711896.3737413) |

## 负载身份

- [人工请求](../data/inputs/c64/prompts.json)与 [逐条校验值](../data/inputs/c64/artificial.csv)来自 h20 的 `experiments/runs/vllm-ops-20261229/bench4A/load/prompts.json`，与 `bench4Bfix`、`bench4V036` 相同。数组前 5 项预热，后 128 项计时。文本摘要按 UTF-8，token ID 摘要按小端 uint32 数组计算。
- [分布统计](../data/sources/profile.csv)按源文件列出行数、时间范围、输入输出及总长分位数。先标记输出为零，再标记剩余输入为零的记录，两类互斥。分位数和 token 总量只统计输入输出均为正的记录。Azure 时间为 Unix 毫秒，其余沿用文件相对时间。
- [全源覆盖率](../data/sources/coverage.csv)的 `all` 是完整有效集合。其余各行直接按输入加输出不超过上限筛选。原始行号从 1 开始，不含表头，按时间戳稳定排序，同毫秒按行号。将顺序中的行号打包成小端 int64 后计算 SHA-256。用 [load 和 eligible](../scripts/workloads.py) 在本机按文件重建，无需复制上千万行数据。
- [原始窗口](../data/sources/online.csv)按每份文件全部有效记录的第 `floor(N/2)+1` 条取时间中心，向前和向后各 150 秒，左闭右开。冻结行号、时间、相对窗口起点的到达毫秒、两种长度、两个容量标志及输入摘要。调整可用上下文时维持原始到达间隔。
- [输入生成器](../scripts/workloads.py)按源和行号确定 Azure、BurstGPT 输入，Mooncake 按文件及块 ID 生成相同前缀，尾块截到实际输入长度。两字节小端数加 256，ID 范围 256–65,791，低于该分词器首个特殊 ID 151,643。生成后以 token ID 直接送入各引擎。保留同一文件中原有的重复请求。BurstGPT 的 Session ID 不推导共享前缀，Elapsed time 不作为服务延迟。

## 复算

在 `evaluation/02-serving/` 下运行。样本写入 `data/inputs/traces/`，排期 CSV 写入 `data/paper/`。下载与校验仅用 Python 标准库及 curl，统计和制图使用 NumPy、pandas 2.x 或更高版本。h20 已有环境为 `/home/kanascale/ember-baselines/envs/sglang-foundry-seeded-b8eab/bin/python`。

```bash
# 仅在缺少原始文件时下载
python scripts/datasets.py --download
python scripts/datasets.py
python scripts/workloads.py
python scripts/model_default.py
python scripts/sample_traces.py
python scripts/estimate.py
python scripts/coverage_plot.py
python scripts/workloads.py --tokenizer /home/kanascale/data/models/Qwen3-32B/tokenizer.json
python scripts/metrics.py ../../experiments/runs/vllm-ops-20261229/bench4A/load
```

在 h20 上给 `scripts/model_default.py`、`scripts/sample_traces.py` 添加 `--live`，直接读取模型文件并校验。独立复算时可用 `python scripts/sample_traces.py --live --out /tmp/ember-check`，然后在该目录执行 `diff SHA256SUMS /home/kanascale/Ember/evaluation/02-serving/data/inputs/traces/SHA256SUMS` 和 `sha256sum -c SHA256SUMS`。两端清单摘要及排期逐字节一致。

最后两行在 h20 上分别使用 tokenizers 复核人工输入、从历史日志复算指标。正式运行另外记录引擎身份、原始行号、请求和输出摘要、计划到达、实际提交、首末 token、完成时间、成功状态、抢占和显存。原始事件放在数据盘，论文汇总表与图放在本专题。

**解释范围**　上述轨迹没有原始提示文本。Azure 衡量等长语言模型负载，未计入视觉编码。Mooncake 块内还原保留公开的前缀等价关系。各源分别使用原始 token 数，原服务分词器、模型和会话语义不随长度一起恢复。
