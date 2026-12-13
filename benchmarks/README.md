# Ember serving benchmark

统一使用 **AIPerf 0.14.0 → OpenAI `/v1/completions`**，对比 Ember、普通 SGLang、vLLM。框架只负责服务，客户端、冻结输入、请求参数和指标口径共用。SGLang + Foundry 若需要可另加 target，不与普通 SGLang 合并。所有正式请求和计时在 h20 同机执行。

已实现：原生 Ember HTTP 适配、数据冻结、命令计划、显式执行、并发/持续到达两类负载、独立预热、逐请求校验、原始 SSE 留存及 JSON/Markdown 对比报告。2026-12-08 完成26项CPU检查、真实AIPerf正常/空流/错误流验收，以及 **Ember LOAD、正常SGLang、vLLM各一次128输入/128输出GPU联调**，三组输出与历史参考逐token一致。见[验收记录](../docs/experiments/2026-12-08-benchmark-validation.md)。

已有三方 runner 继续负责模型微基准、SAVE/LOAD启动和资源计时；这里复用成熟客户端补齐统一服务压测，不替代历史证据或另造压测器。当前实际锁定的是 AIPerf Completions parser，没有把 SGLang parser 的请求格式改成 Ember token-ID 流。已有原生适配层继续作为标准协议入口。

## 文件与环境

- `core.py`：准备数据、SHA256 manifest、三框架统一命令。
- `ember_server.py`：直接调用 `DistributedEngine.generate_stream`，无 HTTP 代理跳转，不改调度/执行代码。
- `runner.py`：真实运行只允许服务器主目录、有效 GPU 分配和独立服务；失败留证据，只清理自己创建的客户端进程组。
- `report.py`：逐请求长度/错误校验、goodput、严格按输入身份分组。
- `stream_audit.py`：独立检查raw SSE的非空文本、finish_reason、usage和`[DONE]`，重算首内容TTFT并核对AIPerf；HTTP200或token-ID JSON不能单独算成功。
- `gpu_smoke.py`：复用旧runner的环境/Ready/本任务进程清理，一种短请求配置验收三个现有后端；联调结果标记为不可用于性能排名。
- `compare.py`：共用相同启动/清理与测量实现，默认512输入/128输出、16请求、C16的单波正式对照，标记为`serving-benchmark`。已有[三框架实际结果](../docs/experiments/2026-12-08-benchmark-balanced-c16.md)。
- `configs/core.json`：历史七场景 + 512 token 长 decode C1/C16；每单元一次。
- `configs/rate.json`：混合长度持续到达，120/240/480 个独立 prompt，默认 Poisson 1/2/4 req/s。

服务器主目录：`/home/kanascale/Ember`。独立客户端环境：`/data/nvme2/kanascale/envs/ember-benchmark`。不在推理环境安装 AIPerf，不升级合格 Torch/FlashInfer。完整 Linux CPython 3.12 依赖固定于 `requirements-linux.lock`。

本次采用本地下载 Linux wheels 后上传，139 个文件 SHA256 核对通过，离线安装。wheelhouse 与哈希位于 `/data/nvme2/kanascale/Ember/maintenance/benchmark-client-20261208/`；后续可在 CPU 环境离线安装：

```bash
uv --no-config pip install --python /data/nvme2/kanascale/envs/ember-benchmark/bin/python \
  --no-index --find-links /data/nvme2/kanascale/Ember/maintenance/benchmark-client-20261208/wheels \
  -r benchmarks/requirements-linux.lock
```

## 准备与计划：不访问推理服务

```bash
cd /home/kanascale/Ember
BENCH_PY=/data/nvme2/kanascale/envs/ember-benchmark/bin/python
AIPERF=/data/nvme2/kanascale/envs/ember-benchmark/bin/aiperf
$BENCH_PY -m benchmarks prepare --suite benchmarks/configs/core.json \
  --fixture experiments/runs/three-way-workspace-20261208/fixture.json \
  --output experiments/runs/benchmark-prepared-new/core
$BENCH_PY -m benchmarks plan --prepared experiments/runs/benchmark-prepared-new/core \
  --target ember --scenario balanced_c16 --aiperf "$AIPERF" \
  --output experiments/runs/benchmark-run-new/ember-balanced
```

本次已生成可用数据：`experiments/runs/benchmark-prepared-20261208/{core,rate}`，以及 **36 份计划，执行数为 0**。同一套 prepared 目录供全部框架读取，禁止逐框架重新随机生成。持续到达扩展样本在开头放置唯一请求编号，再用本地 tokenizer 按原长度截取、验证文本/token round-trip，防止把循环复用 16 个 prompt 误测成整段热缓存。

`cold` 指独立新服务、没有客户端预热；同一批内共享前缀带来的缓存命中仍属于该场景。`full_prompt_warm` 是**整段 prompt 重复**，按顺序预热每行一次，预热单独导出和校验，不进入正式指标。只热公共前缀、后缀冷需要另一份明确设计的数据，不能用此场景替代。

## Ember 原生适配层

独立入口接受现有 `ParallelConfig` JSON，直接使用当前合格 LOAD 归档和全部累计优化。配置由本次实际实验配置转换，不能从默认 ParallelConfig 猜测性能基线。使用已验收推理 Python 及原 Runtime/BLAS 环境，而非 benchmark 客户端 Python。

```bash
# 以下为实验结束、取得有效分配之后的启动模板，本次未执行。
CUDA_VISIBLE_DEVICES=4,5,6,7 "$QUALIFIED_INFERENCE_PYTHON" -m benchmarks.ember_server \
  --config "$QUALIFIED_TP_CONFIG_JSON" --model-name Qwen3-32B \
  --port 32280 --ignore-eos --allocation-id "$ALLOCATION_ID"
```

支持 `/health`、`/v1/models`、流式及非流式 `/v1/completions`。当前合同为单字符串 prompt、greedy、`n=1`；未支持的采样/stop/logprobs/echo 参数返回 400。SSE 发送增量文本、结束原因、可选 usage 和 `[DONE]`；空内容/usage 包不是 token。UTF-8 不完整字符先保留，避免输出随后会被重写的替换字符。

固定长度性能测量要求全部框架 `ignore_eos=true`。Ember 适配进程在开始接纳前一次性设置现有 EOS override，不逐请求改共享状态；与进程策略不符的请求拒绝。普通 EOS 服务不传 `--ignore-eos`，可单独作正确性测试。

SGLang/vLLM 使用各自原生 OpenAI 服务，统一模型别名 `Qwen3-32B`、TP4、BF16、上下文上限4096及相同模型/tokenizer；保留各自正常优化并记录配置，另记录显存预算/最大活动请求/缓存/图策略。具体合格启动命令和版本由正式实验确定，不能用此客户端安装锁升级框架。

## 正式执行与报告

正式压测须待用户允许、现有实验结束后，使用 gpu-scheduler 查询并持有有效分配。每场景启动独立新服务；客户端不会启动/重启/停止推理服务，也不会获得或释放其他任务的 allocation。服务作业 owner 负责结束后关闭模型进程、释放本任务 claim、保留 reserve。

填写 `configs/server-manifest.example.json` 的实际 revision、模型、GPU、启动参数及 fresh/dedicated 状态，另附 Runtime/归档/model 哈希等证据；不可填示例占位符。框架身份来自操作者清单，HTTP 本身不会证明这些配置。

```bash
$BENCH_PY -m benchmarks run --prepared experiments/runs/benchmark-prepared-20261208/core \
  --target ember --scenario balanced_c16 --aiperf "$AIPERF" \
  --output experiments/runs/benchmark-run-new/ember-balanced \
  --execute --allocation-id "$ALLOCATION_ID" --server-manifest "$SERVER_MANIFEST"
$BENCH_PY -m benchmarks summarize --runs "$EMBER_RUN" "$SGLANG_RUN" "$VLLM_RUN" \
  --output experiments/results/benchmark-report-new
```

不加 `--execute` 的 `run` 只输出计划。输出目录必须全新。固定并发与到达率分开，rate 不额外加 concurrency 上限；默认每请求120秒超时、每阶段900秒上限。不同 suite/dataset/client/model 或 CPU mock 分组保留；同组重复 target 不取最好值，也不自动平均。

已取得GPU4–7有效分配且三框架环境就绪时，可用共用入口一次跑完一个负载：

```bash
$BENCH_PY -m benchmarks.compare \
  --comparison-config experiments/runs/comparison-v2-20261208/config.json \
  --output experiments/runs/benchmark-balanced-c16-new --aiperf "$AIPERF" \
  --allocation-id "$ALLOCATION_ID"
```

默认三框架各一波，Ember复用已有LOAD归档；SG/vLLM使用下述配置指定的独立原生环境，服务启动不计入请求期吞吐。`--scenario short_decode`可选已验收短请求；其他配置仍使用`prepare/plan/run`。原始回复按prompt关联历史参考，不依赖并发完成顺序；token/文本一致性单独记录。

2026-12-08起，正式`benchmarks.compare`默认读取`configs/baselines.json`中的独立上游环境，在启动前核对PyPI最新正式版与实际安装版本；发现过时或无法核验即停止，先更新环境再测。当前SGLang 1.0.0、vLLM 0.35.0均已通过[真实C16验收](../docs/experiments/2026-12-08-framework-parity-c16.md)，旧vLLM 0.34.0环境与结果保留。配置固定本次安装版本用于复现，不代表永远最新。新环境和缓存放data盘，保留旧安装及结果；`--historical-baselines`仅用于明确的历史复现。`gpu_smoke`仍可复现原协议验收，验证新版时须显式传`--baseline-config benchmarks/configs/baselines.json`。此规则不升级Ember归档依赖，也不要求每次升级固定测量客户端AIPerf。

新版首次使用可能在Ready后的第一批请求中仍触发准备工作。本次SG首次TTFT约7.09秒，保持参数不变的新进程异常复核为1.12秒；两份结果均保留。首次使用与已有编译缓存的结果须明确区分，不能用复测覆盖首次记录，也不能把该差异直接归为稳态decode性能。

显存对照在同一命令追加`--sample-memory`。使用NVML每20ms采样独占GPU的整卡used memory，保留空卡背景、Ready、与raw SSE首请求发出→末响应对齐的请求期峰值、末响应后约1秒和3秒快照；不做trim/empty_cache。每组保存`memory.json`和`memory-samples.jsonl`，使用同机`perf_counter_ns`，记录实际采样间隔和查询耗时。峰值是采样峰值；四卡同时总峰值独立计算，不以不同时间的每卡峰值相加代替。首轮实测见[三框架实际显存](../docs/experiments/2026-12-08-benchmark-memory-c16.md)。

每次保存计划、工作区 HEAD/dirty 状态及 benchmark 源码哈希、服务清单、有效分配快照、客户端版本、阶段日志、AIPerf 汇总/逐请求/raw SSE、标准化结果。失败、缺请求、usage 输出长度不足、取消或导出不完整均不能标为 pass。

## 指标口径

| 指标 | 定义 |
|---|---|
| Usage output token/s | 所有成功且长度符合计划的 `usage.completion_tokens` 总和 / 同机单调时钟测量区间 |
| 测量区间 | raw SSE 中最早 `start_perf_ns` 到最晚收到 SSE packet 的 `perf_ns`，包含到达间隔与末尾排空 |
| TTFT | AIPerf 请求开始至首个有效内容；包括 CPU 排队、GPU 和 HTTP 发布 |
| Request-mean ITL | AIPerf 每请求平均 token 间隔的分布，**不是每 token 间隔分布** |
| Content chunk gap | AIPerf 相邻有效 SSE 内容 chunk 的间隔分布；一个 chunk 可能含多个 token |
| Goodput req/s | 同时满足 TTFT 和 request-mean ITL SLO 的成功请求数 / 同一完整测量区间 |
| AIPerf 原始指标 | 保留客户端重分词的 output token/s 等完整导出，不与 usage 指标混名 |

SLO 示例为 TTFT≤2000ms、request-mean ITL≤30ms，可修改后冻结；rate 1/2/4 req/s 是待校准档位，不声称已找到饱和点。HTTP 指标不用于声称 GPU kernel 性能。启动耗时、LOAD/SAVE、显存和 GPU/CPU/RPC 内部分解仍由既有服务器实验脚本负责，不混入 serving goodput。

## CPU 验证

实验设备可用 `--gpus 0 1 2 3` 指定，默认4–7；环境、allocation校验、客户端manifest和显存采样使用同一组编号。换卡仍需用户授权和有效分配。新SAVE产物可用 `--ember-archive PATH` 指定，runner读取该归档的 `complete.json` 配置，再由引擎检查完整模型/资源身份。当前16请求合批归档为服务器 `experiments/runs/wide-prefill-c16-20261208/archive`，C16对照见[记录](../docs/experiments/2026-12-08-framework-parity-c16.md)。原归档与默认4请求配置继续保留；`--ember-mixed-forward`和`--ember-mixed-prefill-tokens`为单独候选，未默认叠加到大合批。

```bash
CUDA_VISIBLE_DEVICES= "$BENCH_PY" -m unittest discover -s benchmarks/tests -v
CUDA_VISIBLE_DEVICES= "$BENCH_PY" -m benchmarks cpu-smoke --aiperf "$AIPERF" \
  --tokenizer /home/kanascale/models/Qwen3-32B --output experiments/runs/benchmark-cpu-new
```

CPU mock 只加载 tokenizer，不加载模型权重；使用与真实 Ember 相同的 HTTP 适配层。原始联调证据：`experiments/runs/benchmark-cpu-20261208b/`，包括并发预热/正式及固定到达率，6次请求，全部通过。

新增故障验收（只用CPU）：

```bash
CUDA_VISIBLE_DEVICES= "$BENCH_PY" -m benchmarks.conformance --aiperf "$AIPERF" \
  --tokenizer /home/kanascale/models/Qwen3-32B --output experiments/runs/benchmark-conformance-new
```

记录：`experiments/runs/benchmark-conformance-20261208/`，正常流通过，HTTP200空流及流内错误均被拒绝并留存失败记录。GPU三框架验收记录位于 `experiments/runs/benchmark-gpu-smoke-20261208/`，沿用一个128/128 C1配置，各一次请求；输入输出token数、完整流、文本及重分词token ID均一致。后续重复该验收使用 `python -m benchmarks.gpu_smoke --help`，入口复用 `experiments/three_way_metrics.py` 的准备环境、Ready和作业清理，不替代旧runner的SAVE/LOAD实验。有效allocation由外部owner提供；本次复用reserve，未创建claim。

边界：已完成固定短请求GPU协议/输出验收及均衡C16单波跑分；性能结论仅覆盖该固定短批次，不能外推持续负载排名。Ember使用LOAD，SG/vLLM使用native，环境/预算不同，不能混作LOAD性能对照。大并发/长上下文/到达率的GPU验收尚未执行。当前不是完整OpenAI API，不含chat/completions、工具调用、多模态、流式取消或复杂采样；断连后现有引擎按有界max_tokens完成请求并排空结果。Unicode/special-token合并会影响HTTP出词时间，不能把chunk直接计为token。CPU mock和protocol-smoke结果与正式性能数据分组隔离；一轮短请求的P99不能代表长期尾延迟。
