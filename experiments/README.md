# 实验脚本与历史复现

服务器环境已验证，现有三组实验的执行命令见[环境准备记录](../docs/experiments/2026-12-08-workspace-environment.md)；`three_way_metrics.example.json` 已修正为合格环境，默认每组一轮。新入口 `check_server_environment.py` 从主目录做身份检查，带 `--gpu` 时验证当前分配并执行三组短请求。

当前实验统一从 `/home/kanascale/Ember` 工作区启动，`cwd`、`PYTHONPATH` 的 Ember 路径及配置 `ember_source` 均指向此目录。记录 commit、dirty diff 和源码/Runtime/归档哈希，不新建 source/candidate 执行快照。历史 `run_decode_*`、`run_kv_lookahead*` 等含快照路径的脚本保留用于解释旧实验，新实验不得直接照搬其路径。当前目录、数据布局和维护记录见[服务器工作区](../docs/team/server-workspace.md)。

当前原生 TP、恢复策略、精度和性能数据统一见[核心实验索引](../docs/experiments/README.md)。下文保留早期单卡/成熟框架集成的复现说明；日期、分支及“当前阶段”描述只适用于当时版本，不能视为当前实现状态。跨 rank 模板研究与进一步图恢复加速已暂停。

TP2/TP4 通信实验另见[启动前源码检查](../docs/experiments/2026-11-29-h20-source-preflight.md)与[通信恢复契约](../docs/experiments/sglang-communication-resource-contract.md)。GPU 预约前可先用 CPU 核验实际包路径、commit 和已验收构建指纹，运行器也会在启动服务前自动检查。

跨 rank Graph Template 当前处于[可行性评估与语义绑定设计](../docs/strategy/cross-rank-graph-template-feasibility.md)阶段。`evaluate_rank_template.py` 仅用 CPU 检查现有 rank 归档能否分解为公共描述和不透明绑定、逐项还原，并比较 gzip / 大窗口 zstd；它不是可运行的模板 LOAD，也不消除 capture。复现命令、收益边界和下一阶段验收见评估文档。

`feature/cross-rank-graph-template` 分支另实现了[语义模板双 GPU 原型](../docs/experiments/history.md#2026-11-29-h20-rank-template-proof)：核心为 `ember.graph_template`，受控运行器为 `run_rank_template_proof.py`。它在两个新进程 generation 中使用公共模板、新分配和当次 IPC 映射，无 capture 构建本地 Graph；尚未接入 SGLang/Foundry 整模型。运行器需两张已分配 GPU，并在退出时释放传入的专用 claim；CPU 测试无需 CUDA。

## vLLM 两阶段 SAVE 的准备与验收

已验收的 vLLM `eed7819` / Foundry `pr_exact_20261118` 集成需要两阶段 SAVE。首次容量 profiling 写出种子；第二次跳过 profiling，生成正式归档。流程依据与成功结果见[两阶段更正](../docs/experiments/2026-11-29-h20-vllm-two-pass.md)。不要把首次 SAVE 完成或目录里已有 Graph 当作 LOAD 前提成立。

在归档所在服务器用 Python 3.11+ 执行以下 **CPU 准备**，不需要领取 GPU：

```bash
python -m experiments.prepare_vllm_second_save \
  --source-config /absolute/path/pass1/save.toml \
  --output /absolute/path/new-pass2
```

父目录须已存在，输出目录必须是新目录且在原 archive 之外。脚本只接受当前单 rank 探针的五字段配置，保留 `base_addr`、`region_size`、`scratch_space_size`，生成新的 `save.toml` / `load.toml`，仅将 `warmup_state.json` 按原字节复制到新 archive。`preparation.json` 记录源配置和种子哈希、原容量元数据以及 `ready_for_load=false`。其他配置、多个 rank 或不完整种子会拒绝，须先审阅对应实际版本流程；脚本不替代运行环境与模型配置核验。

准备后仍须按以下顺序执行，不能直接 LOAD：

1. 核对源运行的模型、vLLM/Foundry 构建、编译及容量相关启动参数。种子文件中的版本字段只是来源声明，不是实际环境认证。
2. 领取 GPU，在新配置上运行 `experiments.vllm_execution_probe --mode save --arm compiled --foundry-config /absolute/path/new-pass2/save.toml`，其余模型、claim、GPU、输出等必需参数与既定方案一致。检查成功退出与日志中跳过 KV profiling 的记录。
3. 运行 `python -m experiments.vllm_archive_preflight /absolute/path/new-pass2/archive/rank_0 --output /absolute/path/new-audit.json`。无重复标识只是必要检查，不是 SAVE 完成或地址完全兼容的证明。
4. 独立进程用 `--mode load` 和新 `load.toml` 运行，核对完整 token、实际执行形状及 Foundry 模式。完成或失败后停止自身进程、确认 GPU 清空并释放分配。

第二阶段 SAVE 可能更新 warmup state；原始种子哈希保存在准备记录中，不能将该记录当作最终 archive 内容认证。[真实种子的 CPU 准备记录](results/h20-2026-11-29-vllm-second-save-preparation/)只验收步骤准备，没有再次运行 GPU。

正式归档的同图编译开关诊断已[完成](../docs/experiments/history.md#2026-11-29-h20-vllm-load-branch)。复核已保存数据可以在 CPU 上运行：

```bash
python -m experiments.analyze_vllm_shared_load \
  experiments/results/h20-2026-11-29-vllm-load-branch/load-shared.json \
  --native-reference experiments/results/h20-2026-11-29-vllm-execution/shared-graphs.json \
  --output /absolute/path/new-analysis.json
```

分析器先要求逐分支原生输出、执行形状、编译标志和 Graph 身份通过，再给出同步 forward 时间；不使用历史原生时间计算加速比，也不输出服务吞吐结论。

## 计时实验原则

在 h20 做延迟实验时，**计时逻辑和被测服务都运行在 h20**：服务内部阶段用 `/profile` 等服务端时间戳，HTTP/SSE 到达时间用 h20 本机客户端连接 `127.0.0.1` 记录。实验脚本先将每轮原始时间和结果写入文件，程序结束后再通过 SSH/SCP 读取或传回；文件传输不进入计时区间。Windows 客户端经 SSH 端口转发的实时 SSE 到达时间会受事件聚集影响，不用于 TTFT、TPOT 或跨框架性能排名。记录结果时同时写清计时位置、起止事件、预热、请求到达间隔和 GPU 分配。已有[转发链路定位](../docs/experiments/history.md#2026-11-28-h20-ember-http-streaming)说明了这个要求的依据。

`gpu_smoke.py` 在五个独立进程中运行 Hugging Face 参考、Ember eager、原生 CUDA Graph、Foundry SAVE、Foundry LOAD。每阶段保留 stdout、stderr、耗时和 token ID；最终结果写入 `summary.json`。LOAD 只在 SAVE 写出完整 archive 后运行。

需要先按实验室的 GPU scheduler 规范预约。`run_reserved_smoke.sh` 在启动时校验当前时间与本账号预约；校验成功后设置分配的物理 GPU ID，实验结束或失败时取消预约。它适合由用户级 systemd timer 在预约窗口内调用，所需环境变量为 `EMBER_RESERVATION_ID`、`EMBER_GPU_ID`、`EMBER_RESERVATION_START`、`EMBER_RESERVATION_END`、`EMBER_MODEL_DIR`、`EMBER_OUTPUT_DIR`、`EMBER_PYTHON`。若临时为这个定时作业启用了 user linger，可设置 `EMBER_RESTORE_LINGER=1`，脚本退出时会恢复为关闭状态。

直接运行（已持有 GPU 分配时）：

```bash
CUDA_VISIBLE_DEVICES=<allocated-physical-id> \
LD_LIBRARY_PATH="$HOME/envs/foundry-native-deps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m experiments.gpu_smoke \
  --model /path/to/Qwen3-1.7B --output experiments/runs/manual-001
```

`all_passed=true` 要求五阶段成功，且 Ember 的每条路径都与 Hugging Face 的贪心生成 token ID 相同。这个实验验证功能，不代表性能比较；当前 PyTorch attention 和逐 token prefill 都还未针对吞吐优化。

`batch_suite.py` 扩展到成组请求、batch 1/2/4、Graph replay 与 KV block 回收。它也需要在预约 GPU 后运行：

```bash
CUDA_VISIBLE_DEVICES=<allocated-physical-id> \
LD_LIBRARY_PATH="$HOME/envs/foundry-native-deps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m experiments.batch_suite \
  --model /path/to/Qwen3-1.7B --output experiments/runs/batch-001
```

它为每个不同 prompt 单独运行 Hugging Face 参考，再逐一执行 eager、原生 Graph、Foundry SAVE/LOAD。`all_passed` 同时要求 token 一致、实际计划过 batch 1/2/4、对应 Graph replay 发生且 KV block 全部释放。`http_batch_smoke.py` 可在 LOAD 服务运行时向 `/generate` 同时发送请求，并通过 `/stats` 检查真实 HTTP 合批。

FlashInfer decode 对照可加 `--attention flashinfer`。再加 `--boundary` 会改用 51-token 长 prompt 和 batch 3，检查跨 16-token KV page 及 bucket 4 padding；该模式预期实际计划 batch 2/3，Graph replay bucket 1/4。每种模式使用独立输出目录和 archive。

`--graph-prefill` 只与 FlashInfer attention 一起使用，让逐 token prefill 也走 Graph；同样可传给 `batch_suite.py` 做正确性对照。`--full-prefill` 对每个请求一次执行整段 prompt 的 causal PyTorch SDPA，再进入现有 decode Graph；这两个开关互斥。跨页正确性可运行 `batch_suite.py --attention flashinfer --boundary --full-prefill`。`profile_suite.py` 对四种模式执行一组 warmup 和一组测量，记录 Engine 启动阶段、TTFT、TPOT、输出速率、FlashInfer plan 时间与 PyTorch 显存峰值。长 prompt 测量使用 `--workload long --tokens 8`，每次必须使用新的输出目录：

```bash
CUDA_VISIBLE_DEVICES=<allocated-physical-id> \
LD_LIBRARY_PATH="$HOME/envs/foundry-native-deps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
python -m experiments.profile_suite --model /path/to/Qwen3-1.7B \
  --output experiments/runs/profile-001 --attention flashinfer \
  --workload long --tokens 8 --graph-prefill
```

将最后一个参数改为 `--full-prefill` 可测整段路径。[h20 记录](../docs/experiments/history.md#2026-11-27-h20-full-prefill)保存了跨页、性能和 LOAD→HTTP 的原始证据。对已保存的 archive，也可使用 `python -m experiments.http_load_suite --model /path/to/Qwen3-1.7B --archive /path/to/archive --output /path/to/new-output --full-prefill` 验证 LOAD 服务并自动关闭它；运行前仍须领取 GPU。

新运行的 profile 摘要还会保存 `foundry_prepare`（LOAD 的 kernel binary 导入、CUDA 初始化、地址区预留）和 `graph_materialize`（warmup、capture/save/pack 或 metadata read、地址映射与 Graph build）的墙钟分段耗时。`startup` 中的 `model_load` 仍单独记录。分段数值并非相加后精确等于完整进程耗时；进程启动、hook 重启、Python 导入与请求执行仍在其他阶段。

chunk 路径可用 `--prefill-chunk-size 16` 替换上述 prefill 开关；`batch_suite.py --boundary` 会检查与 HF 的 token 对照和 KV 回收，`profile_suite.py` 可测不同 chunk size 的 TTFT/TPOT。该路径按请求轮转 chunk，并在每个 chunk 后执行已有 decode 请求。[h20 的首轮 GPU 记录](../docs/experiments/history.md#2026-11-27-h20-chunk-prefill)已覆盖 batch、SAVE/LOAD、长 prompt HTTP 并发与单次 profile。复用 batch archive 做 HTTP 验收时，传入 `--prefill-chunk-size 16 --boundary-reference /path/to/batch-summary.json`；该模式检查四个长请求的参考 token、Graph replay 与至少八个 chunk step。

加 `--chunk-attention flashinfer` 可让 chunk attention 读取已有分页 KV；默认 PyTorch 路径保留为对照。`batch_suite.py --boundary --attention flashinfer --prefill-chunk-size 16 --chunk-attention flashinfer` 已在 h20 完成 eager、原生 Graph、Foundry SAVE/LOAD 的[输出验收](../docs/experiments/2026-11-28-h20-paged-prefill.md)。`mixed_prefill_suite.py` 可用同一开关做错峰配对，并保存测量组内的 FlashInfer plan 调用次数和时间。

要直接比较两种 chunk attention，在 `mixed_prefill_suite.py` 加 `--compare-chunk-backends --stagger-ms 10 --pairs 3`；每组交替执行 PyTorch chunk 与 FlashInfer chunk，配对差值定义为后者减前者。该对照尚待 GPU 运行。

`mixed_prefill_profile.py --model /path/to/Qwen3-1.7B --prefill-chunk-size 16` 在同一进程预热后提交一个长 prompt 和一个短 prompt，记录两者 TTFT、完成时间及同一 worker 轮次中 chunk 与 decode 交错的次数。把最后一个开关改为 `--full-prefill` 可做整段路径对照；两条命令都需先领取 GPU，运行完释放。

`mixed_prefill_suite.py --model /path/to/Qwen3-1.7B --output /path/to/new-output --pairs 3 --prefill-chunk-size 16` 则在独立进程中交替执行 full→chunk / chunk→full，保存每轮原始输出、配对差值和中位数。8-token 与 16-token 的[h20 结果](../docs/experiments/history.md#2026-11-27-h20-chunk-prefill)均显示执行交错，但当前实现没有改善该同时到达负载的完整响应时间。

错峰到达时可向 `mixed_prefill_suite.py` 加 `--stagger-ms 10`，让短请求在长请求提交后约 10 ms 到达；每轮保存实际提交间隔。[h20 三组配对结果](../docs/experiments/history.md#2026-11-28-h20-mixed-prefill-stagger)已保存。

定位执行成本时，直接运行 `mixed_prefill_profile.py` 并加 `--sync-profile`。它在预热后对每次 full/chunk prefill 和 decode 调用前后同步 GPU，输出 `timed_calls`。同步会改变请求延迟，只用这些数据拆分阶段成本，不能与正常运行的 TTFT 直接比较。

已有 Foundry archive 的磁盘组成可在不使用 GPU 的机器上用 `python -m experiments.archive_inventory /path/to/archive --output /path/to/report.json` 统计。脚本列出每类文件字节数、Graph bucket 的序列化节点数及 topology group 数；[现有三组结果](../docs/experiments/history.md#2026-11-27-h20-archive-inventory)供后续同配置对照。

借鉴成熟框架时，可用 `vllm_baseline_smoke.py` 核对同模型的离线贪心输出，用 `vllm_stream_profile.py` 通过 vLLM AsyncLLM 的流式更新记录 TTFT 与完成时间。两者要求已安装 vLLM，且运行前须领取 GPU。现有 [Foundry-vLLM fork 可行性记录](../docs/experiments/history.md#2026-11-27-h20-vllm-fork-smoke)固定了版本与负载；正式比较仍需干净版本和统一计时口径。

h20 已准备[干净的 Foundry-vLLM fork worktree](../docs/experiments/history.md#2026-11-28-h20-vllm-clean-prep)。运行流式测量时把 `PYTHONPATH` 指向该目录，并可加 `--stagger-ms 10`；结果会保存实际模块路径和协程启动间隔。此路径尚未运行 GPU，不能作为上游 vLLM 性能结论。

`vllm_stream_suite.py --model /path/to/Qwen3-1.7B --output /path/to/new-output --runs 3 --stagger-ms 10 --expected-module-root /path/to/clean-worktree` 在独立进程中重复流式测量并统计中位数；需同时设置 `PYTHONPATH=/path/to/clean-worktree`。每轮输出与错误日志单独保存，来源不匹配会停止。

统一 HTTP 客户端可用 `node experiments/sglang_http_stream_profile.mjs --api ember --url http://127.0.0.1:8000 --output /path/to/new-output --runs 3 --stagger-ms 10` 调用 Ember 的 `/generate_stream`。`--api sglang` 使用原生 `/generate`，`--api vllm` 还需传 `--model`，使用 `/v1/completions` 与 `return_token_ids`。客户端检查完整 8-token 输出；测量结果含逐 token SSE 到达时间。[Ember GPU 验收](../docs/experiments/history.md#2026-11-28-h20-ember-http-streaming)已覆盖 eager、原生 Graph 和 Foundry LOAD；性能归因仍需交替重复服务测量。

若该 Node 客户端在 Windows 上经 SSH 端口转发访问 h20，它的时间结果只用于检查协议和输出，不能作为延迟对照；要比较延迟，必须在 h20 上执行计时客户端或读取服务端计时。

正式同机计时给 Node 客户端传 `--expected-hostname <h20 上 hostname 的实际输出>`。脚本会核对运行主机并要求服务 URL 是 loopback；结果 JSON 记录 `client_hostname`、`expected_hostname` 和测量边界。主机名可能不是 SSH 别名 `h20`，先在服务器上运行 `hostname` 获取实际值。此校验用于防止在 Windows 客户端误测，服务进程仍需确认运行在同一台 h20 上。

TP2 通信路径的原生开/关筛选使用 `python -m experiments.sglang_samehost_throughput --url http://127.0.0.1:31883 --expected-hostname "$(hostname)" --output /path/to/new-output`，在 h20 本机运行。默认每服务预热后分别测并发 1/8/32、每请求 64 token、各三轮，保存完整 token、逐 token SSE 间隔、服务器 e2e 字段和每轮吞吐。各并发级别分别建立 token 参考，保留每个请求的完整输出；`all_passed` 仅表示 SSE 完整结束，`all_outputs_match_reference` 单独报告同级别重复请求与另一通信配置的精确输出一致性。不同输出不会中止性能筛选，结论须标注其差异。第二种通信配置加 `--reference /path/to/first-output/summary.json`。服务需至少允许 32 个运行中请求、关闭 radix cache、固定模型/Graph/采样配置；该脚本只衡量 HTTP 服务外部边界，不替代真实通信 dispatch 和服务内部计时的核查。

预约生效且两张 GPU 的进程监测为空后，可用 `python -m experiments.run_sglang_custom_ar_screen --reservation-id <ID> --gpus 6 7 --model /home/kanascale/models/Qwen3-32B --output /path/to/new-output` 在 h20 自动执行 custom→NCCL→NCCL→custom 四次独立服务启动；加 `--baseline torch-symm` 则改为 custom→torch symmetric memory→torch symmetric memory→custom，基线命令同时带 `--disable-custom-all-reduce --enable-torch-symm-mem`。每次退出均停止整个服务进程组并等待两张卡的进程监测清空；脚本不自动取消预约，运行结束后须确认无残留进程并调用 `scheduler reserve cancel <ID>`。四次结果和服务日志分别保留，实际 AllReduce dispatch 仍需从日志或跟踪单独确认，未经确认不报告兼容性收益。

要核验实际通信内核，完成 CPU 准备并持有两张空闲 GPU 的分配后，运行 `python -m experiments.profile_sglang_ar_dispatch --reservation-id <ID> --gpus 6 7 --source-summary /path/to/screen/summary.json --output /path/to/new-output`；即时领取的设备改用 `--claim-id <ID>`。它沿用筛选时两种服务命令，在各服务 ready 后用 SGLang `/start_profile` 和 `/stop_profile` 捕获单个 16-token 请求的 CPU/GPU trace，并在服务退出后等待两张卡清空；运行结束后须取消预约或释放 claim。Profiler 只用于确认内核派发，不能用其请求时延替代未开 profiler 的性能结果。

定位客户端时间与 GPU worker 时间的差异时，启动 Ember 服务加 `--profile`，完成请求后读取 `GET /profile`。响应包含按 request ID 记录的入队至首 token、逐 token 间隔、入队至完成时间，以及 Graph/plan/显存计数；这是诊断模式，不能把开启诊断后的绝对延迟与此前未开启的运行直接比较。`GET /profile` 在未启用 `--profile` 时返回 409。

`/profile.graph_steps` 逐次记录参与请求的 batch size、Graph bucket、request ID、输入填充、FlashInfer plan、Graph replay/forward 调用与采样同步的墙钟时间。`launch_seconds` 只统计 Python 调用到返回；CUDA 异步执行可能在后续 `sample_sync_seconds` 才完成，因此不要把前者单独视为 GPU kernel 时间。

## SGLang TP2 的 Foundry SAVE/LOAD 验收

运行器现已接受 TP2/TP4；`--experimental-custom-ar` 仍只用于 TP2。TP4 用独立 overlay 与 `--tp4-pull-observe` / `--tp4-pull-restore` 两个互斥阶段，步骤与边界见[TP4 验收](../docs/experiments/2026-11-29-h20-sglang-tp4-pull.md)及[通信资源契约](../docs/experiments/sglang-communication-resource-contract.md)。不要通过放宽 TP2 guard 来加载 TP4。

`--smoke --startup-probe --runs 1` 单独记录新进程启动至 `/health`、首 token 和首个 16-token 请求完成；首请求在性能客户端 warmup 之前，health 不触发生成，100 ms 轮询。时钟全部在服务器本机，不包含 preflight、也不主动清理缓存；它是进程重启测量，不能称为冷存储启动。`analyze_sglang_startup.py` 核对六臂首请求和四 rank 准备时间，见已归档的 TP4 `startup-*.json`。

Custom AR 的实验原型必须使用单独复制的环境。`prepare_foundry_custom_ar_probe.py --integration-dir <isolated-site-packages>/foundry/integration/sglang` 先核对 rc5 两个文件的 SHA256，默认只检查；`--apply` 才备份并应用补丁。`run_sglang_foundry_tp2.py --experimental-custom-ar --smoke --runs 1 --modes native-custom save load` 用 16-token、并发 1 请求做初查；支持 `--claim-id` 或 `--reservation-id`。运行时需让 Ember 根目录在 `PYTHONPATH` 中。原型只放开两个通信选择 pin 并记录 push workspace/epoch 地址，没有实现资源重建；一旦出现输入指针表注册就停止。它不是通用的 Custom AR 持久化支持。退出后仍须确认 GPU 清空并释放分配。

`run_sglang_foundry_tp2.py` 只在持有有效双卡预约时启动服务，默认按同一个固定 SGLang fork 执行原生 Custom、原生 torch symmetric memory、Foundry SAVE、独立进程 LOAD。所有模式共用模型、请求、Graph bucket、环境变量和 h20 回环地址；SAVE/LOAD 使用独立 archive，启动前运行 Foundry preflight。脚本保存每次服务日志、完整 token 与本机 SSE 时间，停止服务后等待两张 GPU 的进程监测清空，并检查 Foundry 激活和回退日志。`all_passed` 仅表示请求完整结束；逐 token 等价与实际通信内核仍须分别检查。

```bash
/path/to/isolated-venv/bin/python experiments/run_sglang_foundry_tp2.py \
  --reservation-id <ID> --gpus <physical-id-1> <physical-id-2> \
  --model /home/kanascale/models/Qwen3-32B \
  --sglang-commit <fixed-fork-commit> \
  --output experiments/runs/<new-directory>
```

输出目录必须不存在。运行结束或失败后，确认 GPU 进程监测为空，再按 GPU scheduler 规范取消预约。原生 SGLang 0.5.23 的既有 TP2 筛选不用于直接减算新版 fork 的 Foundry 损失；该脚本中的同版本原生与 LOAD 对照才用于估计差异。不要用 Windows SSH 转发的 SSE 到达时间作性能结论。

若 SAVE 已成功且 archive 保留，可用新的输出目录加 `--existing-config /path/to/first-run/foundry.toml --modes native-custom load load native-custom` 做交替顺序复测。此模式只读取原 archive，不再次 SAVE；每一臂仍是独立服务进程，并沿用同一个预约与本机 SSE 计时口径。

需要单独观察并发 8 的候选 token 概率时，可加 `--logprob-probe`。它在每臂吞吐测量后提交三组非流式、同机并发请求，记录完整 token、top-5 和所选 token 的 logprob；其结果不能混入吞吐数字，也不能直接代替流式请求的调度形状。

在 h20 本机测 SSE 到达时间可用 `python -m experiments.ember_local_http_profile --url http://127.0.0.1:31885 --output /path/to/new-output --runs 3 --stagger-ms 10`。它仅用 Python 标准库，先热身一组，再测三组长短 prompt，校验完整 8-token 输出，保存逐 token 间隔与中位数。须先为服务领取 GPU；测量脚本本身只访问本机服务。[转发链路定位](../docs/experiments/history.md#2026-11-28-h20-ember-http-streaming)说明为何应把客户端放在服务器上。

## 跨 rank 模板的真实模型桥接实验

`foundry_template_archive.py` 是限定 Foundry v2 / TP4 的 **capture-backed 归档桥接**，与 `ember.graph_template` 的语义资源绑定接口分开。它共享完整二进制结构、依赖和属性，保留每个 rank 的内核身份、原始参数及输出元数据，最终还原为普通 Foundry 归档。它仍需要原来的全部 rank capture，也不共享 CUDA GraphExec。

CPU 准备先于 GPU 分配：

```bash
python -m experiments.foundry_template_archive pack SOURCE NEW_RUN/baseline \
  --mode baseline --codec zstd --report NEW_RUN/baseline-pack.json
python -m experiments.foundry_template_archive pack SOURCE NEW_RUN/template \
  --codec zstd --report NEW_RUN/template-pack.json
python -m experiments.foundry_template_archive materialize NEW_RUN/baseline \
  NEW_RUN/baseline-check --report NEW_RUN/baseline-materialize.json
python -m experiments.foundry_template_archive materialize NEW_RUN/template \
  NEW_RUN/template-check --report NEW_RUN/template-materialize.json
python -m experiments.run_foundry_template_model NEW_RUN --verify-source SOURCE
```

`NEW_RUN` 须先创建；所有目标包、还原目录和报告须为新路径。Linux zstd 使用系统共享库，默认 level 3；两种模式采用相同压缩器和内容寻址去重。模板重建逐文件核对原归档：`.cugraph` 和其他二进制要求字节相等，Graph JSON 要求解析值相等。JSON 的空白规范化也对普通压缩基线生效。

GPU 控制器 `run_foundry_template_model.py` 固定使用 Qwen3-32B 和已验收的 TP4 pull overlay，不是通用 benchmark。运行前须将对应原生 TP4 受控结果放到 `NEW_RUN/native-controlled-reference.json`，用 `prepare_sglang_batch_diagnostic.py --worker PINNED_WORKER` 安装并核对形状钩子，确认选定源码 provenance，再申请专用四卡 claim。设置相同 overlay 和 Ember 的 `PYTHONPATH` 后运行：

```bash
python -m experiments.run_foundry_template_model NEW_RUN \
  --claim-id DEDICATED_CLAIM --gpus 4 5 6 7 --worker PINNED_WORKER
python -m experiments.analyze_foundry_template_model NEW_RUN --output NEW_REPORT
```

控制器先做两臂完整 token/EOS/实际形状验收，随后恢复原始 worker，再做四次 ABBA 启动和四次 ABBA 吞吐测量；每个吞吐进程测并发 1/32/64、各三轮。退出时先清理服务进程组，等待 GPU 监测清空，再自动释放传入 claim；不得传仍被其他作业使用的 claim。

启动同时报告还原时间、模型进程至首请求完成、两者之和。后者不包含实验入口的源码检查、预约查询和 preflight，也不含下载；它不是冷存储部署时间。归档已准备好后的吞吐仅用来检查回退，不能把字节相同的执行路径之间的波动归为模板优化。若还原成本抵消包体积收益，就停止该桥接路径的性能优化，不继续扫描压缩参数。

## Runtime 直接消费跨 rank 模板

[真实 TP4 模型结果](../docs/experiments/2026-11-29-h20-direct-template-runtime.md)对应 `ember.direct_template` 与 `direct_template_reader.inc`。`.ets` 保存公共段，`.erb` 保存各 rank 参数/内核身份，`.ert` 为小型索引。C++ 使用只读共享映射和 section view；不输出 `.cugraph` 或完整节点 JSON，仍沿用 Foundry 的跨 shape 构建与各 rank 本地执行对象。该阶段仍使用捕获所得参数，没有宣称消除 capture。

CPU 准备顺序：

1. 复制哈希匹配的 Foundry 源码到新目录，使用同一 Torch/CUDA/Boost 构建未修改基线；在新 overlay 中保存扩展及配套 `libcuda_hook.so`，保留已验收 TP4 Python 集成。
2. 运行 `python -m experiments.prepare_foundry_direct_template NEW_BUILD_SOURCE`，核对三个源文件后应用补丁，再构建直接路径。不要覆盖原始已验收环境。构建命令与实际源文件哈希见结果目录的 `build/`、`build-provenance.json`。
3. `python -m experiments.prepare_direct_template_model SOURCE_ARCHIVE NEW_RUN BUILD_SOURCE BASELINE_OVERLAY NEW_DIRECT_OVERLAY` 创建直接包、完成 Python 全段校验及 JSON/二进制/模板三路通信审计，并写出候选来源清单和 TOML。
4. 编译 `direct_template_cpu_check.cpp`，包含已打补丁的 `BinaryGraphFormat.h` 和同一 Boost 头文件，用 `cpu-check DIRECT_ARCHIVE SOURCE_ARCHIVE` 验证实际 C++ reader；stdout 保存为 `NEW_RUN/cpp-view-check.json`。它不导入 CUDA 或创建 GPU 上下文。
5. 在 CPU 阶段安装哈希匹配的形状诊断钩子，使用各 overlay 的相同 Python/PYTHONPATH 执行 `sglang_source_preflight --probe-kind tp4-pull --source-manifest NEW_RUN/{baseline,direct}-source.json`。候选 manifest 必须覆盖所有选定适配器和二进制。

取得专用四卡 claim 后，运行：

```bash
python -m experiments.run_direct_template_model NEW_RUN \
  --claim-id CLAIM --gpus 0 1 2 3 --worker PINNED_WORKER
python -m experiments.analyze_direct_template_model NEW_RUN --output NEW_REPORT
```

此模型控制器固定 Qwen3-32B、SGLang fork 和 h20 overlay 路径，属于有界实验入口。CPU 原生参考路径也与已有受控实验绑定，不能把它当通用分布式运行器。两臂正确性结束后恢复 worker，再做两组 ABBA；退出自动清理和释放传入 claim。已有两臂完成且只有计数验收需要重新核对时，可用 `--qualify-controls` 做纯 CPU 核验，再用 `--measurements-only` 在新的 claim 中继续计时，无需重跑模型正确性。

Foundry 预热与正式构建各读取一次，直接服务应记录 512 次 section view。`run_sglang_foundry_tp2.py --single-load-budget N` 仅支持一个 LOAD 臂、N 至少 180 秒；开始前要求 N+120 秒可用窗口，preflight 后再次检查剩余时间，工作区有绝对超时，清理阶段单独预留 120 秒。普通多模式入口仍保持原有保守窗口要求。

所有计时在服务器完成，比较基线也使用 `EMBER_FOUNDRY_BINARY_AUDIT=1`。存储比较应使用 binary-only 普通归档，不能把删除节点 JSON 的体积收益全部归给跨 rank 共享。进程 RSS/GPU 显存、压缩分发和免捕获收益需要各自证据。

## FlashInfer decode 的语义资源准备

`ember.decode_resources` 定义不含地址的注意力准备 recipe，`semantic_decode_preparation.py` 在固定 TP4 LOAD 路径将其绑定到当前 wrapper 的 buffers 和 FlashInfer module。它跳过虚拟请求的初始计划，保留原生请求计划与首次 replay 检查。当前仍使用 capture-backed rank 参数和固定 VMM 地址；不能作为整模型免 capture 实现。默认不开启。

CPU 前置检查：

```bash
python -m unittest tests.test_decode_resources tests.test_sglang_tp4_observer tests.test_direct_template -v
```

GPU 实验使用已存在的直接模板归档和同一 overlay；路径固定在 `run_semantic_decode_model.py` 中，开始前需核对这些路径与前次受控参考。先创建新的实验根目录，再为每个阶段分别领取专用 GPU 0–3 claim，执行完成会自动释放。不要在几个阶段之间复用已释放 ID。

```bash
python -m experiments.run_semantic_decode_model NEW_RUN --claim-id CONTROL_CLAIM --phase controlled
# controlled 完成且 all_passed=true 后，分别申请新的 claim。
python -m experiments.run_semantic_decode_model NEW_RUN --claim-id STARTUP_CLAIM --phase startup
python -m experiments.run_semantic_decode_model NEW_RUN --claim-id PERFORMANCE_CLAIM --phase performance
python -m experiments.analyze_semantic_decode_model NEW_RUN --output NEW_REPORT
```

正确性阶段由控制器安装、恢复原始 worker 诊断；启动和吞吐阶段都采用 observe→bind→bind→observe，使用同一套资源审计与日志。候选必须匹配 `controlled-0-observe/resources` 中的独立基线资源布局，并在本机固定源码哈希通过后才运行。完整记录见[模型报告](../docs/experiments/2026-11-29-h20-semantic-decode-resources.md)。不为该初始化小优化重复扫描配置。
