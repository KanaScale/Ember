# graph 63 静态准备：h20 受控 smoke 计划

## 目的与可证伪假设

固定 Qwen3-32B BF16、TP4、FlashInfer full decode、1..64 bucket，比较同一 SGLang/Foundry 构建的默认 startup 与 `EMBER_GRAPH63_STATIC_PREP_SMOKE=1`。假设 opt-in 能在四个 rank 进行静态资源准备并处理一个 eager 请求，而不调用完整 decode capture、不读取任何完整节点归档。任一 rank 标记缺失、完整 capture 被调用、归档被打开、请求输出不一致、FlashInfer/通信资源未就绪或服务不能健康启动即反证。此轮不声称共享 Graph Template 已绑定或有模型净收益。

唯一主要变量是上述 opt-in。三个启动 arm 依次为无追踪 baseline、带 `strace` 的 opt-in 文件访问证明、无追踪 opt-in 探索计时。只有两个无追踪 arm 的同机单次时钟可并列展示；带追踪 arm 的时钟只作运行诊断，不算性能收益。若需性能结论，后续在正确性通过后进行重复、交错和噪声分析。

## 运行前门槛

1. 主 Agent 接受 Framework startup patch 与独立审查，并为 h20 建立**隔离 overlay 合并**，不覆盖服务器 dirty 源码。当前已安装 SGLang import 根是 `/home/kanascale/ember-baselines/sglang-foundry-dep-b8eab`，HEAD 为 `b8eab207d843333be3a5a6739678dd59fe47e89a`；六个相关 dirty 文件经 Integration 离线审计仅有 CRLF 差异。实验应改选隔离固定 fork 路径，不能仅用 HEAD 推断内容。当前已安装 Foundry `ops.so` 是旧 `adc1f5…`；合格 v2 包根必须为 `/home/kanascale/ember-baselines/builds/foundry-operator-runtime-20261130b/python/foundry`，不可从旧安装态导入。
2. Integration/主 Agent 已制作 `ember-graph63-static-smoke-v1` JSON manifest 和相邻的 `startup-optin.patch`。脚本在任何 GPU/预约操作前要求 manifest SHA256 **`1e731399747ece5cbc2499b9afb4746635b897def2c503cae0adbbf0ecceca2b`**，manifest 内 `patch_sha256` 与相邻 patch 实体 SHA256 均为 **`96b47ffc6dd62e6e2f321e0de752c0ac26c7ce0704bb2bae003c3c7143652de8`**。清单字段含 `kind`、`sglang_commit`、`sglang_root`、`foundry_root`、`pythonpath_prefix`、`patch_sha256`、`sglang_files`、`foundry_files`；SGLang 七个文件与 Foundry 运行 overlay/so 均逐项验哈希。v2 so 必须为 `49df293aad18ba68e16fc9094babf0e8b221e8e38b76f43d8d335cdda0443310`。`PYTHONPATH` 前两项依次为**隔离 SGLang 包根的父目录**、**合格 v2 Foundry 包根的父目录**，manifest 必须同值。脚本以与模型启动相同的 Python/cwd/env 做 CPU import probe，并要求隔离 fork HEAD 为 `b8eab`、git dirty 路径恰好是 patch 修改的 model runner、CUDA graph setup、decode graph runner 三个文件且均为未暂存修改。记录包版本、模型 index 哈希、脚本/manifest/patch 身份；未知哈希不得用旧构建代填。
3. Framework 已获主 Agent 授权，在 decode runner `capture()` 入口增加模型级单调 `graph63_decode_capture_calls`，并写入两 arm 的逐 rank marker。脚本断言静态 arm 每 rank 为 0、同版本 baseline 每 rank至少 1。该计数只覆盖这个 decode `capture()` 入口；启动 warmup/model forward、FlashInfer plan、symmetric workspace finalize 仍未独立计数，必须显式标为未知。Performance 不越界修改固定 fork。
4. 主 Agent 指定的唯一实验负责人先读 `gpu-scheduler` 技能，查询并取得四张 GPU 的有效 claim/reservation；预约失败不运行。确认 h20 `strace` 可用、端口空闲、模型 index 存在、预约剩余时间覆盖三次 **启动上限 + 请求硬时限 + 每 arm 120 秒清理余量**。每个 arm 前重新检查该预算。记录请求、获批、释放证据。

## 执行与证据

脚本为 `experiments/graph63_static_prep_smoke.py`，在 h20 使用固定 Python 从隔离 overlay 同一 cwd 启动三次模型。固定旧 launcher 的 TP4 BF16、FlashInfer、full decode、64 bucket、禁用 radix cache 和 FlashInfer AllReduce fusion 等配置。三个 arm 仅 opt-in 开关和是否包裹 `strace -f -yy -e trace=open,openat,openat2,chdir,fchdir` 不同。`--model` 必须为绝对路径，脚本解析后将**同一绝对路径**传给三个子进程；`--output`、manifest、cwd 也解析为绝对路径，避免 trace 路径受子进程 cwd 影响。每个 arm 启动后轮询 loopback `/health`，发送同一 temperature 0、16 token、`ignore_eos` 的 SSE 请求，记录完整 output IDs。请求整体由单调时钟硬截止，不依赖单次 socket read 超时。逐 rank 核对启动标记；静态 arm 应有 rank 0..3 的 `graph63_static_prepared=true`、`graph63_capture_complete=false`、`decode_cuda_graph_captured=false`、1..64 bucket、eager warmup 标记；默认 arm 应有四个 decode capture 标记。每个静态 arm 完成后立即对照 baseline output IDs，不一致即停，不启动下一 arm。

运行参数需给 `--claim-id` 或 `--reservation-id`、四个 `--gpus`、模型绝对路径、`--expected-hostname`、隔离 overlay 的 `--server-cwd`、精确 `--source-manifest`、相邻的 `--archive-roots-file`，以及任务结果根目录 `experiments/results/h20-2026-11-30-graph63-static-smoke/` 下新的 `--output` 子目录。主 Agent 生成的 `archive-roots.txt` 含 109 个既有完整节点归档目录，SHA256 **`ed65a65f6a1afb8ca32c56185c4448cd58ab6e0f359169322cc3c28d59d62df6`**；脚本先验哈希、行数、去重及实际目录，再展开为 109 个绝对 root，可用额外 `--archive-root` 增补新目录。启动前脚本检查 CLI 与来源，再检查预约。结果目录复制 manifest 与归档目录清单，保存 source provenance、每个 arm 的 server.log、trace 和 summary.json。`graph63_decode_capture_calls` 必须在每个 rank marker 内存在。

带追踪 arm 保存原始 `openat.strace`，禁止成功打开事先声明的完整节点归档 root 下任何文件；这是 `strace -f` 的进程树追踪。解析器同时核对 `-yy` 的返回 fd 路径与原 open 路径，使用 realpath 识别现存 symlink alias；并独立扫描所有成功 open 的 `.cugraph`、`.ert`、`.erb` 和 `graph_*.json`，即使不在预声明 root 下也标为 forbidden。成功 open 的相对路径若缺少可解析的绝对 fd 路径、任何 open 行无法解析、trace 没有至少四个 PID/四次 open，结果记为 **inconclusive** 并停。失败的普通相对路径 probe 不构成归档读取，单独计数；失败的已声明归档路径或 archive-like 相对路径尝试单独记录并使结论 inconclusive，以免掩盖归档依赖。主 Agent 的只读清单已找到 109 个历史完整节点归档目录，运行前应将适用目录作为绝对 `--archive-root` 传入；全局扩展名扫描补充覆盖新路径，不能证明未知无特征别名。该 PID 下限不能独立证明四个 rank 全部被追踪；Reviewer 还需核对原始 trace 与 rank 进程对应、归档 root 完整性。bind mount alias 或运行期间删除的链接需要独立核验。保留全量失败日志、trace 和 JSON，不只保留成功样本。静态 warmup 可能发生 autotune dummy forward；不可把“无完整 decode capture”写成“无 forward”。真实 FlashInfer plan/workspace readiness 还需审查计数及状态来源。

服务器脚本以 `time.monotonic_ns()` 记录**每次并行 TP4 进程组**启动→健康、请求发送→首 token 到达/完成，不求和 rank 时间。HTTP SSE 是 h20 loopback 客户端到达时间，不是模型内部 TTFT/TPOT；本轮不测 GPU kernel，无需 CUDA event。计时写在服务器脚本中并落盘，再从远端读取结果。输出新目录 `experiments/results/h20-2026-11-30-graph63-static-smoke/` 下的唯一子目录，不覆盖既有结果。

## 停止、清理与复评

按 baseline → trace static → timed static 的最小序列执行。任何来源不符、健康启动失败、资源缺失、计数或输出失败时停在当前 arm，保存原始证据。相同假设连续两次失败且无新信息即停止该路径，由主 Agent 改方案；不单纯延长超时或扩矩阵。每个 arm 的进程组由本脚本清理，仅检查指定 GPU 是否清空；唯一实验负责人随后释放自己的预约并记录。脚本不释放预约，异常退出后的手动清理仍由该负责人完成。

结果成功时只能进入下一阶段 producer/native 全模型绑定和输出验证。探索时钟需注明一次样本和顺序偏差，不能把静态 smoke 计时改善归于 Graph Template。主 Agent 交独立 Reviewer 核查原始 trace、source manifest、输出、计时边界及替代解释后再改 canonical 状态。
