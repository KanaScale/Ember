# graph 63 静态 GPU smoke / 独立 Reviewer 结果

- 状态：CPU 阶段独立审查完成；初审六项缺口已修复并复核，**建议接受脚本用于一次有界 GPU smoke**，由主 Agent 决定最终启动。未执行 SSH、GPU 或模型。
- 结论：三 arm 的来源身份、归档访问、路径、失败即停、同机计时、逐 rank marker、预约检查和进程组清理已形成可审计的受控 smoke 入口。归档结论仍只对声明目录和可识别文件名、实际 trace 进程树成立；单次 smoke 不证明全模型绑定或净收益。
- 改动：仅本 `reviewer-report.md`；被审脚本、manifest、实验计划和实现者报告均只读。
- 验证：本地 `python -B` AST 解析、`--help`、direct `open`/`openat` regex 与批准 manifest digest 核对通过；核对 helper 的 allocation/stop_server/wait_gpus_empty；`git diff --check` 无错误（全局已有换行警告）。主 Agent 的 h20 CPU-only `strace -f -yy` 样本读到 1 次声明目录命中、0 未解析行、28 次普通失败 probe；这验证一种真实 Linux 格式，非本 Reviewer 的现场操作，也不证明 TP4 覆盖。
- 证据：`experiments/graph63_static_prep_smoke.py` 当前源码；`approved-source-manifest.json` SHA256 `1e731399747ece5cbc2499b9afb4746635b897def2c503cae0adbbf0ecceca2b`、相邻 patch SHA256 `96b47ffc6dd62e6e2f321e0de752c0ac26c7ce0704bb2bae003c3c7143652de8`、109 行 archive roots SHA256 `ed65a65f6a1afb8ca32c56185c4448cd58ab6e0f359169322cc3c28d59d62df6`；本任务 task/plan/Performance 报告、`experiments/run_sglang_custom_ar_screen.py`。服务器 GPU 原始结果尚无。
- 契约影响：脚本现对批准 manifest/patch、精确 dirty 路径、109 个目录、请求硬截止和逐 arm 输出设置 gate；marker 只计 decode `capture()` 入口，不证明无 warmup forward、plan 或通信准备。
- 计划复评：可在预约有效、现场来源/目录仍吻合时做一次受控 GPU smoke；失败按原计划停，不扩大矩阵。即使通过，仍需 producer/native 全模型绑定和正确性验证。
- 独立核验：Reviewer 只读本地脚本、manifest、helper；主 Agent 的服务器 CPU probe 和 Performance 自测不能代替本审查的 GPU 原始证据。替代解释包括未覆盖归档别名、不同源/模型、warmup 副作用、缓存与启动顺序。
- 资源清理：Reviewer 未启动进程或预约；GPU 4–7 的预约和释放由唯一实验负责人管理。

## 初审发现与修复复核

1. **P1 来源身份，已修复。** 原脚本只验调用者可改的 manifest 自洽性；现在 `source_preflight()`（107–179）先锁定批准 manifest SHA、相邻 patch 实体 SHA、固定 commit、qualified so、所有列出文件哈希，以及隔离 worktree 恰好三条未暂存 dirty 路径。实际 patch SHA 与批准值本地一致。此 gate 固定清单列出的运行源，不认证整个 Foundry 包的每一个文件；运行后仍要审查复制的 manifest 和服务器 provenance。
2. **P1 归档 `open` 漏追，已修复且范围明确。** trace 现含 `open/openat/openat2`，解析器分别提取直接和 `*at` 路径，任何不能解析的成功 open 判 inconclusive；本地 direct/openat regex 反例通过。109 个已知目录由批准 `archive-roots.txt` 精确哈希/行数/存在性锁定，可额外增补；全局匹配 `.cugraph/.ert/.erb/graph_*.json` 防新目录明显归档漏检。运行后仍须核原始 trace 的 PID↔rank、未识别文件名及 bind mount alias，四 PID/四 open 下限不足以单独证明四 rank。
3. **P1 模型路径与 P2 trace 输出路径，已修复。** `main()`（484–505）拒绝相对 model，把 model、manifest、server cwd、output、archive roots 解析为绝对路径；同一 resolved model 用于 index hash 与三个子进程的 `--model-path`。`strace -o` 与父进程审计指向同一绝对结果路径。
4. **P2 输出不一致仍跑第三 arm，已修复。** `main()`（563–575）在 traced static 返回后立即与 baseline 的 `output_ids` 对照，失败不启动 timed static；第三 arm 返回后再比一次。
5. **P1 预约越界风险，已修复到脚本可控边界。** 每 arm 前检查 `startup_timeout + request_timeout + 120` 余量，三 arm 初始预算乘三；阻塞 SSE 由 daemon worker 的 monotonic join 给整体请求硬截止，超时后进程组清理及空卡检查。实际 scheduler 状态仍须在每 arm 核验，脚本不释放预约，负责人必须在失败/结束后释放。

## 已核对的适用边界

- CLI 启动固定 TP4、BF16、FlashInfer full decode、精确 1..64 buckets、禁 padding/radix cache、禁 FlashInfer AllReduce fusion；默认 arm 显式 env `0` 与 opt-in `1` 使用同一命令。辅助 `allocation()` 查询 scheduler 的 active/fresh/四卡一致性且拒绝占用 GPU，`stop_server()` 只终止本次新进程组，`wait_gpus_empty()` 检查清场；脚本不自动释放预约，负责人须记录释放。
- `markers()` 要求每 arm 恰有 rank 0..3；静态 marker 核对准备、未捕获、bucket、warmup 与 capture 入口 0，baseline 核对四 rank capture 入口至少 1。普通 eager 请求以 temperature 0、相同 prompt/16 tokens 的累计 `output_ids` 比对。当前只证明日志和输出条件；没有 plan/workspace/native Ready 的独立观测。
- `time.monotonic_ns()` 在服务器脚本记启动、health 和 loopback SSE 到达，按并行 TP4 进程组记墙钟；带 strace arm 不用于性能比较。未做 GPU event/kernel timing、重复交错和噪声控制，单样本时钟只可探索。
- 归档审计覆盖批准 109 个现存 root、额外显式 root、可识别节点归档后缀和被追踪的 `open/openat/openat2` 路径；成功相对 open 无绝对 fd、未解析行、失败 archive-like 路径会判 inconclusive。主 Agent 的 Linux `strace -yy` CPU 样本已证明一种格式可解析；真实 TP4 的进程树、未声明 root、bind mount alias、运行时删除链接和文件名变体仍待原始 trace 独立核验。

## 最终启动脚本附加审查（GPU 前）

只读核对 `experiments/results/h20-2026-11-30-graph63-static-smoke/run-smoke-20261130a.sh`，本地 SHA256 为 `725e888102d8e36455fec59545531baa75e906c07bf0197c9a62571c67cc9cbe`；当前 driver SHA256 为 `42826924530fcf61dc85bfe3107f3f38c2778712c74ca0cf14b4582bfe645060`。主 Agent 报告 h20 staged wrapper 已过 `bash -n` 与 SHA 核对；Reviewer 未 SSH 复查服务器文件。

- wrapper 锁定预约 `r_1b3b9050409f498a878fc0222bb0797f`、GPU `4 5 6 7`、`/home/kanascale/models/Qwen3-32B`、固定 Python、h20 hostname、900 秒 startup、180 秒请求和 16 token；`PYTHONPATH` 前两项与批准 manifest 的隔离 SGLang/qualified v2 Foundry 根一致。`--server-cwd` 是同一隔离 clone；结果目录固定为任务根下新 `run-20261130-1700a`。相邻 manifest/patch/109-root 文件由 driver 精确哈希 gate，清单本地 109 行、109 唯一、全绝对。
- `test ! -e result_dir`、`test ! -e driver.exit` 与原子 `mkdir launch-lock` 阻止重复启动；`set +e` 后写 `driver.exit` 保留 driver exit code。若 wrapper 在预约开始前被误调用，driver 的 `allocation()` active-state gate 位于任何 `run_arm()`/模型进程启动前，因此不会启动 GPU；但 one-use lock 会被消耗，需要负责人避免提前调用。被信号强制中断可能没有 `driver.exit`，lock 仍阻止盲目重跑，须由负责人检查和清理本任务进程。
- **结论：无新增脚本阻断项，建议按既定窗口与现场 active/process gate 运行。** 运行时需比对 h20 wrapper/driver SHA 与上述本地件；wrapper 未内置 driver SHA 常量，driver 把实际脚本 SHA 写入 summary，属于事后来源证据。实际模型 index、109 个目录存在性、预约活动状态与端口由 driver 在服务器现场验证；Reviewer 此轮不将这些未运行检查写成已通过。
