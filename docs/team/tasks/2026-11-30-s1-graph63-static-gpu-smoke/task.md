# graph 63：无完整 capture 静态准备的受控 GPU smoke

- 状态：startup opt-in patch 与 smoke 脚本均通过 CPU 独立审查；h20 新隔离 clone、source manifest、脚本 CPU 预检通过。GPU 4–7 已预约北京时间 2026-11-30 17:00–19:00，尚未运行。
- 主 Agent / 唯一实验负责人 / 审查：当前主会话负责预约、作业和释放；Performance Custom Agent负责脚本与分析；独立 Reviewer 后续核验脚本与结果。专家不得再委派。
- 目标贡献：在固定 Qwen3-32B BF16 TP4、旧 1..64 decode bucket 配置下，实际观察非代表 rank 的静态资源准备是否可在完整 decode capture 外完成，并确认受控 eager 输出可用；只为之后全模型当前绑定筛选可行接缝，不把 smoke 当共享模板模型收益。
- 工作位置：本地 `D:\Ember`；服务器仅沿用 `/home/kanascale/Ember`。本地和服务器均有重要 dirty/untracked，禁止 reset/clean/覆盖。SGLang 固定 fork基线 `b8eab207d843333be3a5a6739678dd59fe47e89a` 加本轮明确 patch 哈希；Foundry 合格 `foundry-operator-runtime-20261130b` v2 so SHA256 `49df293a...43310`，服务器当前 import/overlay 需重新核对。不能把本地 v3 only Foundry 混进实验。
- 必读：`AGENTS.md`、`docs/team/{README,project,status,interfaces}.md`、[静态准备验收](../2026-11-30-s1-graph63-capture-free-prep/integration-result.md)、[startup 入口任务](../2026-11-30-s1-graph63-startup-smoke-entry/task.md)、既有 `experiments/run_sglang_foundry_tp2.py` 和服务器计时约定。现有服务器 `/home/kanascale/Ember` 很脏，主 Agent 只读核查已确认，不能覆盖。
- 假设：显式 startup opt-in 可使四 rank 的 decode 完整 `capture()` 调用为零，同时在正常 EagerRunner warmup 后保留当前静态 decode buffers、KV/model/output owner 与 FlashInfer graph state；单次受控 eager 输出与同配置合格 baseline 一致。反证：任何完整 decode capture、旧目标 rank 节点归档读取、静态资源缺失/错误 plan、通信 workspace 未 ready、受控输出不一致或 server 无法健康启动。
- 唯一主要变量：显式 opt-in 开/关；固定模型、fork+patch、Foundry/torch/FlashInfer、TP4 GPU 组、64 bucket、请求和 seed。baseline 使用同一新 build 的默认完整 capture，不能套旧版本输出；若只做静态 smoke，输出比较与启动时钟均标为探索，不宣称图优化收益。
- 版本与计时：服务器脚本在 h20 同机用 `time.monotonic_ns()` 分别记录进程启动/ready、首请求发送/首 token/完成、捕获/forward/plan/workspace finalize 计数与 rank，落盘 JSON/日志后由本地只读取回。GPU 内核时间如测需同步或 CUDA event；本 smoke 可不测内核性能，不用 Windows SSH SSE 间隔推 TTFT/TPOT。记录实验代码和所有 overlay/so 哈希、模型标识、Python 环境。
- 正确性：每 rank 的 static-prepared 标志、bucket 列表与 current storage/owner/plan 状态、`decode_cuda_graph_captured=False` 和普通 eager 输出；全 rank 按同一语义运行。必须有至少一个非代表 rank 无完整 capture 与无自身完整节点归档读取的独立可审计记录。此 smoke 尚不证明 v2 图执行、全模型绑定或稳态性能。
- 可写白名单：Performance 独占新 `experiments/graph63_static_prep_smoke.py`、本任务 `performance-report.md` 和本任务 `experiment-plan.md`；结果只能写新 `experiments/results/h20-2026-11-30-graph63-static-smoke/`。主 Agent 负责 canonical 文档、服务器同步决策；不得修改固定 fork、旧 launcher、其他结果/报告或他人 dirty 文件。共享目录不是隔离 worktree，不撤销他人改动。
- 本轮授权：先做只读来源核对、脚本/计划和 CPU 解析检查；GPU 实验要等主 Agent 确认 startup patch 集成可审查，且由唯一负责人按 `gpu-scheduler` 查询并成功预约。预约失败不启动 GPU。可在用户已授权范围内继续，无须日常审批。无提交/发布或再委派。
- 预算/停止：先一个启动/单请求 smoke，失败按可证伪原因改一次；同一假设两次无新信息即停并报告。预约/作业结束、失败、取消或用户暂停时只清理本任务进程、释放预约，落盘 claim/release 结果；不杀他人进程。
- 复评：CPU 脚本审查与 startup patch 接入后再决定是否真的申请 GPU；成功 smoke 后由主 Agent决定完整 producer/native 的后续次序，不能以静态准备单项计时宣称净收益。

## 主 Agent 验收记录

- h20 新隔离源树 `/home/kanascale/Ember/experiments/runs/graph63-static-smoke-20261130a/sglang` 从固定 commit 克隆，仅该新树应用审定的三文件补丁；补丁 SHA256 `96b47ffc6dd62e6e2f321e0de752c0ac26c7ce0704bb2bae003c3c7143652de8`，CPU 语法及 `git diff --check` 通过。原服务器 dirty fixed fork 未改。
- 精确来源 manifest（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-graph63-static-smoke/approved-source-manifest.json`）记录七个隔离 SGLang 文件、合格 v2 Foundry Python/so 哈希及导入顺序。当前 env 自带 Foundry so SHA256 `adc1f5...542`，不可作为 v2 候选；h20 已 read-only 验证明确 `PYTHONPATH` 可解析到隔离 SGLang 与合格 v2 Foundry。
- 调度器在 2026-11-30 15:05 北京时间给出最早四卡两小时窗口 17:00–19:00，已创建预约 `r_1b3b9050409f498a878fc0222bb0797f`，GPU `4 5 6 7`。尚未运行 GPU；脚本独立审查与现场 active/process gate 仍需通过。作业结束或放弃时由当前主会话取消预约并记录。
- [Reviewer](reviewer-report.md)初审六项来源/trace/路径/输出/时限缺口均已修复并复核，接受一次有界 smoke。冻结脚本 SHA256 `42826924530fcf61dc85bfe3107f3f38c2778712c74ca0cf14b4582bfe645060`，已复制至 h20 新文件 `experiments/graph63_static_prep_smoke.py`；本地/远端 hash 一致。新脚本在 h20 CPU-only `source_preflight` 通过，确认为隔离 SGLang + 合格 v2 Foundry，manifest SHA256 `1e731399747ece5cbc2499b9afb4746635b897def2c503cae0adbbf0ecceca2b`。
- 运行前声明的 109 个 archive roots（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-graph63-static-smoke/archive-roots.txt`） SHA256 `ed65a65f6a1afb8ca32c56185c4448cd58ab6e0f359169322cc3c28d59d62df6`。h20 CPU-only `strace -f -yy` 对常规 `openat` 与 raw 直接 `open()` 各做一个文件读取样本，两次均识别 1 个声明 root 命中、0 未解析行；这只验证解析格式，不证明 TP4 进程树覆盖。
- 一次性启动脚本（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-graph63-static-smoke/run-smoke-20261130a.sh`） SHA256 `725e888102d8e36455fec59545531baa75e906c07bf0197c9a62571c67cc9cbe`，已在 h20 隔离目录暂存，`bash -n` 通过，结果子目录目前不存在。[Reviewer 附加审查](reviewer-report.md)确认预约、GPU、模型、Python、双 import 根、隔离 cwd 和结果路径一致，无新增阻断；只在预约窗口开始且调度器现场回执通过后调用，提前调用会消耗 one-use lock。
- 固定模型 `/home/kanascale/models/Qwen3-32B/model.safetensors.index.json` 在 h20 只读 SHA256 `bed42c6c55274bc08a1f616bceb3bcb84b3f02cb6584c573bd18c6519291ecd0`。GPU 预约开始前曾拟做完整 CLI 早期预检，自动审批以可能消耗 one-use lock 为由拒绝，命令**未执行**；保持已完成的静态/来源/trace CPU 预检，待窗口内按已审查入口运行。
