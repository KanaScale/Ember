# graph 63 / Foundry Integration 服务器 overlay 只读审计

- 状态：六个目标文件的服务器**内容**审计完成；运行时 import/其他 overlay 仍未独立验证。本专家 SSH 首次只读命令返回 `connect to host 115.190.184.133 port 22: Permission denied`，未重试；主 Agent 随后经获批只读 SCP 把六文件与 `manifest.json` 取回新证据目录，并逐项核对远端/本地 SHA256。
- 结论：六个服务器文件均为 CRLF；与固定 fork HEAD `b8eab207d843333be3a5a6739678dd59fe47e89a` 的 LF 版逐字节规范化比较（仅 `\r\n`→`\n`）后，**六文件内容全部相等**。所以在这六文件中没有可见的旧 Ember 代码 overlay、额外服务器修复或与本地拟 patch 的语义 hunk 冲突。服务器 `git status` 的 dirty 标记很可能由换行符引起；文件 mode、index 配置及其他路径未据此判定。本地拟议 graph63 opt-in 改动只在前三文件；不能直接覆盖任何服务器 dirty 工作树文件。
- 改动：仅本报告；没有修改六份快照、服务器、固定 fork、Foundry、其他代码或文档。
- 验证：本地 `git -C experiments/runs/sglang-foundry-dep-b8eab status --short`、定向 `git diff --`、六份快照 SHA256 对 `manifest.json` 全部 `MATCH`；Python `git show HEAD:<path>` 取基线 bytes，对六文件各自做 CRLF 正规化比较，结果六个 `remote_base=True`。本地前三文件 `local_base=False`，后三文件 `local_base=True`。无 SSH 重试、GPU、模型或计时实验。
- 证据：六文件只读快照与 manifest（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/server-overlay-audit/manifest.json`）、合格 Foundry v2 构建身份（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-foundry-v2-build.json`）、[本地静态准备验收](../2026-11-30-s1-graph63-capture-free-prep/integration-result.md)、[startup 接缝任务](../2026-11-30-s1-graph63-startup-smoke-entry/task.md)。主 Agent 只读观测 h20 实际 Python 位于 `/home/kanascale/ember-baselines/envs/sglang-foundry-push-probe/bin/python`，SGLang import 指向固定 fork，合格 v2 so SHA256 `49df293aad18ba68e16fc9094babf0e8b221e8e38b76f43d8d335cdda0443310` 匹配；本专家不能在本轮独立重取运行态。
- 契约影响：后续 smoke 的来源身份仍需实际 Python import 路径、六文件**原始 SHA**、Foundry hooks/pins/graph_ops 与 so、实验 patch 的哈希；“规范化后与 HEAD 相同”只证明这些文件的源码内容，不证明整个运行环境兼容。历史 `sglang_source_preflight.py` 中的旧 so/hash 不能当新 v2 producer 的准入。
- 计划复评：先前“服务器六文件可能含必要语义修复”的假设被本次快照反证；隔离 smoke 可从固定 HEAD 导出干净源码，再叠加本地前三文件审定 patch，无须从服务器六文件移植语义改动。仍需核实其他实际 overlay 与包路径后才能运行。主 Agent Windows fake fixture 的 rank0 129 次 `current_packed` 单次约 2413.48 ms，只是重复 4×129 CPU 重查的启动成本线索，非 h20 同机/模型性能；真实 owner pin/epoch 后才设计组级批量校验，当前不移除 guard。
- 独立核验：服务器取证由主 Agent 完成，本专家独立核对本地快照 SHA 与 HEAD 规范化内容。替代解释：服务器 git dirty 可由 CRLF、mode 或 index 状态引起，只有内容差异这一项已排除；服务器其他文件和当前进程是否加载相同内容仍待单独核验。
- 风险、失败尝试与已排除原因：直接复制本地 patch 到服务器会覆盖 CRLF 文件并改变服务器 dirty 工作树，即使内容基线等价也违反保留要求。FlashInfer real plan/cache、eager warmup 可能 forward、symm workspace peer/epoch 初始化的运行语义未获 GPU 验证；Foundry build hash 不是兼容性证明。
- 未完成 / 下一步：主 Agent 按下方只读清单确认当前 import/overlay 全路径与哈希、完成独立 Reviewer 复核；后续另任务创建唯一隔离 smoke 源树、CPU import 预检及调度器预约后的 GPU smoke。无用户介入需求。
- 资源清理：本专家未使用 GPU、预约、外部作业或服务器写入；既有 dirty/untracked 文件与六份只读证据均保留。

## 六文件逐项结果

所有六个快照原始 SHA256 已在 `manifest.json` 与服务器 `sha256sum` 一一匹配。下表的“本地拟 patch”是 `D:\Ember\experiments\runs\sglang-foundry-dep-b8eab` 工作树相对同一 HEAD 的情况，不能当服务器现有源码。六文件服务器内容均与 HEAD 在换行正规化后相同，因此“服务器 dirty”不是这六文件的语义 overlay 证据。

| 文件（`python/sglang/...` 下） | 服务器原始 SHA256 | 与 HEAD 的内容关系 / 本地拟 patch | 对 smoke 的含义 |
| --- | --- | --- | --- |
| `srt/model_executor/runner/decode_cuda_graph_runner.py` | `26fe5a647a44d4dbde2db154e5c2e7d8088b4aac611eb50a92aab1598a5cfed6` | 服务器仅 CRLF；本地有 `prepare_graph63_static_only`、固定配置/bucket gate、静态资源 finalizer、未捕获 replay 拒绝（本地 SHA `6326a373...43f794`） | 本地 patch 必须只进入隔离副本；可从相同 HEAD 审核应用，无服务器语义 hunk 待移植 |
| `srt/model_executor/model_runner_components/cuda_graph_setup.py` | `d9851783d66ae43a8c63be21011fc962a2602eaccd354d7d3aa17cdb4c2a369b` | 服务器仅 CRLF；本地新增 opt-in startup/eager warmup 后静态 owner 发布（本地 SHA `5c51677d...f5b9`） | 需在隔离副本验证默认 capture 与 opt-in 分支，服务器旧文件无需改 |
| `srt/model_executor/model_runner.py` | `9d983af765f9acabbe81811b47ad4029176bc3e252f289109423c328cf9a3437` | 服务器仅 CRLF；本地新增环境开关、重复进入/role-switch guard、marker（本地 SHA `029efc54...f6d46`） | 启动可观测性和失败后不发布由本地 patch 提供；不把 HEAD 相同误当已部署 |
| `srt/model_executor/runner/eager_runner.py` | `4a2b6013cf53799ebbb7eb9aa6b94a7de337e0636153bc937dca9e9a61edaeec` | 服务器仅 CRLF；本地也只含 HEAD 内容 | 基线 `run_warmup=True` 仍调用 `warmup()`；是否做 autotune dummy forward 须在 smoke 观测 |
| `srt/layers/attention/flashinfer_backend.py` | `5e7669a2f8b947a51cc87b89bfa8646bd1bd43560e79373954c5fb94f0643236` | 服务器仅 CRLF；本地也只含 HEAD 内容 | 基线 fast decode plan 依赖先前 real plan/cache；静态准备没有证明独立 plan |
| `srt/distributed/device_communicators/symm_workspace.py` | `a97f8bc0f52cd239b9ba260f78d618509af8a9dcb850c9be44bcfed9f70a25f5` | 服务器仅 CRLF；本地也只含 HEAD 内容 | 基线 finalize 在 capture 前分配/清零 peer slabs、同步/barrier、建 local epoch；当前进程回执仍缺 |

现有历史 TP2 push 与 TP4 pull 使用 Foundry hooks/pins/graph_ops 或 probe 侧材料；**六个被审文件里没有其代码变更**，但本报告未对整个 server overlay 树作穷举。`use_graph` 控制 graph-input table 分支，不代表 push kernel 不可捕获；graph63 为 push-only，不需要虚构 pull table sidecar。`/home/kanascale/Ember` 另有大量 dirty/deleted 工作文件，本审计没有读取、写入或清理它们。

## 保留现有工作树的隔离 smoke 方案（本轮不执行）

1. **再锁定导入身份，只读。** 用 smoke 的同一 Python/cwd/PYTHONPATH 记录 `sys.executable`、`sglang.__file__`、Foundry package/integration `hooks.py`/`pins.py`/`graph_ops.py` 与 `ops.so` 的真实路径及 SHA256；核对六文件原始 SHA 与本次 manifest。若路径或哈希变化，停止使用本次快照，不从 HEAD 推断。按需查看其他实际 import 的 dirty 文件，不扫全日志或自动升级。
2. **建立隔离源树，另获授权时执行。** 在服务器现有 `/home/kanascale/Ember/experiments/runs/` 下创建一个事先不存在的 `graph63-static-smoke-<run-id>/sglang`；从固定 `b8eab...` commit 导出干净源，再只应用审定的本地三个 opt-in 文件/patch。记录 baseline/patch/结果 SHA 和生成命令。原 `/home/kanascale/ember-baselines/sglang-foundry-dep-b8eab`、合格 Foundry build 与既有 `/home/kanascale/Ember` 文件均不覆盖。若 package 依赖生成物，仅在隔离目录明确复制并核哈希，缺项则停。
3. **先 CPU import，后另行 GPU smoke。** 将隔离 `sglang/python` 放在 `PYTHONPATH` 首位，Foundry 指向已核合格 v2 build/overlay；新进程打印实际 import 路径与关键 SHA，必须与 manifest 一致，不能静默回落到原 fork。先做无 GPU 的模块/配置预检。GPU 阶段由唯一实验负责人按 scheduler 成功预约后，在 h20 同机记录 capture/warmup/plan/workspace、全输出、文件访问和计时边界；失败只清理本 run-id 的作业/预约。

该方案用固定 HEAD 与本地批准 patch 组成可复现候选，保留服务器现有 CRLF 工作树及 Ember 其他成果。它尚未证明合格 Foundry v2 与新 opt-in 的模型兼容性。
