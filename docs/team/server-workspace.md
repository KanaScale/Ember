# 服务器工作区与实验入口

2026-12-08：服务器 `/home/kanascale/Ember` 已从 `5d244af` 更新至包含 `4944da3` 的 main，保留当前已验收 decode 优化和新版实验方案。后续直接在此工作区开发、测试、运行；本地副本用于编辑/查看时先与服务器核对，不能覆盖服务器新改动。

## 目录

| 路径 | 用途 |
|---|---|
| `/home/kanascale/Ember` | 唯一 Ember 实验源码工作区 |
| `experiments/runs` | 链接至 `/data/nvme2/kanascale/Ember/experiments/runs`，新实验输出和归档 |
| `experiments/results` | 链接至 `/data/nvme2/kanascale/Ember/experiments/results`，原始结果与历史证据 |
| `/home/kanascale/data` | 指向 `/data/nvme2/kanascale` |
| `/home/kanascale/ember-baselines/envs/{sglang-upstream-0.5.23,sglang-foundry-push-probe,vllm-upstream-0.33.0}` | 旧基线环境，原路径保留链接，内容位于数据盘相同相对路径 |
| `/home/kanascale/{foundry-vllm-plan-a,foundry-vllm-next,foundry-vllm}` | 历史 Foundry/vLLM 目录，原路径保留链接，内容位于数据盘相同相对路径 |
| `/data/nvme2/kanascale/Ember/maintenance/workspace-sync-20261208-4944da3` | 本次维护清单、历史改动归档、更新日志 |

源码路径与实验输出路径分开。2026-12-08 已清理 233 处旧 source/candidate 中的展开源码，按内容去重保存为维护目录中的 `source-store.tar.gz`（内含原路径/SHA256/mode/mtime 清单）。原始结果、图归档、Runtime 和外部框架安装保留；旧源码路径不再可执行，新实验统一导入主工作区。

2026-12-10 存储整理：上述六处旧环境/历史目录逐项复制到数据盘，经 `rsync` checksum/元数据比较、原路径链接及环境导入核对后移除系统盘原副本。`/home/kanascale` 实际占用 72.47→21.81 GB（少 50.66 GB）；清单见数据盘 `Ember/experiments/runs/storage-migration-20261210-cold/manifest.json`。当前 Ember 验收环境 `ember-baselines/envs/sglang-foundry-seeded-b8eab`、独立 `envs/foundry-vllm` 和 `Ember` 源码保留在系统盘，以免改变后续性能实验的软件读取路径。模型、缓存及 runs/results 原已位于数据盘。`/tmp` 中的大目录属其他账号，未操作。

## 更新与身份记录

服务器本地 Git 使用 non-cone sparse-checkout，仅排除 `/experiments/results/` 的历史已跟踪数据，其余源码正常检出；这是为了保留数据盘符号链接，不是新工作区。`.gitignore` 同时忽略 runs/results 目录或符号链接。不要直接 disable sparse-checkout 或强制恢复 results，避免 Git 写入历史数据路径。

新实验以本目录为 cwd，并确保 `PYTHONPATH`、配置 `ember_source`、实际 `ember.__file__` 指向本目录。每组开始/结束保存 `git rev-parse HEAD`、`git status --short`、`git diff --binary HEAD`，以及使用到的未跟踪源码和 Runtime/模型/归档摘要；源码身份改变的波次单列。先确认没有本任务进程，再顺序切换同一工作区的基线/候选；测量期间不编辑代码。持久化合同改变时新 SAVE，不能仅因工作区已更新就复用旧图归档。

当前三组 runner 的 `ember_source` 可以直接配置为本目录。旧增量驱动中写死的隔离路径仅属于历史复现；下一轮补充实验入口时沿用主目录，不照搬其快照逻辑。新实验方案见[对照方案](../experiments/2026-12-08-comparison-v2-plan.md)。

## 历史改动保存

更新前 Git 显示 374 个 tracked 变动（包括 results 链接造成的大量缺失）和 113 个 untracked 路径。排除数据目录后保留了 134 条源码/材料记录：77 个文件已与 main 相同，40 个内容不同，15 个只在旧工作区存在，2 个原已删除。`historical-worktree.tar.gz` 逐文件 SHA256 回读校验通过；`tracked.patch`、`index.patch`、`manifest-before.json`、`comparison-to-main.json` 与更新日志保存在维护目录。

Git 另保留 stash `5720aa12998f5100574e5ada45408a295eb36e32`，说明为 `Preserve server historical worktree before main sync 2026-12-08`。如需恢复旧研究，先查看 diff 并按文件提取，不向当前 main 整体应用旧 stash。备份只保存证据，不作为后续执行目录。

环境已核验：实际 Python 是 `/home/kanascale/ember-baselines/envs/sglang-foundry-seeded-b8eab/bin/python`，Torch `2.14.1+cu130`、FlashInfer `0.7.4`、Transformers `5.19.0`，已验收后端哈希匹配。`foundry-native-deps` 本来只提供 Boost 等原生库，其下没有 Python 不代表环境损坏；此前将它当作 Python 路径的示例配置已修正，并补上 BLAS 库路径。主目录 44 项 CPU 检查及三组各一次短请求通过，128 token 完全一致，Ember 四 rank 零 capture。GPU 4–7 作业已清理，原 reserve 保留。具体命令与证据见[环境准备记录](../experiments/2026-12-08-workspace-environment.md)。
