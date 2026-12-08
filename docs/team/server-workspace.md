# 服务器工作区与实验入口

2026-12-08：服务器 `/home/kanascale/Ember` 已从 `5d244af` 更新至包含 `4944da3` 的 main，保留当前已验收 decode 优化和新版实验方案。后续直接在此工作区开发、测试、运行；本地副本用于编辑/查看时先与服务器核对，不能覆盖服务器新改动。

## 目录

| 路径 | 用途 |
|---|---|
| `/home/kanascale/Ember` | 唯一 Ember 实验源码工作区 |
| `experiments/runs` | 链接至 `/data/nvme2/kanascale/Ember/experiments/runs`，新实验输出和归档 |
| `experiments/results` | 链接至 `/data/nvme2/kanascale/Ember/experiments/results`，原始结果与历史证据 |
| `/home/kanascale/data` | 指向 `/data/nvme2/kanascale` |
| `/data/nvme2/kanascale/Ember/maintenance/workspace-sync-20261208-4944da3` | 本次维护清单、历史改动归档、更新日志 |

源码路径与实验输出路径分开。历史 runs 中的 source/candidate 及旧 Runtime/外部框架安装保留，不移动以免破坏证据引用；新实验不导入其中的 Ember 源码，也不再创建这些执行副本。

## 更新与身份记录

服务器本地 Git 使用 non-cone sparse-checkout，仅排除 `/experiments/results/` 的历史已跟踪数据，其余源码正常检出；这是为了保留数据盘符号链接，不是新工作区。`.gitignore` 同时忽略 runs/results 目录或符号链接。不要直接 disable sparse-checkout 或强制恢复 results，避免 Git 写入历史数据路径。

新实验以本目录为 cwd，并确保 `PYTHONPATH`、配置 `ember_source`、实际 `ember.__file__` 指向本目录。每组开始/结束保存 `git rev-parse HEAD`、`git status --short`、`git diff --binary HEAD`，以及使用到的未跟踪源码和 Runtime/模型/归档摘要；源码身份改变的波次单列。先确认没有本任务进程，再顺序切换同一工作区的基线/候选；测量期间不编辑代码。持久化合同改变时新 SAVE，不能仅因工作区已更新就复用旧图归档。

当前三组 runner 的 `ember_source` 可以直接配置为本目录。旧增量驱动中写死的隔离路径仅属于历史复现；下一轮补充实验入口时沿用主目录，不照搬其快照逻辑。新实验方案见[对照方案](../experiments/2026-12-08-comparison-v2-plan.md)。

## 历史改动保存

更新前 Git 显示 374 个 tracked 变动（包括 results 链接造成的大量缺失）和 113 个 untracked 路径。排除数据目录后保留了 134 条源码/材料记录：77 个文件已与 main 相同，40 个内容不同，15 个只在旧工作区存在，2 个原已删除。`historical-worktree.tar.gz` 逐文件 SHA256 回读校验通过；`tracked.patch`、`index.patch`、`manifest-before.json`、`comparison-to-main.json` 与更新日志保存在维护目录。

Git 另保留 stash `5720aa12998f5100574e5ada45408a295eb36e32`，说明为 `Preserve server historical worktree before main sync 2026-12-08`。如需恢复旧研究，先查看 diff 并按文件提取，不向当前 main 整体应用旧 stash。备份只保存证据，不作为后续执行目录。

环境状态：原 `/home/kanascale/envs/foundry-native-deps/bin/python` 当前不存在，本次不重装或切换合格基线依赖。后续 GPU 实验须先恢复/核验正确 Python、FlashInfer、Foundry Runtime 与二进制身份，再按 gpu-scheduler 取得有效分配。本次仅整理目录、更新源码及做离线检查，没有运行 GPU 实验。
