# 本地归档

`history_experiments.zip`、`native-engine-docs-2026-12-05.zip` 与本轮两份实验诊断材料 ZIP 可随 Git 保存，确保移出活动目录的文档与脚本可恢复。其他 ZIP 和大体积本地清理清单仅保留在工作站。

- `multi-agent-team-2026-11-30.zip`：已停用的多 Agent 配置和流程。
- `ember-historical-local-artifacts-2026-12-01.zip`：旧运行目录、一次性启动脚本、源码传输包、站点旧包和 `before-*` 调试快照。原路径、每个文件的 SHA256、大小及归档 SHA256 见同名 `-manifest.json`；ZIP CRC 和逐文件 SHA256 已验证。共 64 个原路径、333 个文件，归档前约 424 MiB，压缩包约 205 MiB。原目录中的副本已移除。
- `history_experiments.zip`：26 份早期基线、增量验证和中间诊断文档；原路径、标题和逐文件 SHA256 见 `history_experiments-manifest.json`，可从[历史索引](../docs/experiments/history.md)按原文件名定位。ZIP CRC 与逐文件 SHA256 已核验，原路径副本已移除。当前结论和后续 GPU 工作所需文档仍在 `docs/experiments/`。

首次清理未归档当前源码、测试、实验文档、被文档或测试引用的 `experiments/results/h20-*` 原始证据，以及测试所用的 `experiments/runs/sglang-foundry-dep-b8eab` 源快照；本次仅追加上述历史实验文档包，未移动原始结果。未来需要旧文件时，先查 manifest，并解压到独立目录核对，不直接覆盖工作区。

## 2026-12-04 恢复策略实验收敛

[restore-policy-experiments-2026-12-04.zip](restore-policy-experiments-2026-12-04.zip)保留清理前69份源码、测试及11个退役runner/overlay，解压到独立目录用于历史查阅。历史复现应优先使用各实验冻结source/Runtime；当前引擎不再接受旧restore参数。活动Runtime入口为[runtime/native_restore](../runtime/native_restore/README.md)，判定与验证见[清理记录](../docs/experiments/2026-12-04-restore-unified.md)。

## 原生引擎阶段文档（2026-12-05，随 Git 保留）

`native-engine-docs-2026-12-05.zip` 保存 15 份已被最终结论替代的中间记录，以及 README、原生引擎使用、状态、接口、架构的 5 份整理前快照。逐文件 SHA256 与 ZIP SHA256 见 [清单](native-engine-docs-2026-12-05.json)，原路径与标题见[查阅索引](../docs/experiments/native-engine-history.md)。归档逐字节验证后才移出活动文档；不含私有报告、原始日志或模型归档。

该文档 ZIP 与既有本地实验源码 ZIP 的范围不同：前者随此次提交保留，后者仍按原说明留本地。当前数据入口为[核心实验索引](../docs/experiments/README.md)。

## h20 重复产物清理（2026-12-07）

用户授权对12份早期结果的`fatbin_image_packed.img`去重；全部SHA256为`e886691e7fcdc4f52c399fb98b0ebdb4cf1d09f1d4046dbf49f676959890e920`，保留原路径并合并为一个inode、12个硬链接，释放16.30 GiB。历史归档按只读使用，重新SAVE应使用新目录。另删除75,250个有对应源码的Python字节码缓存（1.42 GiB），源码、图归档和实验记录保留。

`experiments`占用109.34→91.62 GiB，减少17.72 GiB；同期文件系统空闲增加17.71 GiB。其余565,802个文件的路径及元数据摘要前后一致。完整记录在本地`experiments/results/storage-cleanup-20261207/{summary.json,manifest.json.gz,actions.jsonl}`，服务器副本在`/home/kanascale/storage-cleanup-20261207/`；清理脚本为[cleanup_h20_duplicate_artifacts.py](../experiments/cleanup_h20_duplicate_artifacts.py)。未执行模型/数据迁移。

## h20 数据盘迁移（2026-12-07，随后完成）

管理员提供`/data/nvme2/kanascale`后，使用`rsync -aH`迁移`/home/kanascale`下的`models`、`Ember/experiments/runs`、`Ember/experiments/results`和`.cache`，在data盘保持相同相对目录。全部四组checksum及元数据比对为空后，原路径替换为符号链接，再复核并释放旧副本；`~/data`由nvme0改指向nvme2。镜像去重关系保留（12路径、一个inode），未删除实验内容。源码和环境未迁移。

系统盘可用310.19→471.74 GiB，实测增加161.55 GiB；nvme2新增占用184.08 GiB。当前91份生产源码、3份Runtime/BLAS二进制哈希不变，Qwen3/TinyLlama全部18个模型分片可读，原环境CPU导入通过。源目录占用与文件系统空闲变化按各自口径记录，不混同。

脚本：[migrate_h20_data.py](../experiments/migrate_h20_data.py)。记录在本地`experiments/results/storage-migration-20261207/`及服务器`/home/kanascale/storage-migration-20261207/`，包含`plan.json`、`links.json`、`summary.json`、`postcheck.json`、复制统计、四组校验日志及CPU导入结果。后续数据写入沿用原路径即可；同步代码时保留目录链接。

## 实验诊断材料（2026-12-12）

[归档清单与恢复说明](experiment-diagnostics-2026-12-12.md)：13份历史实验文档和46个一次性诊断脚本，服务器与本地不同版本分别打包并双端互备；现行结论、复现入口、生产源码和原始结果仍在活动目录。
