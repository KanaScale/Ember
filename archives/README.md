# 本地归档

`history_experiments.zip` 与对应清单随 Git 保存，确保已整理的历史文档可以恢复。其余 ZIP 和大体积本地清理清单仅保留在工作站，不随主仓库提交。

- `multi-agent-team-2026-11-30.zip`：已停用的多 Agent 配置和流程。
- `ember-historical-local-artifacts-2026-12-01.zip`：旧运行目录、一次性启动脚本、源码传输包、站点旧包和 `before-*` 调试快照。原路径、每个文件的 SHA256、大小及归档 SHA256 见同名 `-manifest.json`；ZIP CRC 和逐文件 SHA256 已验证。共 64 个原路径、333 个文件，归档前约 424 MiB，压缩包约 205 MiB。原目录中的副本已移除。
- `history_experiments.zip`：26 份早期基线、增量验证和中间诊断文档；原路径、标题和逐文件 SHA256 见 `history_experiments-manifest.json`，可从[历史索引](../docs/experiments/history.md)按原文件名定位。ZIP CRC 与逐文件 SHA256 已核验，原路径副本已移除。当前结论和后续 GPU 工作所需文档仍在 `docs/experiments/`。

首次清理未归档当前源码、测试、实验文档、被文档或测试引用的 `experiments/results/h20-*` 原始证据，以及测试所用的 `experiments/runs/sglang-foundry-dep-b8eab` 源快照；本次仅追加上述历史实验文档包，未移动原始结果。未来需要旧文件时，先查 manifest，并解压到独立目录核对，不直接覆盖工作区。

## 2026-12-04 恢复策略实验收敛

[restore-policy-experiments-2026-12-04.zip](restore-policy-experiments-2026-12-04.zip)保留清理前69份源码、测试及11个退役runner/overlay，解压到独立目录用于历史查阅。历史复现应优先使用各实验冻结source/Runtime；当前引擎不再接受旧restore参数。活动Runtime入口为[runtime/native_restore](../runtime/native_restore/README.md)，判定与验证见[清理记录](../docs/experiments/2026-12-04-restore-unified.md)。

## 原生引擎阶段文档（2026-12-05，随 Git 保留）

`native-engine-docs-2026-12-05.zip` 保存 15 份已被最终结论替代的中间记录，以及 README、原生引擎使用、状态、接口、架构的 5 份整理前快照。逐文件 SHA256 与 ZIP SHA256 见 [清单](native-engine-docs-2026-12-05.json)，原路径与标题见[查阅索引](../docs/experiments/native-engine-history.md)。归档逐字节验证后才移出活动文档；不含私有报告、原始日志或模型归档。

该文档 ZIP 与既有本地实验源码 ZIP 的范围不同：前者随此次提交保留，后者仍按原说明留本地。当前数据入口为[核心实验索引](../docs/experiments/README.md)。
