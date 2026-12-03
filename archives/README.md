# 本地归档

`history_experiments.zip` 与对应清单随 Git 保存，确保已整理的历史文档可以恢复。其余 ZIP 和大体积本地清理清单仅保留在工作站，不随主仓库提交。

- `multi-agent-team-2026-11-30.zip`：已停用的多 Agent 配置和流程。
- `ember-historical-local-artifacts-2026-12-01.zip`：旧运行目录、一次性启动脚本、源码传输包、站点旧包和 `before-*` 调试快照。原路径、每个文件的 SHA256、大小及归档 SHA256 见同名 `-manifest.json`；ZIP CRC 和逐文件 SHA256 已验证。共 64 个原路径、333 个文件，归档前约 424 MiB，压缩包约 205 MiB。原目录中的副本已移除。
- `history_experiments.zip`：26 份早期基线、增量验证和中间诊断文档；原路径、标题和逐文件 SHA256 见 `history_experiments-manifest.json`，可从[历史索引](../docs/experiments/history.md)按原文件名定位。ZIP CRC 与逐文件 SHA256 已核验，原路径副本已移除。当前结论和后续 GPU 工作所需文档仍在 `docs/experiments/`。

首次清理未归档当前源码、测试、实验文档、被文档或测试引用的 `experiments/results/h20-*` 原始证据，以及测试所用的 `experiments/runs/sglang-foundry-dep-b8eab` 源快照；本次仅追加上述历史实验文档包，未移动原始结果。未来需要旧文件时，先查 manifest，并解压到独立目录核对，不直接覆盖工作区。
