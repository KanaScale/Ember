# 实验诊断材料归档（2026-12-12）

从活动目录移出 **13 份历史实验文档、46 个一次性诊断脚本**。这些文件没有被保留文档、实验脚本或测试引用；EP、Runtime、固定显存预算的当前结论、复现入口、原始 `runs/results`、生产源码和测试仍在原路径。完整路径、大小和逐文件 SHA256 见两份清单。

| 来源 | 压缩包 | 清单 | 原大小 | ZIP SHA256 |
| --- | --- | --- | ---: | --- |
| h20 服务器 | [h20 ZIP](experiment-diagnostics-2026-12-12-h20.zip) | [h20 清单](experiment-diagnostics-2026-12-12-h20.json) | 277,399 字节 | `01c3d1631c4d38cac7b6a4a4c7d0cd6f25573535470ad276e1299b212ec6fb03` |
| 本地工作区 | [local ZIP](experiment-diagnostics-2026-12-12-local.zip) | [local 清单](experiment-diagnostics-2026-12-12-local.json) | 278,100 字节 | `7317f6b7f724708619d73d79cb4dc1c4409235387f1d9ffb024ce5cc17a926e2` |

两端有11个同名文件的内容不同，因而分别存档；两份 ZIP 和清单已在本地、服务器互备。归档前后对每个文件执行 SHA256 与 ZIP CRC 检验，确认活动文档、脚本和测试没有引用这些原路径后才移走。恢复时将所需 ZIP 解压至独立目录，按清单核对，不直接覆盖当前工作区。[打包与校验工具](pack_experiment_diagnostics.py)保留在此目录。
