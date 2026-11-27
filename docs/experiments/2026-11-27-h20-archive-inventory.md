# Foundry archive 文件组成（2026-11-27）

## 方法

用 [archive_inventory.py](../../experiments/archive_inventory.py) 只读统计 h20 上三个已有 archive 的文件大小、Graph JSON 中的 `nodes` 数量和 manifest 中的 topology group 数量。脚本不导入 PyTorch、Foundry，也不运行 GPU 代码。完整逐文件结果保存在[原始 JSON](../../experiments/results/archive-inventory-2026-11-27.json)。下表的 GB 使用十进制，百分比按 archive 总字节数计算。

| Archive | 总大小 | 打包 kernel image | Graph JSON | Graph binary | Graph bucket / 节点数 |
| --- | ---: | ---: | ---: | ---: | --- |
| 首次单 bucket 实验 | 2.139 GB | 2.132 GB（99.66%） | 4.66 MB | 1.70 MB | 1 / 2,280 |
| FlashInfer 跨页实验 | 1.609 GB | 1.591 GB（98.90%） | 12.37 MB | 4.47 MB | 1、2、4 / 每图 1,944 |
| 整段 prefill 跨页实验 | 1.609 GB | 1.591 GB（98.90%） | 12.37 MB | 4.47 MB | 1、2、4 / 每图 1,944 |

三个 archive 的 manifest 都有一个 topology group。两个跨页实验的各类文件大小相同；整段 prefill 发生在 decode Graph 外，这与两者使用相同 Graph 配置相符。大小相同不证明文件内容逐字节相同。

这三组现有数据中，打包 kernel image 占 archive 的 98.90%–99.66%，Graph JSON 与 binary 合计不到 1.1%。若目标是减少 archive 磁盘占用，应先定位 `fatbin_image_packed.img` 的内容和生成策略。首次实验与跨页实验的 batch、attention 路径及构建条件不同，不能把 2.139→1.609 GB 的差异归因于某一个因素。

本次只统计磁盘字节和序列化节点数。它不测 SAVE/LOAD I/O 时间、Graph build 时间、内存峰值，也不区分 kernel binary 中实际使用与未使用的代码。性能归因仍需之后在相同配置下重复测量。
