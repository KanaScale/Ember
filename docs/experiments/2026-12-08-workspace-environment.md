# 主工作区环境准备与旧源码快照清理

2026-12-08：**服务器主目录可直接运行现有三组实验。** 原合格 Python 环境完整，无需重装或升级依赖；此前示例误将原生库环境 `foundry-native-deps` 当作 Python 环境，本次已修正。新增[环境检查入口](../../experiments/check_server_environment.py)，[配置样例](../../experiments/three_way_metrics.example.json)直接指向主工作区，runner 默认一轮。

## 清理结果

233 处旧 Ember 源码副本中的 68,675 个源码/字节码文件已移除，展开源码逻辑大小 507,018,319 bytes；3,877 份唯一内容去重保存为 18,379,722-byte 证据包。按文件块和硬链接计数估算净释放 **628,150,272 bytes（约 599 MiB）**。清理后原扫描范围内不再存在可导入的旧 `ember/__init__.py` 副本。

仅删除清单中的已校验源码，混放的 results/runs、日志、JSON、图归档、Runtime、外部 SGLang 及模型均保留。维护目录：`/data/nvme2/kanascale/Ember/maintenance/snapshot-cleanup-env-20261208`，含 `snapshot-inventory.json`、`cleanup-summary.json` 和 `source-store.tar.gz`；归档内 `manifest.json` 保存原相对路径及 SHA256/mode/mtime，`blobs/<sha256>` 保存唯一内容，全部回读校验后才删除展开文件。证据包 SHA256：`3319ef6e631134270da582e014c579b1e7995bc64c903a1e2ffcde16bde1ebfc`。

## 环境与验证

- 主工作区：`/home/kanascale/Ember`，实际 `ember.__file__` 指向此目录。
- Python：`/home/kanascale/ember-baselines/envs/sglang-foundry-seeded-b8eab/bin/python`。
- Torch `2.14.1+cu130`、FlashInfer `0.7.4`、Transformers `5.19.0`；五份已验收 FlashInfer 后端文件哈希匹配；原始 Foundry wheel RECORD 校验通过。
- Runtime v4、SGLang 冻结源码及原始 Foundry wheel 路径沿用历史合格配置；BLAS workspace 库配置已补齐。主目录相关 **44 项 CPU 检查通过**。

最小 GPU 验证：Qwen3-32B BF16 / TP4 / GPU4–7，同一 128 输入→128 输出短请求，普通 SG native、SG+Foundry LOAD、Ember LOAD 各一次；复用匹配的历史图归档，从当前主目录导入 Ember，不复制源码。

| 组 | 启动至 Ready | 完整输出 |
|---|---:|---|
| 普通 SGLang | 35.351 s | 128 token |
| SGLang + Foundry LOAD | 33.399 s | 与普通 SG 一致 |
| Ember LOAD | 19.539 s | 与普通 SG 一致，四 rank 零 capture |

使用已有 reserve `r_b77081e892dd4acdbf597e8dbadc5539`，北京时间 14:00–18:00；无新 claim，三组进程已清理、reserve 保留。原始验证结果在 `experiments/runs/workspace-environment-20261208/`，包含身份清单、config、allocation、逐组日志/summary、`summary.json`、`cleanup.json` 和最终 scheduler 状态。相关 CPU 日志位于上述 maintenance 目录。

## 直接执行

以下命令在 h20 上运行。配置的 `ember_source` 已是 `/home/kanascale/Ember`，子进程环境由 runner 设置，包含 Runtime、BLAS 和 GPU 可见性；运行前由 runner 核验/取得当前 scheduler 分配。

```bash
cd /home/kanascale/Ember
PY=/home/kanascale/ember-baselines/envs/sglang-foundry-seeded-b8eab/bin/python
$PY experiments/three_way_metrics.py run --config experiments/three_way_metrics.example.json --rounds 1
$PY experiments/three_way_metrics.py summarize --config experiments/three_way_metrics.example.json
```

本次已为样例配置准备 fixture，输出目录为 `experiments/runs/three-way-workspace-20261208`，尚未执行正式七场景。以后新一轮复制 JSON、改用新的 output 路径，再运行 `prepare --config 新配置`；不能覆盖旧结果。再次检查环境可以运行下面命令，output 必须是新目录；加 `--gpu` 才进行三组 GPU 验证。

```bash
$PY experiments/check_server_environment.py --output experiments/runs/environment-check-new
```

适用说明：本次是环境可用性与固定配置正确性检查，不替代新版全方位实验。现有三组七场景可直接执行；[v2 方案](2026-12-08-comparison-v2-plan.md)中的新增原生优化基线、统一服务端插桩和持续到达负载仍待实现。历史图归档只在合同匹配时复用，修改执行合同后应新 SAVE。空间数字是文件块估算，不是共享文件系统可用量差值。
