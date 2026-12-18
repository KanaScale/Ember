# SGLang + Foundry 的 Import Plan

2026-12-16 · Qwen3-32B BF16 TP4 · [移植基线](2026-12-14-sglang-port.md) · [原始时钟复算](../../experiments/results/sglang-import-20261216/analysis.json)

**在已经移植四项启动优化的 SGLang + Foundry 上，Import Plan 将新进程到首条正确 32 token 的时间从 19.914 秒缩短到 18.348 秒，提前 1.567 秒（7.87%）。** 选取传输耗时接近的补测基线。C64 稳态 1800.70 → 1801.70 token/s，显存相同。

## 哪些工作移出了启动路径

1. 离线使用同一 Python 环境构建包名到发行包的映射和 Transformers 模型导出表，得到 208 项包名、1,566 个模型子模块条目。LOAD 在两处全局查询复用这张表，单模型子目录查询沿用原函数。Transformers 顶层还会向缓存字典写入通用导出，构建时从未修改的索引生成，读取时返回独立字典。
2. 从 checkpoint 配置确定 Qwen3ForCausalLM，借用 SGLang 的外部注册入口优先注册原生 `sglang.srt.models.qwen3.EntryClass`。默认全模型注册保留到其他架构需要时再执行。四个 rank 在模型初始化后均命中两处索引，未扫描全模型。每 rank 已导入的 SGLang 模型模块从 338 个降至 14 个，总模块数从 8,739 降至 7,672。
3. 独立 CPU 对照隐藏 GPU，核对两份模型导出映射、包名映射及模型类。Engine 与 Scheduler 导入 7.974 → 7.282 秒，随后解析模型类 1.520 → 0.014 秒。生成计划约 1.68 秒（从驱动进入构建函数前计时），新写入的索引、适配文件和注册入口合计 287,256 字节，另有清单与指向原依赖的链接。复用已有 SAVE 产物。

## 真机 LOAD

| 指标 | 首次基线 | Import Plan | 补测基线 |
|---|---:|---:|---:|
| 主进程导入耗时（秒） | 9.753 | 9.460 | 9.740 |
| 最晚调度进程完成导入（秒） | 10.398 | 9.749 | 10.441 |
| 最晚接收配置（秒） | 10.820 | 10.571 | 10.866 |
| 最晚进入权重绑定（秒） | 14.289 | 13.070 | 14.419 |
| 最晚启动权重流水线（秒） | 14.366 | 13.145 | 14.493 |
| 最晚权重到齐（秒） | 17.326 | 14.738 | 16.139 |
| Ready（秒） | 18.878 | 17.027 | 18.595 |
| 首 token（秒） | 20.203 | 18.156 | 19.662 |
| 首条 32 token 完成（秒） | 20.308 | 18.348 | 19.914 |
| C64 稳态输出 token/s | 1796.81 | 1801.70 | 1800.70 |
| 整批输出 token/s | 1553.02 | 1556.28 | 1555.37 |
| 启动峰值 MiB/卡 | 31916.5 | 31916.5 | 31916.5 |
| 请求峰值 MiB/卡 | 32196.5 | 32196.5 | 32196.5 |

除第一行外，各时间为相对进程创建前的时刻，来自 h20 单调时钟。三组各 133 条，399 条 token ID 和文本均匹配外部参考。每组先发 1+4 条 32 token 请求，再发 128 条 2048 → 1024，greedy，忽略 EOS。计量中间 65,536 个输出 token，平均在途 64，日志最大运行 53，未见抢占或回退提示。四 rank 各恢复 7 张图，地址游标一致，实际图恢复每 rank 约 51–53 毫秒。

**主要差距出现在模型加载前。** 相对补测基线，主进程导入仅快 0.280 秒，最晚收到配置提前 0.296 秒。从最晚收到配置到最晚进入权重绑定又从 3.553 降到 2.499 秒，合计使绑定提前 1.349 秒。该区间还包含分布式初始化等任务。首次基线与候选的传输窗口为 2.960 / 1.593 秒，首次端到端差 1.960 秒。因传输异常，仅在候选后补测一次基线，传输恢复至 1.647 秒，使用此组作主要比较。补测时仅额外存在离线复算脚本，计时源码和二进制哈希一致。首次构建发现 Transformers 在导入后修改共享的顶层索引，改为比较原始映射并对加载结果做浅拷贝后通过 CPU 检查。

## 复现

- h20 GPU 4–7，CPU 90–179，热页缓存，单卡 32 GiB，context 4096，163,840 KV token，FlashInfer、Torch 对称内存、混合批、七个 Decode 桶，关闭 Prefill 捕获、FlashInfer 自动调优和自定义 all-reduce。保留并行拉起进程、按 rank 提前初始化 CUDA、索引与原生异步传输、延后等待。唯一实验变量是同时开启离线导入映射和模型优先注册。
- Ember `7d4aca8` 加[实验入口](../../experiments/sglang_import_plan.py)，SHA-256 前缀 `adccd615be05`。沿用 [SGLang 3e966530](https://github.com/sgl-project/sglang/commit/3e966530) 既有 Foundry 适配环境做同版本消融。当前[稳定版 1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0) 不含该实验使用的 Foundry 接口。Python 3.12.16、Torch 2.14.1、Transformers 5.19.0、FlashInfer 0.7.6.post1、Foundry 0.1.0。原归档 `p02-20261212/archive-c2` 清单 `51183a412009`，权重索引 `default-buckets-20261214/archive` 清单 `eb71a008f4e4`。
- 原始目录为 h20 的 `experiments/runs/sglang-import-20261216`。计划与生成清单在 `plan/`，各组的参数、环境、分配、四 rank 事件、输出与显存采样在 `gpu/`。[三组复算](../../experiments/results/sglang-import-20261216/analysis.json)对应目录 base、plan、base_r。使用已有预约 `r_e1499ccac3ee4bc88e3345e4b9225fc4`，北京时间 20:00–22:00，作业已清理，原预约保留。
- 在 h20 项目根目录复用已生成的 plan 可直接运行新组，首次构建要求 plan 目录不存在。准备及 CPU 检查用上述 SGLang 环境，计时和[复算](../../experiments/sglang_import_report.py)使用原移植实验的控制端环境。下列命令中的 `SG`、`SG_PY`、`BENCH_PY` 与历史运行的命令记录一致。

```bash
SG=/data/nvme2/kanascale/vendor/sglang-upstream-3e966530/python
SG_PY=/data/nvme2/kanascale/envs/sglang-foundry-upstream-3e966530/bin/python
BENCH_PY=/home/kanascale/ember-baselines/envs/sglang-foundry-seeded-b8eab/bin/python
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# 首次构建。复算已有记录时无需再次生成，也不要覆盖已有目录。
CUDA_VISIBLE_DEVICES="" TORCHDYNAMO_DISABLE=1 PYTHONPATH="$SG:$PWD" "$SG_PY" -B -m experiments.sglang_import_plan build
CUDA_VISIBLE_DEVICES="" TORCHDYNAMO_DISABLE=1 PYTHONPATH="$SG:$PWD" "$SG_PY" -B -m experiments.sglang_import_plan cpu
CUDA_VISIBLE_DEVICES="" TORCHDYNAMO_DISABLE=1 SGLANG_EXTERNAL_MODEL_PACKAGE=sg_planned_model PYTHONPATH="$PWD/experiments/runs/sglang-import-20261216/plan:$SG:$PWD" "$SG_PY" -B -m experiments.sglang_import_plan cpu
# LEASE 为当次覆盖 GPU 4–7 的有效分配。NAME 选用未占用的目录名。
CUDA_VISIBLE_DEVICES=4,5,6,7 taskset -c 90-179 "$BENCH_PY" -B -m experiments.sglang_import_plan run "$LEASE" base "$BASE_NAME"
CUDA_VISIBLE_DEVICES=4,5,6,7 taskset -c 90-179 "$BENCH_PY" -B -m experiments.sglang_import_plan run "$LEASE" plan "$PLAN_NAME"
CUDA_VISIBLE_DEVICES="" "$BENCH_PY" -B -m experiments.sglang_import_report "$BASE_NAME" "$PLAN_NAME"
```

本轮为单机、固定依赖与同一热缓存模型的组合消融。包索引依赖安装环境，环境或模型改变后需重新构建并验证。两项改动的独立收益、跨环境复用和由 DMA 进度驱动的渐进导入未测。全程使用直接引擎调用，时间从创建进程前到首条正确 32 token 文本完成，未把外部实验加速归到 Ember 自身。
