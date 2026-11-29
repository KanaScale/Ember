# 通信实验的启动前源码核验（CPU）

## 解决的问题

过去 `run_sglang_foundry_tp2.py` 将 `--sglang-commit` 原样写入结果；填写正确不等于实际导入正确。与此同时，已验收通信环境和新构建 Foundry 都报告 `0.1.0rc5`，但 Python 实现、二进制和归档版本不同。仅依赖版本号可能让错误组合占用 GPU 后才失败。

新增 [`sglang_source_preflight.py`](../../experiments/sglang_source_preflight.py)，并接入 TP2/TP4 运行器，在查询分配、建立输出目录和启动服务前执行。检查使用与服务相同的 Python、工作目录和 `PYTHONPATH`，以子进程 `python -m` 保留同样的包解析顺序；检查进程额外设置 `CUDA_VISIBLE_DEVICES=''`。

## 核验范围

- 不导入 SGLang、Foundry、Torch 或 CUDA；只查找顶层包位置、读取文件、包版本元数据和 Git HEAD。
- 核对实际 SGLang HEAD 与要求的完整 commit；记录 communicator、worker、full CUDA Graph backend 的内容 SHA256。HEAD **不意味着整个目录没有修改**。
- 对已验收的 push / tp4-pull 模式，强制匹配 `b8eab207...`、通信源码 SHA，以及 Foundry `graph.py`、`ops` 二进制、pins 和对应 hooks 的已验收 SHA；TP2 与 TP4 hooks 不能混用。
- 非实验模式只核对 commit 并记录所选文件，不将任意 Foundry 构建标记为已验收。
- 运行结果新增 `source-provenance.json`，summary 同时保留声明和实际 commit。

这是固定 H20 / Linux CPython 3.12 通信实验的来源检查，不是完整依赖锁、模型身份检查、CUDA ABI 验证或所有源文件的完整性审计。worker 诊断钩子允许存在，其实际 hash 会被记录；没有自动授权修改已验收通信实现。新构建应建立独立验收证据，不通过改版本标签绕过检查。

## 实测验收

在 h20 的现有隔离环境，以 CPU 完成：

| 场景 | 结果 |
| --- | --- |
| TP2 push 已验收环境 | 通过，实际 commit / 指纹吻合 |
| TP4 pull 独立 overlay | 通过，正确区分 TP4 hooks |
| TP4 模式误用 TP2 overlay | 拒绝，未创建输出 |
| TP4 模式误用新 Foundry `8ebf121`（同为 rc5） | 拒绝，graph / ops / pins / hooks 不匹配 |
| 完整运行器填写错误 commit，并传入无效占位 claim | 在源码检查阶段拒绝，未查询该 claim、未启动服务或创建实验目录 |

两套有效环境均为 Torch `2.14.1+cu130`、FlashInfer `0.7.4`、Foundry `0.1.0rc5`；SGLang 包元数据为 `0.0.0.dev0`，因此实际 commit 和文件指纹尤其必要。失败测试不修改环境、归档或安装文件。

本地新增 3 项回归测试覆盖错误 commit、源文件/二进制变化、补丁混用、只解析不执行包。相关 SGLang 35 项测试通过；其中本机 HTTP 测试首次受 Windows 网络权限限制，单独允许本机连接后通过。没有为此次运行前检查重新跑 GPU 吞吐。

结果：[有效环境与负例 JSON / 日志](../../experiments/results/h20-2026-11-29-source-preflight/)。

## GPU 预约前独立检查

在 h20 的 Ember 根目录，以未来实验将使用的同一环境运行；输出路径必须不存在：

```bash
CUDA_VISIBLE_DEVICES='' \
PYTHONPATH=/home/kanascale/ember-baselines/overlays/sglang-tp4-pull:/home/kanascale/Ember \
/home/kanascale/ember-baselines/envs/sglang-foundry-push-probe/bin/python \
  -m experiments.sglang_source_preflight \
  --sglang-commit b8eab207d843333be3a5a6739678dd59fe47e89a \
  --probe-kind tp4-pull --output /tmp/ember-tp4-source-check.json
```

TP2 使用 `PYTHONPATH=/home/kanascale/Ember` 和 `--probe-kind push`。CPU 检查通过后再取得 GPU 分配；真正运行器仍会再次核验来源。不要因为源码检查通过而跳过 scheduler、输出正确性或实际派发验收。
