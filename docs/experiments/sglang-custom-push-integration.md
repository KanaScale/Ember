# SGLang Custom push 实验集成与回滚

这是一份已验收配置的复现说明，不是 Foundry 官方功能，也不是通用 Custom AllReduce 支持。证据见[性能恢复](2026-11-29-h20-sglang-custom-push.md)和[受控输出验收](2026-11-29-h20-sglang-push-controlled.md)。

## 支持边界

- 固定 SGLang fork：`b8eab207d843333be3a5a6739678dd59fe47e89a`；Foundry `0.1.0rc5`。
- 已测 NVIDIA H20 ×2、Qwen3-32B BF16；允许的运行时拓扑限定 SM90、单节点、TP2，PP/DP/CP/EP 均为 1。
- target decode、完整 CUDA Graph、batch 1–32；prefill eager。测试配置关闭 radix cache 和 FlashInfer AllReduce fusion。
- 捕获时通信必须是 BF16 one-shot push；保留原生算法选择，不把不支持的路径强行改成 push。
- 不支持 v1、pull、跨节点、其他并行组合或 speculative scope；其他模型与硬件未经本轮验收。

核心矩阵每臂 218 个请求，原生/SAVE/LOAD 完整 token、结束原因和执行形状一致；边界矩阵原生/LOAD 每臂另 144 个请求一致，包含 batch 32 和 EOS 后 8→5 的 Graph 切换。无控制的异步请求仍可能因 prefill 分组和数值敏感性产生不同贪心序列。

## 最小改动

`prepare_foundry_custom_ar_probe.py` 只改 rc5 的两个 Python 文件，并先验证原始 SHA256：

1. `pins.py`：仅在 `EMBER_FOUNDRY_CUSTOM_AR_PROBE=1` 时放开 Custom AR、关闭替代 Symm；默认行为不变。
2. `hooks.py`：在既有 capture scope 中调用 `experiments.foundry_custom_ar_probe.probe_scope()`。

实验模块完成三层检查：scope/拓扑与 communicator 类型；capture 时的 dtype/原生算法/禁止 fallback；SAVE 后与 LOAD replay 前的归档节点和实际 rank/slot/epoch/stride 配对。正常 eager warmup 不受 capture 算法限制；scope 结束或异常退出均恢复 communicator 原方法，稳态 Graph replay 不经过新增 Python 包装层。

没有新增 GPU tensor、IPC 映射、输入指针表 sidecar 或 Graph 参数改写。成立的原因是当前 push 依赖的 workspace 已由既有初始化和 Foundry 地址恢复机制重新创建。归档检查依赖固定版本的 JSON 与 kernel 名称，不能代替任意 CUDA Graph 的依赖分析。

## h20 复现入口

实验环境位于 `/home/kanascale/ember-baselines/envs/sglang-foundry-push-probe`，原基线环境保留不动。必须使用该环境的 **绝对 Python 路径**；复制环境中的 activation 脚本可能仍指向原目录。源码与模型位于：

- Ember：`/home/kanascale/Ember`
- SGLang：`/home/kanascale/ember-baselines/sglang-foundry-dep-b8eab`
- 模型：`/home/kanascale/models/Qwen3-32B`

从 Ember 根目录设置 `PYTHONPATH=/home/kanascale/Ember`。隔离环境已经安装补丁，不要重复 `--apply`；若准备新环境，先复制基线，再对新环境的 `site-packages/foundry/integration/sglang` 运行安装脚本的默认 dry-run，确认两个 hash 后执行 `--apply`。不要向原基线环境安装。

预约 GPU 前先运行[CPU 源码核验](2026-11-29-h20-source-preflight.md)，TP2 选择 `--probe-kind push`。运行器也会自动核对实际包路径、SGLang commit 与已验收 Foundry 的源码/二进制指纹；`--sglang-commit` 不再只是一个写入结果的标签。相同 rc5 版本号不能替代这些核验。

GPU 工作前先查询 scheduler 并取得真实分配。运行器通过 `--claim-id` 或 `--reservation-id` 核验分配、时段、GPU 进程状态；`--gpus` 指定获配的物理编号。以下是工作负载入口（分配 ID 与输出目录必须按当前作业填写）：

```bash
export PYTHONPATH=/home/kanascale/Ember
PY=/home/kanascale/ember-baselines/envs/sglang-foundry-push-probe/bin/python

# 核心功能矩阵：先安装仅用于观察形状的 worker 钩子。
"$PY" experiments/prepare_sglang_batch_diagnostic.py \
  --worker /home/kanascale/ember-baselines/sglang-foundry-dep-b8eab/python/sglang/srt/managers/tp_worker.py

"$PY" experiments/run_sglang_foundry_tp2.py \
  --claim-id "$CLAIM_ID" --gpus 4 5 \
  --model /home/kanascale/models/Qwen3-32B \
  --output "$RUN_OUTPUT" \
  --sglang-commit b8eab207d843333be3a5a6739678dd59fe47e89a \
  --experimental-custom-ar --controlled-suite core --runs 2 \
  --modes native-custom save load

"$PY" experiments/analyze_sglang_controlled_suite.py "$RUN_OUTPUT" \
  --output "$RUN_OUTPUT/controlled-analysis.json"
```

运行结束后，无论成功与否都应恢复 worker 钩子（同一安装命令加 `--restore`）；确认 GPU 无本作业残留进程后，立即 `scheduler claim release "$CLAIM_ID"`，预约则使用 `scheduler reserve cancel`。运行器会停止自身服务进程组并等待 GPU 清空，分配释放由外层作业负责。

边界矩阵使用 `--controlled-suite boundary --modes native-custom load --existing-config <本次SAVE的foundry.toml>`。性能复测不安装 worker 诊断钩子、不加 `--controlled-suite`/`--batch-diagnostic`，在 h20 回环端口计时，结束后才传结果。

## 回滚与失败处理

Foundry 集成的完整回滚：对隔离环境的 integration 目录执行 `prepare_foundry_custom_ar_probe.py --integration-dir <目录> --restore`。脚本先验证备份原文 hash 和两个当前文件是否仍等于预期补丁，再统一恢复；若有其他修改则拒绝覆盖。正常使用默认关闭实验环境变量也会保留原始 pin 行为，但不等于删除补丁。

遇到错误拓扑、不支持的算法/dtype、输入表行注册、归档地址不一致或 Foundry fallback 时，应保留归档与日志并停止该配置。不要移除 guard、强制算法或把 `all_passed` 的“完成返回”字段当作严格输出等价；严格验收以独立分析器的结果为准。
