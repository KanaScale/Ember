# h20：TP4 输入表 pull 的最小恢复

## 当前结论

固定 H20 TP4、Qwen3-32B BF16、SGLang fork `b8eab207d843333be3a5a6739678dd59fe47e89a`、Foundry `0.1.0rc5` 下，**输入表 two-shot pull 的独立 LOAD 已通过受控功能验收**：原生 Custom 与 LOAD 每臂 616 个请求、36,200 个 token，完整输出、结束原因及实际执行形状全部一致；每臂 52 次正常 EOS，两轮重复也一致。

本节功能实验包含元数据诊断，不提供性能收益。稳态收益须以之后移除诊断的交替实验为准。[此前真实 TP4 LOAD 对照](2026-11-29-h20-sglang-tp4-foundry.md)仅说明 Symm 替代路径有差额。

## 从依赖观察到修复

没有把 TP2 guard 放宽到 TP4。另建 Foundry Python 包副本 `/home/kanascale/ember-baselines/overlays/sglang-tp4-pull/foundry`，原基线与 TP2 环境不改动。安装脚本验证 rc5 两个原文件的 SHA256，通过 `--probe-kind tp4-pull` 把 capture scope 接到独立模块；pin 仅在显式实验环境变量开启时解除。

先运行原生短请求 → **SAVE-only**，禁止 LOAD。观察器在 communicator 的原生 `_register_graph_inputs()` 前保存本 rank 输入地址、尺寸、表行顺序与 workspace，随后原样调用注册。四个 rank 都成功完成，每 rank：

- 64 张 decode Graph，batch 1–64。
- 4,902 个 one-shot push 节点，与 push slot、epoch、stride 对应。
- 3,354 个输入表 two-shot pull 节点，与 3,354 个注册行一一对应。
- 每个 pull 节点的本地输入、尺寸、表行地址、rank、semaphore 与 workspace 全部匹配。

[SAVE 运行](../../experiments/results/h20-2026-11-29-sglang-tp4-pull/save-summary.json)和[离线归档核验](../../experiments/results/h20-2026-11-29-sglang-tp4-pull/save-audit.json)。原始 archive 保留在 h20 `experiments/runs/tp4-pull-observe-2026-11-29a/archive`。

LOAD 修复只做三件事：

1. scope 开始时检查固定 communicator 源码指纹、单节点 SM90 TP4 拓扑、无强制算法，并将真实 workspace 与 SAVE 观察/归档配对。
2. 在原生 `graph_capture()` 退出、输入注册原本发生的位置，确认待注册列表和表行为空，补回 SAVE 的本地输入/尺寸列表，再调用原生 IPC/VMM 注册。重新获取本进程的句柄、peer 映射和表内容，不复用 SAVE 的进程句柄或 peer 地址。
3. 注册结束后确认行数、所有 peer 项非零，以及每行本 rank 地址等于对应的本地输入。方法包装在 scope 结束时恢复；正常 Graph replay 没有新增 Python 调用层。

本轮在四 rank 都实际观察到 **3,354 行空表 → 3,354 行已注册**，不是仅依据 Host 计数推断。LOAD 的 workspace 地址与归档全部匹配；本地输入与 peer 项检查通过。[LOAD guard 记录](../../experiments/results/h20-2026-11-29-sglang-tp4-pull/load-guard-audit.json)。

## 受控边界验收

代码 prompt 的 batch 38/39/64、较长上下文的 batch 39/64，以及由 26 个 EOS prompt 和 38 个代码 prompt 组成的 batch 64，各两轮。固定长度请求生成 64 token；混合组正常 EOS。原生策略在 batch 38 使用 push，在 39–64 使用表项 pull；混合组实际经过 **decode Graph 64→38**，即从 pull 切回 push。

每臂 616 个请求、36,200 个 token，完整 token、结束原因、逐步执行形状 616/616 一致；每臂 52 个 EOS，两次重复无差异。分析器会拒绝没有形成指定单一 prefill batch、固定长度 decode 拆批、没有真实 Graph replay、缺失预定 64→38 切换或输出差异的运行。[严格配对分析](../../experiments/results/h20-2026-11-29-sglang-tp4-pull/controlled-analysis.json)、[运行摘要](../../experiments/results/h20-2026-11-29-sglang-tp4-pull/controlled-summary.json)和同目录两个 `arm*-controlled.json` 保存完整输入输出。

这仍只是在固定版本、硬件与负载边界内的实验原型。没有验证多节点、其他 TP 宽度、MoE/DP/CP/EP、其他模型、非 BF16、任意异步调度 bitwise 一致、长期压力或通用 archive 兼容性。保存一份输入地址列表是当前候选的最小补丁，不等于已经实现通用资源管理器。

## 复现与回滚

使用 `/home/kanascale/ember-baselines/envs/sglang-foundry-push-probe/bin/python` 的绝对路径，设置 `PYTHONPATH=/home/kanascale/ember-baselines/overlays/sglang-tp4-pull:/home/kanascale/Ember`。先查询 scheduler 并取得真实四卡分配。

- SAVE 观察：运行器指定 `--tp4-pull-observe --modes native-custom save --concurrency 1 32 64 --smoke --runs 1`，并提供当前分配、模型、固定提交和新输出目录。该开关明确拒绝 LOAD。
- LOAD 验收：指定 `--tp4-pull-restore --existing-config <上述foundry.toml> --modes native-custom load --controlled-suite tp4-boundary --concurrency 1 32 64 --runs 2`；此前安装 CPU metadata 诊断钩子，结束后恢复。该开关不接受 SAVE，且需要前一观察产生的 archive。
- 严格分析：`analyze_sglang_controlled_suite.py <运行目录> --output <分析JSON>`，失败会返回非零状态。
- 性能测量必须移除诊断钩子/参数；服务器本机计时，传输不在计时边界内。
- 回滚独立副本：安装脚本指定同一个 integration 目录、`--probe-kind tp4-pull --restore`；hash 或当前补丁不匹配时拒绝覆盖。去掉 overlay 的 `PYTHONPATH` 即重新使用原来的 TP2/基线包。

SAVE-only 分配 `c_a6d88575d8e54e50a6eda4ae970dbc0e` 于 17:07:47–17:09:51 使用；受控恢复分配 `c_eee371165d154450b3a435677a00e1fb` 于 17:14:59–17:17:12 使用，均在四卡清空后释放。临时 worker 钩子已恢复原始 SHA256。31 项相关 CPU 检查通过，包括真实归档节点的错误行/地址拒绝、注册调用缺失、旧状态残留与异常后方法恢复。
