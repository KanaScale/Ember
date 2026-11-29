# h20：TP4 输入表 pull 的最小恢复

## 当前结论

固定 H20 TP4、Qwen3-32B BF16、SGLang fork `b8eab207d843333be3a5a6739678dd59fe47e89a`、Foundry `0.1.0rc5` 下，**输入表 two-shot pull 的独立 LOAD 已通过受控功能验收**：原生 Custom 与 LOAD 每臂 616 个请求、36,200 个 token，完整输出、结束原因及实际执行形状全部一致；每臂 52 次正常 EOS，两轮重复也一致。

功能实验包含元数据诊断，不提供性能收益；随后移除诊断的五臂实验显示，**恢复 LOAD 相对 Symm 的相邻吞吐优势为 2.6%–12.8%**。并发 1/32 接近原生 Custom，并发 64 两个 LOAD 臂低约 1.0%/2.6%，尚不能声称完全收回。[此前真实 TP4 LOAD 对照](2026-11-29-h20-sglang-tp4-foundry.md)已证实未修复 LOAD 与 Symm 接近。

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

### 移除诊断后的性能与派发

同一 H20 四卡、模型与版本，服务器本机 loopback 计时，每臂并发 1/32/64 各三轮、每请求 64 token；decode Graph 覆盖 1–64，关闭 padding。worker 已恢复原始 SHA256，无 metadata 诊断或 profiler。顺序及吞吐中位数如下（token/s）：

| 顺序 / 模式 | 并发 1 | 并发 32 | 并发 64 | 进程启动至 health（秒） |
| --- | ---: | ---: | ---: | ---: |
| 0 原生 Custom | 125.193 | 2579.057 | 3750.421 | 43.02 |
| 1 原生 Symm | 111.225 | 2440.446 | 3617.675 | 45.03 |
| 2 恢复 LOAD | 125.468 | 2583.520 | 3711.659 | 35.02 |
| 3 恢复 LOAD | 125.217 | 2582.962 | 3652.239 | 35.02 |
| 4 原生 Symm | 111.224 | 2441.198 | 3500.962 | 44.03 |

相邻 LOAD2/Symm1 分别为 **+12.806%/+5.863%/+2.598%**；反向顺序 LOAD3/Symm4 为 **+12.581%/+5.807%/+4.321%**。两个 LOAD 与原生 Custom0 比较，并发 1/32 差异在 0.22% 内；并发 64 为 −1.034%/−2.618%。Custom0 不是 LOAD 的相邻对照；并发 64 的 Symm 本身也有波动，所以不将残余差额归因于注册逻辑，也不继续重复颜色 prompt 扫描来追逐单一百分比。

两次 LOAD 均确认 Foundry active、无 fallback。启动至 health 是同机 wall-clock 观察，包含后台 warmup；约 1 秒的轮询分辨率、缓存热度与仅一次 Custom 启动都限制其解释。35 秒对 43 秒只支持本轮“恢复没有抵消启动优势”的观察，**不是受控冷存储启动加速，也不代表输入表重建自身耗时**。后续若研究启动，应独立测相同缓存条件下的阶段和首请求，不能复用吞吐表当完整启动论证。

[原始摘要](../../experiments/results/h20-2026-11-29-sglang-tp4-pull/performance-summary.json)、[吞吐与序列计数](../../experiments/results/h20-2026-11-29-sglang-tp4-pull/performance-analysis.json)和同目录五个 `arm*-performance.json` 保存完整请求。异步吞吐样例中，并发 1 单序列一致；32 为两种序列 93/3；64 为 3–4 种序列且计数不同。全部请求完成规定长度，但 strict 输出标志为 false，不能拿它替代上节受控功能验收。

独立 16-token、并发 64 profiler 实验中，原生 Custom 与 LOAD 的四 rank **每 rank 均为 129 push、1,935 输入表 pull、258 multicast pull**。[逐 rank 派发与 trace 指纹](../../experiments/results/h20-2026-11-29-sglang-tp4-pull/dispatch-analysis.json)。multicast 来自非图执行路径；归档中的图依赖仍是 push 和表项 pull，不能由整段 trace 声称已经恢复 multicast Graph。

性能及派发共用分配 `c_e5b60e9797874ba8b9e5f34c7c50ce62`，GPU 4/5/6/7，北京时间 17:18:28–17:25:13；四卡清空后自动释放。原始日志/trace 在 h20 与本地 `experiments/runs/tp4-pull-{performance,dispatch}-2026-11-29a`。

### 操作步骤

独立的启动补充实验与准备成本见下一节；复现首次用户请求计时可加 `--smoke --startup-probe --runs 1`。此模式只用 100 ms 间隔访问不触发生成的 `/health`，然后在吞吐客户端 warmup 之前发送一个 16-token 请求。启动时钟在 h20、创建服务进程前开始，记录 health、首 token 和完成；不包含独立 preflight 进程耗时。

使用 `/home/kanascale/ember-baselines/envs/sglang-foundry-push-probe/bin/python` 的绝对路径，设置 `PYTHONPATH=/home/kanascale/ember-baselines/overlays/sglang-tp4-pull:/home/kanascale/Ember`。先查询 scheduler 并取得真实四卡分配。

- SAVE 观察：运行器指定 `--tp4-pull-observe --modes native-custom save --concurrency 1 32 64 --smoke --runs 1`，并提供当前分配、模型、固定提交和新输出目录。该开关明确拒绝 LOAD。
- LOAD 验收：指定 `--tp4-pull-restore --existing-config <上述foundry.toml> --modes native-custom load --controlled-suite tp4-boundary --concurrency 1 32 64 --runs 2`；此前安装 CPU metadata 诊断钩子，结束后恢复。该开关不接受 SAVE，且需要前一观察产生的 archive。
- 严格分析：`analyze_sglang_controlled_suite.py <运行目录> --output <分析JSON>`，失败会返回非零状态。
- 性能测量必须移除诊断钩子/参数；服务器本机计时，传输不在计时边界内。
- 回滚独立副本：安装脚本指定同一个 integration 目录、`--probe-kind tp4-pull --restore`；hash 或当前补丁不匹配时拒绝覆盖。去掉 overlay 的 `PYTHONPATH` 即重新使用原来的 TP2/基线包。

SAVE-only 分配 `c_a6d88575d8e54e50a6eda4ae970dbc0e` 于 17:07:47–17:09:51 使用；受控恢复分配 `c_eee371165d154450b3a435677a00e1fb` 于 17:14:59–17:17:12 使用，均在四卡清空后释放。临时 worker 钩子已恢复原始 SHA256。32 项相关 CPU 检查通过，包括真实归档节点的错误行/地址拒绝、注册调用缺失、旧状态残留与异常后方法恢复。性能完成后又把算法检查收窄为真实归档的精确 BF16 TP4 符号白名单，拒绝非 graph pull 或其他 dtype；四 rank 的完整归档离线重验全部通过。这是拒绝条件的加强，不改变已经验证的节点或 GPU 执行代码。

## 热缓存进程重启与准备代价

另一次六臂顺序为原生 Custom → 未修复 LOAD → 恢复 LOAD → 恢复 LOAD → 未修复 LOAD → 原生 Custom，全部使用相同模型、64 图配置和已存在的本地权重/编译缓存。两种 LOAD 使用各自原 SAVE archive，均无 fallback。系统页缓存未清空；这不是严格控制所有缓存状态的实验，也不是冷存储启动。

| 模式（每种两次独立进程） | health 中位数 / s | 启动至首 token / s | 启动至 16-token 请求完成 / s |
| --- | ---: | ---: | ---: |
| 原生 Custom | 43.528 | 43.592 | 43.701 |
| 未修复 LOAD（Symm） | 33.784 | 33.868 | 33.991 |
| 恢复 LOAD（Custom） | 34.877 | 34.950 | 35.059 |

六个首请求完整输出一致。恢复 LOAD 的首请求完成相对原生约 **1.25×**，比未修复 LOAD 多约 **1.07 s**。每种仅两个进程，无置信区间；原生两次为 43.04/44.37 s，恢复 LOAD 为 34.79/35.33 s。这支持当前配置下稳态通信恢复仍保留进程启动优势，不能外推到其他存储、模型或完全冷缓存。

新增 Host 计时只包围 ready 前已有动作，不增加 GPU 同步。两次 LOAD 的四 rank 中，完整 64 图 JSON/参数核验为 **0.655–0.668 s/rank**；原生输入注册为 **27.6–190.5 ms/rank**，含通信与等待，不能把各 rank 相加为全服务延迟；空表检查约 0.67–0.79 ms，注册后检查约 1.11–1.20 ms。注册处沿用原生同步，检查处原先就有 GPU→CPU 读取。此结果不等于通过消融隔离了 1.07 s 的全部原因，也不表示这些步骤可以简单并行消除。

[六臂分析与 rank 分项](../../experiments/results/h20-2026-11-29-sglang-tp4-pull/startup-analysis.json)、同目录 `startup-{forward,repaired,reverse}-summary.json` 保存命令、首请求与原始时间。运行路径 `experiments/runs/tp4-startup-2026-11-29a`；GPU 4/5/6/7 分配 `c_69c1232aa0324a9686a69cbf454abe8b` 于北京时间 17:30:02 开始，六臂成功后清空并释放。后续不为约 0.66 秒的离线检查新建缓存协议；只有它成为目标场景的主要启动成本时再优化。
