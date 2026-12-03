# 多图代表 rank 调用采集与当前参数来源

日期：2026-12-01。阶段：实验方案；任何以下目标均尚未构成多图重建。

## 可证伪实验

固定 h20 的 Qwen3-32B BF16、TP4、SGLang `b8eab207d843333be3a5a6739678dd59fe47e89a` 与合格 Foundry v2，使用现有完整 64 图 SAVE 路径。唯一主要变量是代表 rank 0 的 opt-in 调用范围采集从 graph 63 扩到 graph 62/56/25/0（batch 2/8/39/64）。非代表 rank 不装采集器。采集只提供调用与节点归属、shape、来源线索；不把代表或目标归档参数放入当前 rank 重建。

正确性门槛：四 rank 固定受控模型输出与既有同版本参考一致；四张目标图均得到完整 node-handle trace，节点数、节点类型和通信符号与已保存的同配置 64 图归档一致。任一失败保留原始日志，禁止称为语义映射完成。一次 SAVE 限 480 秒；当前 claim 仅覆盖本小时，若启动前剩余时间不足 10 分钟就不运行。实验结束或失败清理本任务进程、恢复临时脚本并释放 claim。

本次计时只记录服务器单调时钟的采集墙钟供诊断，不比较启动或稳态性能。待有当前 rank 的各图 provider/native build 和模型输出后，才与同通信 64 图完整 capture 比较并行启动与稳态；不得把 Graph 63 的单图启动数字当全图结论。

## 已完成的 CPU 工作

代表 rank 64 图结构清点（本地材料，未纳入 Git：`experiments/results/h20-2026-12-01-graph63-sharedpath-64/all-bucket-families.json`）由 CPU-only `audit_all_bucket_families.py` 对同通信 SAVE 的 64 个 v2 文件解析并与其 JSON 标签对照，只输出结构哈希、节点类别、符号和序列差异，不输出捕获地址或参数。batch 2 新增 64 个 direct-copy kernel；batch 8 另有 64 个 memset 和不同的 GEMM 变体；batch 39 与 64 各有 129 个 two-shot pull，batch 1–38 各有 129 个 one-shot push。64 图结构哈希各异。此清点只证明代表 rank 的存档结构，不证明目标 rank 当前参数。

`CurrentV2SingleGraph` 已增加显式当前存储、几何与 owner 的 memset provider，并在 CPU round-trip 与失效负例中通过。`CurrentV2GraphSet` 要求同一 rank 的多图共用已物化 catalog/registry，并一次性检查图集合完整性。这是生产入口契约，不等于 64 张真实图已经生产。代表 SAVE 的 opt-in 采集器已能选择图索引；现场结果与限制见下节。

## 现场结果与边界

19:48 北京时间 GPU 0–3 claim `c_1be53ebd0da54ea28c60bbb614a687e8` 的首次启动在 source preflight 前因隔离目录 `experiments` 包遮蔽主仓库而失败；未进入模型，runner 释放 claim。改为先放主仓库、再放隔离脚本目录的 Python 搜索路径，CPU import 检查通过。这个修正有明确新信息，不计作模型实验失败。

19:50 第二次 claim `c_bdd002168bd54cb8a382939e56c91b08` 完成代表 rank 0 的 index 62/56/25/0 调用采集；原始摘要（本地材料，未纳入 Git：`experiments/results/h20-2026-12-01-all-graph-call-trace/trace-summary.json`）显示受控 6 case、308 请求、18,100 token、26 次 EOS 与固定参考一致；claim 回执（本地材料，未纳入 Git：`experiments/results/h20-2026-12-01-all-graph-call-trace/lease-release.json`）及其后调度器检查确认释放、GPU 0–3 无本任务进程。四图 v2、JSON 与现场 trace（本地材料，未纳入 Git：`experiments/results/h20-2026-12-01-all-graph-call-trace/selected-rank0-evidence.tar.gz`）保存在本地；四图的结构哈希分别与此前同通信 64 图归档匹配。

这次 GEMM trace 没打开已有的 `EMBER_TRACE_SGLANG_CALLS` 与 `EMBER_TRACE_COPY_CALLS`。严格覆盖清点（本地材料，未纳入 Git：`experiments/results/h20-2026-12-01-all-graph-call-trace/trace-coverage.json`）表明每图仍有 192 个 SGLang QK norm/RoPE/activation 节点和 1 个图事件未被调用采集器观察；事件可由图作用域提供，但 192 个算子的现场调用不能用序号猜测。其余高层 attention 作用域还包住 KV store 与 direct-copy，不能把它的所有节点误认成 attention kernel。batch 64 同一作用域包含 3 个额外的 arange/fill/pow kernel，当前来源仍需分辨。因此严格 `build_selected_graph_node_map` 对本批证据拒绝，**尚无四图完整语义映射**。

19:55 为补这两类调用而调整开关后，claim `c_5b65338f2e8e439d93fe8aac995ac670` 在模型启动前被现有 runner 的“剩余窗口至少 340 秒”门禁拒绝；停止日志（本地材料，未纳入 Git：`experiments/results/h20-2026-12-01-all-graph-call-trace/retry-launch.log`）和释放回执（本地材料，未纳入 Git：`experiments/results/h20-2026-12-01-all-graph-call-trace/retry-lease-release.json`）已保存。两次设置失败没有新增 GPU 模型正确性证据，也没有留下进程或 claim。调度器当时查询到最早的下一段连续四卡时间为 2026-12-02 10:00–12:00 北京时间；仅查询，尚未预约。

另用已保存的同通信完整 SAVE 做四 rank CPU 审计：batch 8 的 64 个 memset 均写入同一个当前图 VMM 相对偏移，几何为 `elementSize=1,width=4,height=1,pitch=0,value=0`；四 rank 的结构、布局哈希和相对偏移一致。只保留相对偏移的[审计回执](../../experiments/results/h20-2026-12-01-all-graph-call-trace/graph8-memset-layout.json)已经接入 `prepare_graph8_memsets()`，由当前 rank arena 解析地址；46 项相关 CPU 测试通过。**这仍未证明 batch 8 的 native 图或模型输出。**

## 继续条件

### 2026-12-01 20:27 北京时间补采集计划

本轮仍使用固定 Qwen3-32B/TP4/同一 Foundry 和 SGLang 版本、同一完整 64 图 SAVE，仅给代表 rank 0 的 index 62/56/25/0 额外启用现有 `EMBER_TRACE_SGLANG_CALLS` 与 `EMBER_TRACE_COPY_CALLS`。可证伪假设：补充现场调用后，严格映射器能够给这四图的每个算子节点确定来源，事件节点由图语义处理；若仍有未归属节点，记录种类与数量并停止该假设。模型输出须与同版本受控参考完全一致，四图结构哈希须与上次同通信 SAVE 一致。计时仅取服务器保存的模型运行范围，不作为性能比较。服务器暂存 runner、采集器与 overlay 哈希分别为 `c54968d6`、`a9b511e9`、`cfe7b517`，与本地对应文件相同。使用调度器分配的 GPU 4–7；运行与清理后核对 release 回执及进程。

### 2026-12-01 20:51 北京时间 batch 2 算子当前参数实验计划

可证伪假设：固定合格 SGLang fork/Foundry binary、已验证公共 VMM 布局与 batch 2 的代表结构/调用配方后，四个 rank 各自从当前模型权重和当前图 VMM 生成 769 个算子节点参数及当前函数，且完整模型 capture 计数为零。唯一主要变量是将已通过 graph 63 的算子级 lowering 应用于 batch 2 的 577 次调用；不构建或 replay 全模型图。正确性门槛是四 rank 各有 769 个当前参数和 769 个当前函数，结构哈希与代表图一致，目标 rank 不读自身完整归档；这些结果不构成模型输出验收。计时范围只包括服务器服务启动与该诊断，不做性能对照。若当前调用数、几何、ABI 或 owner 不一致，保留失败节点和日志后停止本次假设。实验脚本使用独立隔离目录 `graph62-current-operator-20261201-2044`，claim `c_5c5b32851bf545e79d94f761b2c01d9f` GPU 4–7，完成或失败均停服务、等待 GPU 清空并释放 claim。

## 20:27 补采集结果与 20:51 后续停止点

补采集 claim `c_627ea0cd68984094881e4f0731ec546c` 于 20:29 释放，调度器确认 GPU 4–7 无本任务进程。原始摘要与释放回执（本地材料，未纳入 Git：`experiments/results/h20-2026-12-01-all-graph-call-trace-complete`）显示同版本四 rank 受控 6 case、308 请求、18,100 token、26 EOS 与固定参考完全一致；代表 rank 0 四图结构哈希与旧同通信 64 图基线匹配。**这次仍是代表 rank 完整 SAVE，不是目标 rank 独立重建。**

严格覆盖清点（本地材料，未纳入 Git：`experiments/results/h20-2026-12-01-all-graph-call-trace-complete/trace-coverage.json`）中，batch 2/8/39/64 的 1,159/1,223/1,095/1,098 个节点各仅有 1 个图事件未被调用作用域观察；事件由图 owner 提供。逐节点映射（本地材料，未纳入 Git：`experiments/results/h20-2026-12-01-all-graph-call-trace-complete/node-map-62.json`）现对四图均闭合。batch 2、8 的 64 个新增 `copy_` 调用分别归属 64 个 kernel、64 个 memset；batch 39/64 的 129 个通信节点属于 pull。batch 64 的首层 attention 作用域额外含 3 个 `arange/fill/pow` 初始化节点，映射器把它们单列为 `attention_setup_*`，不能用现有 attention 执行包直接替代。

batch 2/8 的无地址补充语义配方（本地材料，未纳入 Git：`experiments/results/h20-2026-12-01-all-graph-call-trace-complete/semantic-recipe-62.json`）各有 390 个非算子来源节点。batch 2 的 577 次当前算子调用覆盖 769 节点，1,474 个图内 tensor 视图均通过已固定共享 VMM `live_ranges` 的 CPU 范围检查；本次新 SAVE 的 rank 0/1 `region_layout.json` SHA256 同为 `4643f570…`，与现有合格物化布局相同。batch 2/8 的 all-gather ABI 为 `(8,8,8,4,4,8,8)`，比 graph 63 多一个 int32 槽；当前只记录来源与槽位，真实函数/参数生成仍待 GPU 验证。

为验证 batch 2 的 769 个当前参数，已扩展算子 lowering 的图索引和期望节点数，隔离暂存到服务器 `experiments/runs/graph62-current-operator-20261201-2044/`，其源/配方哈希及 CPU 导入通过。第一次 claim `c_5c5b32851bf545e79d94f761b2c01d9f` 的 runner 把旧 fork 哈希误作当前源身份，**在模型启动前**被门禁拒绝并自动释放；随后核得当前 `model_runner.py` SHA256 为 `bcfa5d06…`，与合格 Graph 63 runner 一致并已改正。第二次 claim `c_993be863e1c64050aa12b73fa2e535a7` 的 SSH 提交在作业启动前断开；检查未发现 runner 进程、启动日志或摘要，剩余窗口低于 runner 的 340 秒门槛，已手工释放。12:55 UTC 调度器显示本任务无活跃分配、GPU 4–7 无进程；查询到下一段连续四卡窗口为 **2026-12-02 13:00–14:00 北京时间，GPU 0–3**，仅查询未预约。因此四 rank 769 节点生成、batch 2 native 图和模型输出仍**未验证**。下次先复核源哈希/调度窗口，再运行已暂存的 operator-only probe；通过后补 shape 专属 attention、tail、output 和完整 native 图。

下一四卡窗口仅补采样 index 62/56/25/0 的 SGLang/copy 调用，先验证严格全节点来源，再做 batch 2 的当前参数与原生单图输出。batch 8 需要把上述 memset provider 放入真实 rank catalog；batch 39/64 还需 pull 的当前 peer table 注册、104B 参数包、整组 Ready 和回放验收。完成边界图后，64 图需共享 rank 级准备并逐图生成 shape 专属参数；最终用相同通信与 64 图覆盖比较并行启动墙钟和实际模型吞吐。当前仅有 CPU 契约与代表 rank 证据，不能宣称三阶段已完成。
