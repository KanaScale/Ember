# graph 63 缺口节点：调用采集与当前来源配方

日期：2026-11-30。状态：**CPU 实现并验证；现场调用映射未采集，GPU/模型未验证**。

## 有界目标与证据

目标是把旧 trace 未覆盖的 390 个节点逐个关联到代表 rank 的实际 Framework 调用，并为目标 rank 的参数生产指定当前资源责任。唯一研究对象是 Qwen3-32B BF16 TP4 batch1 graph 63；旧代表图和 705 节点 trace 只充当身份/ABI 形状 oracle，不提供目标 rank 参数。

已实现：

- [`graph63_missing_calls.py`](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/graph63_missing_calls.py) 从旧图与旧 trace 严格枚举 390 个缺口节点，逐节点记录家族、所需当前 Framework 来源及 ABI 槽尺寸；129 个 push 的 80B 槽指定现有 `PushGroupReady.current_packed(rank, sequence, call_id)`。旧图中的家族序号只是对照线索，真实 `sequence/call_id` 必须由当前 Framework 配方确认。其余槽明示需要合格 binary 的 ABI decoder，不能把旧 8B 值猜成指针。
- [`trace_graph63_missing_calls.py`](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/trace_graph63_missing_calls.py) 在代表 rank 0 的 index 63 完整 SAVE 中，以图节点 handle 的前后差采集 RMSNorm、FlashInfer attention、push、embedding、all-gather、softcap 的实际调用作用域、张量形状/地址诊断、层号等。`foundry_tp4_pull_probe.py` 的 opt-in scope 和 `run_gemm_call_export.py --missing-graph63` 已接线；默认执行不变。采集文件明确标记 `full_capture_used`，不用于非代表 rank 绑定。
- [`build_graph63_missing_recipes.py`](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/build_graph63_missing_recipes.py) 对新 SAVE 的 1095 节点、完整边/PDL、函数/launch/ABI 静态字段与旧图逐项核对后，才把 live scope 转成 `node_id → call_id`。缺节点、重叠归属、scope 错配、结构漂移直接拒绝。
- 离线来源矩阵（本地材料，未纳入 Git：`experiments/results/local-2026-11-30-graph63-semantic-recipe/missing-source-intent.json`） 已生成 390 行、原始文件 SHA256 和每槽来源意图；`call_id=null`，状态为 `offline_source_intent_only`，不宣称已做现场语义映射或目标 rank 当前绑定。

`python -m unittest tests.test_graph63_missing_calls -q`：4 项通过，覆盖旧图精确分母、push 槽、缺失/重复调用、错误作用域、新图结构变化拒绝。`py_compile` 与 `git diff --check` 通过。测试使用真实旧 oracle 和合成 live trace，只证明 CPU 拒绝逻辑。

## 后续现场实验门槛

可证伪假设：在固定合格 Foundry v2、固定 SGLang fork 和相同 graph 63 配置下，代表 rank 0 的新增作用域 trace 能唯一覆盖上述 389 个 kernel 节点，另 1 个 EventRecord 由图作用域持有；模型受控输出与无 trace 基线一致。主要变量是 `EMBER_TRACE_GRAPH63_MISSING=1`。采集不计性能收益，不在目标 rank 路径运行。版本、patch、binary SHA、图及 trace 文件哈希、受控输出和完整失败日志必须落盘。任一图结构/函数/ABI 不同、覆盖缺失、输出变化即拒绝该次映射；同一假设两次失败且无新信息后停止，改为更靠近内核调用点的 Framework 显式事件。

2026-11-30 20:42 北京时间通过 h20 的 `scheduler status` 查询：`available_gpu_ids=[]`，8 张卡均有其他任务进程；本任务无 allocation。20:47 查询到最早连续 1 小时四卡窗口为 2026-11-30 23:00–2026-12-01 00:00 北京时间、GPU 4–7。**未预约、未上传候选、未运行 GPU**；当前会话无法保证届时持续运行和清理，因此没有占用未来窗口。待实际可运行时先核固定 fork/overlay 与合格 v2 身份，再申请 4 卡并执行有界实验，结束即释放。

## 剩余限制与复评

现场 `node_id → call_id` 尚未验证；大部分 ABI 槽虽然有当前来源责任，尚无逐字段 decoder、真实当前 tensor/plan/workspace/函数/event owner 与 native builder。attention 384B 参数包尤其不能由外层张量地址直接推导。离线家族分类不是完整调用语义。若现场作用域无法唯一覆盖全部节点，应调整采集边界，不用节点顺序或旧参数填洞。

这两项工作只消除信息缺口，不单独证明跨 rank 模板值得继续投入。完成 live 映射后应估算逐节点 provider/native 成本；若预期成本超过能恢复的模型收益，应转向更小的 Framework/Runtime 优化切片。

## 2026-11-30 后续实现与单次现场采集方案

固定 fork 源码复核发现 graph 63 是 decode：FlashInfer 调用挂点改为 `FlashInferAttnBackend.forward_decode`；softcap 从固定版 `LogitsProcessor.forward` 作用域记录。原先 `forward_extend` 和模块顶层 softcap 名称无法覆盖本图，旧候选从未 GPU 验证。新增独立 `run_graph63_missing_trace.py` 与 opt-in `sitecustomize.py`，在服务器现有 probe 文件不被覆盖的情况下进入代表 rank SAVE；同一执行也保留原 GEMM trace。脚本限定四个已领取 GPU、固定 Qwen3-32B BF16 TP4、只跑一次 graph 63 SAVE、限定 480 秒单 arm，检查受控输出与固定参考并在结束时还原诊断 hook、等待 GPU 空闲、释放 claim。诊断采集的请求时间不作性能数据。

现场可证伪条件仍是：新图 1095 节点与旧图静态字段和 DAG/PDL 精确一致；新增作用域覆盖 389 个缺口 kernel，event 由图作用域持有，和旧 705 个 GEMM 节点不混淆；受控 token 与形状等于合格参考。主要变量仅 opt-in 调用采集。执行前记录调度器 claim、服务器 repo/fork/Foundry 来源、脚本哈希和当前 dirty 状态；执行后保留原始日志、trace、summary、释放回执。若现场结构或输出变化，保留失败并停止使用该映射；同一假设连续两次无新信息失败即停。

13:56 UTC 已通过调度器为本任务预约 **GPU 4–7、2026-11-30 15:00–16:00 UTC**，ID `r_051fae6a761a48bfbd88ba8e79b0ec91`。这只是未来窗口，当前没有运行 GPU 作业；脚本现支持 reservation ID，结束/失败后取消预约。服务器 probe 与固定 fork 仍保持原 dirty 状态。三个新文件曾逐字节核哈希；runner 后续为 reservation 增补了一次本地改动，须再次上传并核对后才可运行。

14:12 UTC 复核：服务器 Ember HEAD `5d244af84a7161af69cad218601badfcf7c2cc32`，固定 fork HEAD `b8eab207d843333be3a5a6739678dd59fe47e89a`；最终 runner/trace/sitecustomize SHA256 依次为 `8258c2c8d59354a7e315b2e801387e7e1efca71357f0f11b217e779d7a96e60f`、`7fe908b30204c93ae434d1d24379819f7b92744d52d8bc5c4a399898c3e04161`、`c972dfc905e35b03b3952591ac5bf4b60fa3e35e64d3ca2e0b0409a70f5f11a6`，与本地字节相同。服务器 bash/Python 语法检查通过；延时启动器 PID `4047373` 处于睡眠，日志 0 字节。原 probe、fork dirty 文件未覆盖。若启动时来源 preflight 或现场监控拒绝，本轮不视为 GPU 验证。

## 2026-11-30 现场结果与修正

15:00 UTC 预约窗口首次 SAVE 正常结束、受控输出与参考一致、GPU 4–7 已释放；首次原始结果（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-graph63-missing-live`）有 196 个作用域与 1095 节点，静态图结构/函数/ABI 校验通过，但严格合并只归属了 260 个缺口 kernel；129 个 RMSNorm/fused RMSNorm 均未进入 `forward_cuda` 挂点，event 由图作用域持有。此结果**不是**390 行映射成功。固定 SGLang 的 `BaseFusedOp.forward` 在模型首次调用后缓存绑定的 `_forward_method`，捕获期替换类上的 `forward_cuda` 因而不会触达已缓存实例。新信息使第二次实验有明确不同的挂点假设。

将挂点改为 `RMSNorm.forward`，本地/服务器源码 SHA256 均为 `be21d8baf73472e5ff39a56a1c2e00cec128c136cb373342dbedc8be43243e5e`；再次核对所有六个 hook 可导入、`tp_worker.py` 已恢复原哈希，15:05:56 UTC 领取 GPU 4–7 claim `c_4d8b0ef77f7c411187e26e893f190dea`，只做一次相同配置的代表 rank SAVE。15:07:21 UTC 作业完成并释放，`scheduler status` 显示 claim released、四卡无进程。受控输出与固定参考一致。[第二次原始 trace/图/释放回执](../../experiments/results/h20-2026-11-30-graph63-norm-forward)已取回；trace SHA256 `930506fac56c10e5ba984959a48614643c39b0ca944a7a017cb1c20eec4c65f5`，新图 JSON SHA256 `f6827d14ed544f040f928c1edb6d2032b7457b7a24b85b5bc4890b26195b8308`。

严格 `build_graph63_missing_recipes.py` 在新旧图 1095 节点、完整依赖/PDL、函数及 launch 静态字段、ABI 槽形状一致后，生成[390 行现场语义配方](../../experiments/results/h20-2026-11-30-graph63-norm-forward/semantic-recipes.json)，SHA256 `f03330f321d1cdf77b828da838099be0e57a5e8ab2e6d4ffcc46a762fec676e3`。分布：push 129、norm 129、attention 64、merge 64、embedding/all-gather/softcap 各 1、event 1；有 129 norm、64 attention、129 push 等相应作用域，所有缺口节点唯一归属。**已验证的是代表 rank 的调用到节点关系；非代表 rank 当前参数、无完整 capture 重建与模型收益仍未验证。**

## Attention 当前 plan/包同次对照计划

下一有界实验只扩展代表 rank 的 attention 作用域元数据，记录已由固定 wrapper 持有的当前 `_plan_info`、KV cache、q/output、integer/float workspace、indptr/index 缓冲和缓存的 alibi 张量地址，以及 FA2/NHD specialization 与标量。**主要变量**是元数据采集；模型、Foundry v2、固定 fork、batch1 graph63、受控输出保持不变。目标是在同次 SAVE 中将这些当前值送入 host-only 384B packer，逐字节比较新图 attention 节点；旧归档不参与参数生成。正确性要求模型输出与合格参考一致、新旧图结构仍通过严格合并、64 个包完全匹配；若任一字段不一致，保留原始 trace、差异 offset、来源 hash，停止认定该包可用于目标 rank，不以旧包补洞。单次 SAVE 上限 480 秒，GPU 预约/claim、脚本结束清理与释放照旧。该实验只验证代表 rank 参数生成，不宣称目标 rank 无 capture 或收益。

15:20:44 UTC 首次丰富快照在第一个 attention 调用的新增门禁失败：采集器只接受 `list/tuple` 计划，而固定 FlashInfer `PrefillPlanInfo::ToVector` 源码明确为 15 个整数，Python FFI 返回的容器不满足此额外类型假设。服务器日志保留在 `experiments/runs/graph63-attention-packet-2026-11-30/save/arm0-save/server.log`；SGLang worker 随后退出，runner 恢复诊断补丁，15:21:51 UTC claim `c_917fa2501e1e4512a428e323ba592206` 已释放。**未获得新的参数包比较或模型正确性结果。** 改为逐项 `int()` 转换可迭代计划，并保留精确 15 项门禁；这是依据失败与固定源码的单一修正，下一次若仍无法取得计划值即停止该采集方式。

修正后在 GPU 4–7 claim `c_4ceb7d3f750e45568f50db1f84312b6a` 完成一次 SAVE，受控输出与参考一致；claim 已释放，四卡为空。[本地原始结果](../../experiments/results/h20-2026-11-30-graph63-attention-packet)含当前 plan/张量地址诊断、新图和64 个参数包对照（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-graph63-attention-packet/packet-compare.json`），对照 SHA256 `9e1311b5b4f817efc1b75f5e2c290298373bb7f138ebd2ba2b0aa2b81ed7aa0a`。严格结构/调用合并再次通过 390/390。固定 FlashInfer `_unpack_paged_kv_cache` 将 3D `[pages, heads, dim]` 在 page-size-one 路径扩成 4D `[pages, 1, heads, dim]`；按源码重建该 stride 后，C++ packer 的**所有语义字段在 64/64 个 attention 节点匹配**。原始 384B 中每个节点仅 156、157、381 三个字节不同，分别位于 `uint_fastdiv` 后至下个指针前、末尾 `partition_kv` bool 后的 C++ 填充区；原算子使用未清零的局部结构体，host packer 清零初始化。因此 byte-exact 是 0/64，不能写成逐字节一致，也不能从旧参数包补填充区。该结果仅证明代表 rank 的当前 plan/资源可构造匹配的调用语义，**目标 rank 真实 owner、无 capture 图构建和模型收益仍未证明**。
