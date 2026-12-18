# graph 63 当前 rank 无完整 capture 准备实验

日期：2026-11-30 至 12-01（北京时间）。状态：有界 GPU 探索中；尚未通过目标 rank VMM/参数包验收。

## 现场进展与方案修正

16:00–16:13 UTC 在已预约或领取的 GPU 0–3 上进行了四次有界启动，分别保留在服务器 `experiments/results/h20-2026-11-30-graph63-current-owner/run-20261130-1600a`、`1604b`、`1607c`、`1612d`。每次启动失败后 runner 停止本任务 server、确认 GPU 进程清空并取消预约/释放 claim。前两次分别由候选 `ModelRunner.__init__` 的函数内 `import os` 作用域冲突和诊断脚本读错 capture 计数器对象造成，均在进入首次 plan 前失败；两处已据源码修正并增加 CPU 检查，不能当成 Framework 可行性证据。

第三次四 rank 都完成静态准备且完整 decode capture 计数为 0，但首次 plan owner 因缺少 FlashInfer workspace 首用零化回执而拒绝。固定 fork 的实际 `build_attention_backends()` 将 `init_new_workspace=False` 硬编码传入，盖过 `ModelRunner` 的 opt-in；已在当前候选的两条主 backend 构造分支传入 `graph63_explicit_workspace`，CPU 函数级测试证明 opt-in True/默认 False 进入后端。

第四次四 rank 都通过显式首次 plan 和 fast-replan、当前 alibi 准备，且进入前 capture 计数为 0。rank0 记录 `first_plan_count=1`、`fast_replan_count=1`、`cursor_before=0`，随后 VMM gate 拒绝，未生成 attention 包。原因是这次普通静态启动未启用 Foundry 持久化模式；合格 Foundry 的 `setup_graph_extension()` 只在 SAVE/LOAD 模式、分布式初始化前保留 VMM region。当前实验 runner 已改为独立 `--cuda-graph-persistence save` 工作区，同时保留静态无完整 capture 开关，以检验能否取得区域及正确 cursor。这是新的唯一主要变量，**尚未得到下一次 GPU 结果**。绝不能在 cursor=0 且 region 未初始化时直接跳到旧布局偏移。

第五次 `1616e` 启用 SAVE 后在首次 plan 前失败：`graph 63 push communicator is missing`，四 rank capture 计数仍为 0，claim `c_e6e1ea368498434b8d8ec5d88c3aca16` 已释放且 GPU 0–3 无进程。检查运行日志发现这次误用了 Foundry 标准 build，它严格 pin `disable_custom_all_reduce=True`/`enable_torch_symm_mem=True`，与 graph 63 的 129 个 push 节点不符。合格 `tp4-direct-template-2026-11-29a/direct-source.json` 指向原实验专属 overlay；其 `pins.py` 在 `EMBER_FOUNDRY_CUSTOM_AR_PROBE=1` 时保留 CustomAllReduceV2，且 `hooks.py`/`libcuda_hook.so`/`ops.so` 的哈希均与原 manifest 一致。下一次只切换到这个同源 overlay 并设置该 opt-in，仍用独立新工作区、无完整 decode capture。若首次 plan 通过，重点观察当前 cursor 是否等于公共布局 `61943578624`；不等则保留诊断并停止映射，不强行跳过。此修正基于原始 manifest 和源码，尚无 GPU 结果。

第六次 `1624f` 使用同源 overlay 后，已写出 rank 0/2/3 的首次 plan 和 alibi 回执，capture 计数 0；rank 1 在其他 rank 抛错后的进程树停止前未写出回执。已观察三个 rank 的 cursor 均为 `61501079552`，比公共布局起点 `61943578624` 早 `442499072` 字节；VMM gate 拒绝，未生成参数包。claim `c_a9fac36f6e464c1786f0356722034e03` 16:24:31 UTC 释放。源码定位到当前静态准备跳过 `DecodeCudaGraphRunner.capture()`，因此也跳过 Foundry `capture_scope` 入口的 `_begin_graph_layout()`；后者做 NCCL/懒 runtime bootstrap、清缓存，并记录公共布局 start。前一次 probe 在这一步之前错误地先执行首次 plan。现已调整为显式调用**同一合格 Foundry 函数**，检查当前布局开始后先映射/保留公共 graph activation span，再执行首次 plan；plan 在 span 之后取得当前资源，不从旧归档取地址。CPU 控制流和语法检查通过。下一次 GPU 的可证伪点是四 rank 的 `cursor_before` 是否精确等于公共 start，以及映射后当前首次 plan/64 包是否成功；任何不符立即拒绝，仍不计模型收益。

第七次 `1628g` **通过当前参数准备阶段**。服务器原始 `summary.json`（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-graph63-current-owner/run-20261130-1628g/summary.json`） 和四个 `rank-0.json`（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-graph63-current-owner/run-20261130-1628g/rank-0.json`） 等 rank 回执已取回。固定 SGLang commit、原 graph 63 同源 Foundry overlay、Qwen3-32B BF16 TP4；四 rank 的 `cursor_before_bootstrap=61478010880`、布局起点 `61943578624`、映射后 `62688067584` 完全一致。每 rank 一次显式首次 plan、一次 fast-replan、当前 alibi 与 64 个 384B attention 包均成功；完整 decode capture 计数前后都是 0，`graph_ready=false`。实验没有追踪目标 rank 归档文件读取，回执明确是 `not_traced`；工作区为新建 SAVE 工作区，不能据此声称已证实所有文件访问。64 层参数包的 SHA 在四 rank 间逐层相同，符合固定 VMM 虚址与布局一致性；它**不能**单独证明各 rank 独立参数来源。Framework owner/plan/KV/workspace 检查与各进程 pid 代次才是当前来源约束。服务器同机启动到 `/health` 89.08s 是诊断启动边界，不是收益测量。claim `c_73fb779be0c84d218be0d92f5c3ea68c` 已释放，作业停止。仍无 native 图节点、受控模型输出或性能收益。

随后新增 **CPU 已验证、GPU 未验证** 的 Runtime 接缝：`CurrentGraph63AttentionPacket` 记住节点 ID 与固定 packer，在 `require_live()` 中重读当前 plan/资源/标量并重新打包核对字节；`CurrentAttentionNode` 由 `CurrentV2SingleGraph` 在当前函数 registry、binary、launch、固定 384B ABI 合同时写入单节点参数 section，`ValidatedCurrentV2Sections` 使用前再次核 packet/字节。17 项相关 CPU 测试通过，其中合成单图验证 packet section、错误 node/ABI 与后改字节拒绝。这只把四 rank 准备产物接到**内存 section 生产器**；真实 FlashInfer JIT 函数 registrar、其余 1031 个节点、native builder 和模型输出仍未接通，不能将 `1628g` 的 GPU 结果归给后加的 Runtime 代码。

## 可证伪假设与边界

在固定 SGLang `b8eab207d843333be3a5a6739678dd59fe47e89a`、合格 Foundry v2 和 Qwen3-32B BF16 TP4 的 batch1 graph63 下，四个 rank 用静态 startup、显式首次 FlashInfer plan、同一公共 VMM 布局和自身当前 KV/workspace/alibi，均可生成 64 个 attention 384B 包；`DecodeCudaGraphRunner.capture()` 调用计数保持 0，不打开目标 rank 完整节点归档。主要变量是 `EMBER_GRAPH63_LIVE_OWNER_PROBE=1` 的显式准备接线，默认 fork 不变。

固定包构造的 64/64 代表 rank 语义字段对照已由此前同次 SAVE 验证；本实验检验目标 rank 当前来源是否能在无完整模型 capture 下取得。每 rank 写 plan/owner/cursor、包 SHA256 和错误，不记录旧绝对地址作为输入。GPU 模型正确性标准是静态启动至少可完成一个受控输出并与相同版本固定参考一致；当前第一阶段只做到准备，则明确标记“准备已验证、模型未验收”，不宣称图可执行。无性能比较；启动边界仅使用服务器单调时钟记录，不从 SSE 间隔推性能。

## 版本、隔离和停止条件

服务器已有正式 fork 大量行尾 dirty；保留原文件。实验专用工作树位于 `/home/kanascale/Ember/experiments/runs/sglang-graph63-current-20261130`，从固定 commit 创建，仅应用[候选补丁](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/overlays/graph63-current-owner/candidate.patch)与 opt-in startup probe。固定 host packer SHA256 `ec4d822195aa54edeeed5794d81db10816ce4b98b605c0c3ba7f663a48cb6742`。布局、offset、源码和合格 Foundry `.so` 的哈希由脚本落盘；任何不符在 GPU 执行前拒绝。服务器 `Ember` 新增的本任务模块不覆盖既有文件。

先用 gpu-scheduler 查询并领取四 GPU，运行单次有界启动，失败/完成时停止本任务 server、确认进程清空并释放 claim。首次 plan、VMM cursor、alibi/JIT、64 包或任一 rank 出错均保留日志并停止当前路径；只有出现可指向具体源码的新信息才改动后再试。若静态准备的当前 cursor 与公共布局 start 不符，不猜测地址或从目标 rank 旧归档取值，先核 allocator 时序。
