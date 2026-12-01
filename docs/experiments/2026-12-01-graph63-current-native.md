# graph 63 当前函数注册与全图生产

日期：2026-12-01。状态：固定 graph 63 的 TP4 原生全图构建、单次 replay 与同 rank eager 输出对照已通过；启动和稳态净收益未验证。

## 固定范围与原始事实

- 对象是 Qwen3-32B BF16 TP4 的 batch 1 graph 63，1,095 节点、1,094 边、834 条 PDL。公共结构只从代表 rank 图提取；非代表 rank 不读自己的完整节点归档、不做完整模型 capture。
- 固定 SGLang `b8eab207d843333be3a5a6739678dd59fe47e89a`。上次四 rank 参数准备成功的 Foundry overlay `ops.so` SHA256 为 `dc8cf51b53e1f09ee670c7cc5957ed58d3cd3eb7bebb9acc6706cbc3a3addcbc`；其 v2 header SHA256 为 `ce44b14b66d9d12d44be5d3c7aa9f96a083ef856a92aa717405f86450a65c341`。CPU section 生产器原默认校验另一合格 build 的 `ops.so` SHA256 `49df293aad18ba68e16fc9094babf0e8b221e8e38b76f43d8d335cdda0443310`。不能因 header 相同而混称运行时相同。新 native 代码只进隔离源码/构建；原 overlay 和服务器工作区不覆盖。
- 已验证准备：四 rank 在 decode capture 计数 0 时各有 64 个当前 attention 包和已映射 activation 区。390 个补充节点已有代表 rank `node_id → call_id`，不是目标 rank 的参数。当前内存 section 接口对 attention 分支仅 CPU 验证；其余 1,030 kernel 加事件尚未形成完整当前 provider。

## 有界推进与验收

1. **当前函数**：从本进程已加载的当前 JIT/CUDA module 取得二进制身份、符号、CUfunction/CUkernel、context/device 与强 owner；对全部 graph 63 kernel 的当前 variant 做预检。不可从目标 rank 完整归档加载模块，也不能调用缺项会 `abort()` 的旧 hash 查询。若有缺符号，先定位 Framework 正常编译/首次使用入口；不得回退旧 hash。
2. **完整参数**：按 node ID 和固定 ABI 覆盖 1,094 个 kernel、事件、generator、output 和 allocator。固定公共结构可作为形状/边/launch oracle，实际指针、函数和动态标量全部来自当前 rank；任一缺项阻止发布。先 CPU 严格 section/函数覆盖，再 native 单图实例化。
3. **模型正确性**：GPU 运行前写同源构建身份、唯一主要变量、预期输出、文件访问和 capture 计数。先单图受控 replay，再四 rank SGLang 受控输出与固定参考一致；至少一个非代表 rank 不做完整 capture 且不读自己完整节点归档。只在正确性后测并行墙钟启动和稳态性能。失败保留原始证据并释放 claim。

停止条件：同一函数/参数来源假设两次失败且没有新证据，或需以目标 rank 旧完整参数补缺时，停止该接缝并回到 Framework 显式 lowering。只完成函数注册或某类参数，不称为全图生产。

## 当前函数/算子 lowering 的隔离实验

可证伪假设 H1：固定静态准备完成后，当前 rank 的 513 个代表语义算子调用可在**不执行完整模型 forward/capture**、不读取目标 rank 节点归档的条件下，生成恰好 705 个当前节点参数和函数；Foundry hook 可按这些函数的当前 module/library handle 导出同源 binary bytes/CRC64。唯一主要变量是加入算子级当前 lowering 与当前二进制导出；VMM、首次 attention plan、64 个 384B 包沿用上次合格静态准备。该实验不执行新 CUDA Graph，也不声称模型正确或收益。

运行前固定身份：隔离 Foundry 源复制自 `foundry-direct-template-20261129`，原 `hook.cpp`/`hook.h` SHA256 分别为 `29300c4c…` / `afc3990a…`，新 `libcuda_hook.so`=`605f2a0cac65a3c43370e3dc8930f8a8be2a45c03c2ea4e56700a7f57d48270c`，新 `ops.so`=`8959aa20e1055de41ff1ec9e2a2bfb7d694525054374b50542b65cf98fae5aac`；SGLang worktree 仍要求 `b8eab207d843333be3a5a6739678dd59fe47e89a`，原 overlay 的 pins/hooks 与新 so 各自核 hash。输出必须保存每 rank `packets=64`、`operator_lowering.nodes=705`、当前 binary/symbol 数、decode capture 计数 0、作业退出及 scheduler 释放回执。任一 rank 失败则没有全图产物，保留失败日志；同一原因第二次失败且无新证据停止 H1。此处不测 TTFT/TPOT，模型输出验收要等 1,095 节点当前 provider 与可执行图均完成。

## 12 月 1 日实现与原始验收

上述 H1 是当日早期切片的身份记录，后续 native 全图实验使用了**另一组**隔离构建，不能混同。最终固定身份：SGLang `b8eab207d843333be3a5a6739678dd59fe47e89a`，Qwen3-32B BF16 TP4，batch 1 graph 63，代表结构文件 SHA256 `24faad855e88b3e85188fcf7e232a05704f156c034b2a0a14d167342110d08ef`；隔离 `libcuda_hook.so`=`5e7af2e883c4ba936debce07c6fbd8383f4c98d710a320e24ac0fde917272c00`，`ops.so`=`f0f25954c50ad3588d2f765b80c815a50739df3734fedaa6dea0e95ebae2760f`，GEMM 资源适配器=`7f5f3c71f49837a20dc63388b346216f927c7e05b5964cfe5d00749a515a0775`。runner 对实际文件逐一核 SHA；服务器隔离目录 `/home/kanascale/Ember/experiments/runs/graph63-current-native-20261201`，未覆盖原工作树或合格基线。

Framework 显式准备当前 VMM activation、首次 FlashInfer plan、KV/workspace/alibi、64 个 attention 参数包和静态输入；当前调用 lowering 取得 705 个算子、129 个 norm、128 个 attention、3 个 tail 的函数与参数，共注册 965 个当前函数句柄。129 个 push 从当前 communicator、peer/workspace 和当前配方生成，由四进程 CPU group 对公共配方/代次做一次预检；当前 rank 自己持有并复查 pack。单图 producer 将其与当前 output/event/allocator 合成 1,095 节点、1,094 个 kernel 的 v2 sections；native 入口从当前 binary/function 表构建并 replay。公共图只提供结构、launch 属性和事件位置，未作为目标 rank 参数来源。为使 hook 不依赖未链接的 CUDA Driver 符号，当前函数查询改为动态解析；函数表 lease 的全图校验从逐函数重复执行改为进入和退出 native build 各一次完整检查。前者修复 undefined symbol，后者消除重复扫描导致的超时。

成功原始结果在服务器 `results/run-20261201-0552o/`，本地复制的 [summary.json](../../experiments/results/h20-2026-12-01-graph63-current-native/summary.json) 、[rank 回执目录](../../experiments/results/h20-2026-12-01-graph63-current-native/)及 [server.log](../../experiments/results/h20-2026-12-01-graph63-current-native/server.log)可复核。四个 rank 均为 `validated-current-full-graph-output`：每 rank 64 个 attention 包、965 个当前 handle、完整 sections、native build 与单次 replay；四份 sections 结构 SHA256 均为 `f34456455c7710dfa16556abefc6541b42f70ab2e066556cf6aacd231ec782e8`。与各自随后执行的 eager 全模型 logits `[1,151936]` 对照，四 rank 都 finite、argmax 334、最大和平均绝对误差 0，`atol=0.05, rtol=0.005` 通过；完整 decode capture 计数均为 0。输入固定为 token 1、位置 0、request 0、序列长 1、KV index 0。先 replay、后 eager；对照复用了同一模型/静态 KV，replay 前也未将 logits 输出槽设为哨兵值，因此只证明这个固定输入的受控一致性，尚未覆盖独立 KV 重置、多 token、请求批次或输出确实由本次 replay 改写的哨兵验证。`startup_seconds=125.07` 包含整个服务启动及诊断构建，没有相同边界的基线，不代表启动收益。

文件访问边界：代码中代表图读取只有显式 `EMBER_GRAPH63_REPRESENTATIVE_GRAPH` 路径；本次输出目录 `archive/` 的 [文件清单](../../experiments/results/h20-2026-12-01-graph63-current-native/archive-inventory.txt)只有根及四个 rank 的 `warmup_state.json`，没有目标 rank 完整节点归档，完整模型 capture 计数为 0。回执仍将 `target_rank_archive_read` 记为 `not_traced`，因此**没有系统调用级的“从未读取”证明**。该实现是无请求的 disposable worker 诊断入口；当前 `DistributedPushReady` 只跨进程交换配方/代次声明，不是正常 serving 的完整 mutation lock 或跨 stream drain 合同。

GPU 4–7 claim `c_c63fb76545ab41d19b887649d2e82712` 的回执为 `released`，运行结束并等四卡进程清空；未使用的 GPU 0–3 预约 `r_4d61e235f5f642298dba7223da34574e` 已取消。早期尝试分别暴露 attention 包 `node_id` 缺口、CUDA Driver 符号未解析、embedding/all-gather/softcap tail 缺函数、softcap 输出错归 activation VMM，以及逐函数重复 owner 校验超时；每项依据新错误修复后才继续，失败 claim 均释放。`run-20261201-0547n` 已证明四 rank native build，但未 replay；不能把其结果当作输出验收。

## 下一门槛

此处已打通固定图的当前函数注册、全图生产和受控模型输出。下一步应先在同一固定版本做独立 KV 重置/多输入正确性、目标 rank 文件读取跟踪和正常 serving owner/通信生命周期接入，再测同机并行墙钟启动与稳态模型性能，对照同配置 SAVE/LOAD；若成本没有实际模型收益，调整路径。当前结果不能外推到 64 种形状或 graph 25 pull。

