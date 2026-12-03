# Batch 2 当前 FlashInfer plan 现场探针

日期：2026-12-02。状态：固定配置四 rank Graph 62 当前完整 native 图及模型输出通过；性能收益待测。

## 14:02 Graph 62 全图结果

在 scheduler GPU 4–7 claim `c_529dcabbbd2f47e1bf608c7d0dd54254` 的隔离 TP4 worker，原始摘要（本地材料，未纳入 Git：`experiments/results/h20-2026-12-02-graph62-current-full/run-20261202-1401/summary.json`）及四 rank 回执、服务器日志已取回。四 rank 各自生产 1,159 节点、1,158 当前函数的 native Graph 62，完成 NaN 输出哨兵和一次 replay；`[2,151936]` logits 全 finite，与本 rank 随后 eager 全模型输出的最大/平均绝对误差均为 **0**，完整 decode capture 计数均为 **0**。目标 rank 未读取自身完整节点归档的说法基于实验入口只提供代表 rank Graph 62 文件，尚无 syscall 级追踪。服务器启动至健康就绪墙钟 98.045 秒，包含算子局部捕获、JIT 和当前图生产，未与同边界完整 capture 比较，不能记为性能收益。runner 已停止服务、确认四卡无进程、释放 claim；14:02 调度器复核。

这一固定 batch 2 结果满足第二张图的当前 rank 全模型绑定门槛；还未覆盖 batch 8 的 memset、batch 39/64 的 two-shot pull，也未形成 64 图的共享准备和净启动/稳态收益。

## 13:50 参数包结果

四次原始运行回执（本地材料，未纳入 Git：`experiments/results/h20-2026-12-02-graph62-attention-packet`）已取回。第一次四 rank 局部调用与 host 参数包在 232、364、365 字节不同。第二次字段级诊断确认 232 为 `sm_scale`：host 使用模型层值 `0.08838834764831845`，局部调用若直接 `run()` 则使用 FlashInfer 默认值 `0.08838834764831843`；364–367 是指针对齐填充区。第三次错误地向 `run()` 传 `sm_scale`，固定 0.7.4 API 明确拒绝。按固定 SGLang `flashinfer_backend.py` 的 `decode_wrapper.forward(..., sm_scale=layer.scaling)` 和 FlashInfer `forward()` 先设置 wrapper 字段再调用 `run()` 的源码，第四次局部捕获先设置同一标量并提供当前输出地址。

第四次 claim `c_9b27d296d20b442693488074b218d1cb` 的摘要（本地材料，未纳入 Git：`experiments/results/h20-2026-12-02-graph62-attention-packet/run-20261202-1349/summary.json`）显示四 rank 各有 64 个当前 384B 包、128 个局部 attention/merge 节点；除固定 C++ 填充区 156–159、364–367、381–383 外，64/64 层的包语义字节与本 rank 局部调用一致，完整模型 capture 计数均为 0。代表 Graph 62 的 `sm_scale` 也是模型层值。该诊断服务启动 106.117 秒，包含局部 JIT/capture，不是启动性能对照。三次失败和一次成功的 claim 均由 runner 在服务停止、四卡清空后释放；13:51 调度器复核 GPU 4–7 无进程。此处只验证当前参数生成，尚未生产或 replay Graph 62 的完整 native 图，也没有模型输出收益结论。

## Graph 62 全图实验计划

固定同一 SGLang commit、Foundry v2 `ops.so`、代表 Graph 62、TP4、shape2 plan 与当前算子。新增完整当前图生产：129 个 batch 2 norm、64 attention/merge、3 tail、129 个 20,480B push、一个当前事件、`[2,151936]` 当前 logits output，合计 1,159 节点和 1,158 个 kernel。代表 rank 只提供结构、节点归属和偏移，四个目标 rank 的函数、参数、通信、VMM 与输出均从当前进程取得。

在服务器同机无请求 worker，先对所有 rank 建图并填 NaN 输出哨兵，再单次 native replay，比较同 rank 当前 eager 全模型 logits。正确性要求四 rank 哨兵被完全覆盖且 finite、shape `[2,151936]`、`allclose(atol=0.05, rtol=0.005)`、完整 decode capture 调用 0；记录逐 rank max/mean error、结构/代码/二进制 hash 和启动至健康就绪的单调时钟。该启动仅为诊断，不与旧不同覆盖基线比较性能。任何 rank 的 ABI/函数/资源检查失败或输出不符，保留日志，停止认定全图可用并按失败字段修正；不改用旧节点参数补洞。GPU 必须先由 scheduler 成功分配，runner 在结束或失败后停作业、确认四卡清空并释放本次 claim；保留用户创建的未来预约。

## 13:27 结果

首次 claim `c_641cfb2eff924666a6e3cfc602b07f2f` 在模型加载前因新隔离目录漏复制 `ember` Python 包而退出，runner 释放 claim，GPU 4–7 清空。补齐该包并在真实 SGLang 工作目录通过 CPU 导入后，第二次 claim `c_db482612f00c48369fd942eaecacc481` 运行成功。原始摘要（本地材料，未纳入 Git：`experiments/results/h20-2026-12-02-graph62-shape2-plan/summary.json`）和四 rank 回执/服务器日志（本地材料，未纳入 Git：`experiments/results/h20-2026-12-02-graph62-shape2-plan`）已保存。

四 rank 均有 batch 2 单 wrapper、15-word plan `78,2,976,16,0,320,640,992,960,972,0,1277952,1008,1,1`、`qo_indptr=[3]`、`kv_indptr=[3]`、`kv_last_page_len=[2]`；完整模型 capture 调用均为 0，通信注册状态保持原样。单 rank plan 诊断耗时 0.015–0.028 秒，含 batch 1 首次 plan 的整项服务启动至健康就绪 50.032 秒；两者均不作为性能对照。第二次 claim 已释放，13:29 调度器核对四卡进程为空。测试入口为局部无请求 worker，首个 batch 1 plan 仍使用 Graph 63 的 owner gate；batch 2 部分是现场诊断调用，不能称为持久 owner 合同或 384B 参数包。

## 可证伪假设

固定 Qwen3-32B BF16 TP4、SGLang `b8eab207d843333be3a5a6739678dd59fe47e89a`、Foundry v2 `ops.so` SHA256 `f0f25954c50ad3588d2f765b80c815a50739df3734fedaa6dea0e95ebae2760f` 与刚通过的 batch 2 算子 probe。唯一新增变量是在同一无请求 worker 的首次 batch 1 plan 后，由 Framework 对 batch 2 调用 `capture_prepare(2)` 和 FlashInfer 的 out-of-graph 首次 plan/fast replan；不捕获完整模型 forward。

通过标准：四 rank 各出现 batch 2 的单 wrapper、15-word plan、batch 2 metadata，`graph63_decode_capture_calls=0`，通信注册状态不变，FlashInfer 全局 indptr override 在退出后为空。保留每 rank 原始回执、服务器日志和源哈希。任一 rank 未生成计划、owner 换代或发生完整模型 capture，记失败并停止此假设；不把 batch 1 的 plan 冒充 batch 2 计划。

这只检验 shape 专属 attention plan 能否显式生成，不生成 384B 参数包、完整 native 图或模型输出。服务器单调时钟只记服务启动及此诊断，不做性能对照。使用 h20 当前可用的 GPU 4–7，必须先经调度器成功 claim；运行后停止本任务服务、等待四卡清空并释放 claim。隔离目录 `/home/kanascale/Ember/experiments/runs/graph62-shape2-plan-20261202`，不覆盖前次合格目录。后续通过时才将 plan 纳入强 owner，再做 batch 2 参数包和完整图。

## batch 2 参数包续验计划

固定上述版本、TP4、代表 Graph 62 结构、算子和 shape2 plan。唯一新增变量是每个 rank 使用自己的 wrapper、KV、workspace、alibi、plan 与当前 VMM 地址生成 64 个 384B attention 包，并局部捕获 64 次当前 FlashInfer 调用以核语义字段。Graph 62 的原始 Q 为 stride 2560 的 `[2,2048]`，FlashInfer 实际读取前置 direct-copy 的连续目标；偏移来源严格锁定为 `attention-offsets-62.json` SHA256 `66cedaae10abcfab56a9c8e0a4f211bdced03a8e02205218b2073628a2bd1ac1`，目标地址由当前 rank arena 解析。host packer 由固定 FlashInfer 0.7.4 头文件隔离编译，二进制 SHA256 `7431a81e7397dbca8555cc345e295ec680b927a27ee98b44bb47f95f10eb3320`。不读取目标 rank 全图归档参数。

通过标准：四 rank 各 64 包、128 个局部 attention/merge 节点，忽略已知 C++ padding 156/157/381 后全部语义字节一致；代表图的 launch 和 function attributes 一致，完整模型 capture 计数 0。任何有意义字节不符即记录偏移并停止认定当前包可用，不从旧图复制字节。计时仅记录启动墙钟诊断，不能当性能收益。使用 scheduler 授权的 GPU 4–7，实验后停止服务、确认 GPU 空闲并释放本次 claim；保留用户未来预约。
