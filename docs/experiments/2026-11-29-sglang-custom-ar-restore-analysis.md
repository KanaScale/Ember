# SGLang Custom AllReduce 的 LOAD 恢复切入点

**后续状态：**TP2 push 已完成[受控核心与边界验收](2026-11-29-h20-sglang-push-controlled.md)及[最小集成/回滚](sglang-custom-push-integration.md)。新的 [TP4 原生筛选](2026-11-29-h20-sglang-tp4-native.md)在四 rank trace 中确认了读取输入指针表的 two-shot pull；该候选与下述已收敛的 TP2 push 分开推进。

后续已完成[push 最小原型的 SAVE/LOAD、地址核验和吞吐复测](2026-11-29-h20-sglang-custom-push.md)：该配置暂不需要输入指针表 sidecar，吞吐接近原生 Custom；并发 8 严格输出等价仍未通过。下文保留修正后的分析过程与验收思路。

> 2026-11-29 CPU 源码分析；依据隔离的 SGLang fork `b8eab207d843333be3a5a6739678dd59fe47e89a` 和 Foundry 源码 `8ebf121eb0a6503da0d672eb34ba6b295bf3f7a1`。实验实际安装 `foundry-core==0.1.0rc5`，已在发布包中核对相同的严格 pin 与 LOAD 替代 forward 调用点。这是下一轮原型设计，**尚未完成 GPU 验证**。性能动机见[真实 TP2 四臂实验](2026-11-29-h20-sglang-foundry-tp2.md)。

## 已确认的调用顺序

1. Foundry `python/foundry/integration/sglang/pins.py` 对 `disable_custom_all_reduce=True` 作严格 pin，同时启用 torch symmetric memory。单纯从命令行反转该 pin 会回退原生捕获，不能构成 Foundry LOAD 验证。
2. 后续按实际派发复核发现，上段推断覆盖了 **pull** 路径，却不覆盖当前测得的 **push** 路径。两个 TP rank 的 trace 实际是 `all_reduce_1shot_push_kernel`。SGLang `choose_algo()` 为 `ONE_SHOT_PUSH` 返回 `use_graph=False`，`custom_all_reduce_v2.py` 因而不调用 `_allocate_graph_row()`；C++ `custom_all_reduce.cuh` 还明确要求 push 时 `graph_params` 为空。这里的 `use_graph=False` 仅表示不使用输入指针表，**不表示 CUDA Graph 不能捕获 push kernel**。
3. `1shot_push` 的 Graph kernel 参数含各 rank 的 push workspace slot 地址和本地 epoch 地址。SGLang `symm_workspace.py` 在捕获前通过 torch symmetric memory rendezvous 建立工作区并初始化 epoch。Foundry `hooks.capture_one()` 在 LOAD 中跳过模型前向，但原始外层 capture 循环仍运行；关键问题应先缩小为 LOAD 新进程建立的 slot/epoch 地址是否对应已恢复 Graph kernel 中记录的地址，以及 workspace 初始化是否完成。只有观察到实际 pull 节点依赖 `_peer_ptr_table` 时，才需要此前提出的 `_pending_graph_inputs` sidecar。

## 最小原型边界

第一步只在隔离实验环境中放开 Foundry 对 Custom AR 的 pin，保留其他限制；在 SAVE 和 LOAD 两个 rank 记录本地 epoch、各 rank push slot、multicast 地址和实际 Graph kernel。先检查地址相等性、映射有效性和首次 replay 的输出。若地址不同，再决定是否需要在 LOAD 重建或重绑定对应 workspace；不预设 `_pending_graph_inputs` 是当前负载的关键状态。该原型只覆盖当前单节点 TP2、v2、full decode Graph；v1、pull、DCP、跨节点和其他 capture scope 不随它自动解 pin。

## 下一次 GPU 验收与停止条件

先做一组小到足以快速失败的 SAVE→完全退出→LOAD：核对两个 rank 的 push slot 与本地 epoch 地址，以及恢复图中的 push 节点，确认 LOAD 的 Graph 实际派发 Custom one-shot push kernel；生成固定短请求，与同版本原生 Custom 的完整 token 对照。若任一 rank 启动、映射、replay 或输出失败，先停下定位，不进入吞吐测量。

功能通过后才复用[既有同机四臂脚本](../../experiments/run_sglang_foundry_tp2.py)的 Qwen3-32B BF16、并发 1/8/32、64-token、三轮及反向顺序，报告同机 SSE 吞吐、输出分歧和双 rank dispatch；并发 8 的原负载还需记录第 26 token logits 和实际 batch 形状。若最小修复在同一负载恢复派发与吞吐，则优先把它留在成熟框架/Foundry 集成中；只有其他机制也反复要求相同生命周期接口时，才考虑把它提升为 Ember 核心抽象。
