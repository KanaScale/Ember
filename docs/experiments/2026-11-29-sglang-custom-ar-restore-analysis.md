# SGLang Custom AllReduce 的 LOAD 恢复切入点

> 2026-11-29 CPU 源码分析；依据隔离的 SGLang fork `b8eab207d843333be3a5a6739678dd59fe47e89a` 和 Foundry 源码 `8ebf121eb0a6503da0d672eb34ba6b295bf3f7a1`。实验实际安装 `foundry-core==0.1.0rc5`，已在发布包中核对相同的严格 pin 与 LOAD 替代 forward 调用点。这是下一轮原型设计，**尚未完成 GPU 验证**。性能动机见[真实 TP2 四臂实验](2026-11-29-h20-sglang-foundry-tp2.md)。

## 已确认的调用顺序

1. Foundry `python/foundry/integration/sglang/pins.py` 对 `disable_custom_all_reduce=True` 作严格 pin，同时启用 torch symmetric memory。单纯从命令行反转该 pin 会回退原生捕获，不能构成 Foundry LOAD 验证。
2. SGLang `custom_all_reduce_v2.py` 的单节点 Graph 路径创建 `_peer_ptr_table`。Capture 中每次 AllReduce 通过 `_allocate_graph_row()` 记录 `(input.data_ptr(), nbytes)`，Graph kernel 持有对应表行。外层 `parallel_state.graph_capture()` 退出时，`CustomAllReduceV2.capture()` 调用 `_register_graph_inputs()`；它按指针类型选择 CUDA IPC 或 VMM handle 交换，并把各 rank 的 peer 指针写入该表。这个注册发生在 Graph Capture 结束后。
3. Foundry `hooks.capture_one()` 在 LOAD 中用 `restore_next_decode_graph()` 替代每个 `forward_fn`；原始 SGLang capture 循环仍运行，但不执行模型前向。因此 LOAD 的 `CustomAllReduceV2._pending_graph_inputs` 不会由 `_allocate_graph_row()` 填充，外层 `capture()` 退出时也没有待注册的表行。仅解除 pin 不能保证被恢复的 Graph 读到有效 peer 指针。

## 最小原型边界

保持改动在 Foundry 的 SGLang 集成和一个小范围 SGLang 适配点。SAVE 在 Custom AR 注册前记录每个捕获 scope 的 rank-local 输入地址、字节数、顺序和表行数，写入 rank-local archive sidecar；原有注册继续执行。LOAD 在相同 scope 的 Graph Restore 完成后、`parallel_state.graph_capture()` 退出前，核验 rank、Graph 数、表行数和地址范围，重新填充 `_pending_graph_inputs`，使用现有 `_register_graph_inputs()` 在新进程交换 handle、映射 peer 地址并更新 `_peer_ptr_table`。**不保存旧进程的 CUDA IPC handle 或 peer 指针**；这些必须在 LOAD 进程重新生成。

这个切入点能复用 SGLang 已有的 IPC/VMM 注册、同步和清理逻辑，但有两个先验问题需在原型中立即检查：Foundry 恢复的输入虚拟地址是否与 SAVE sidecar 一致且在注册时已映射；`_peer_ptr_table` 的 LOAD 地址是否与被恢复的 Graph kernel 所引用地址一致。任一检查失败即停止，不继续 Serving。此方案也只覆盖当前单节点 TP2、v2、full decode Graph；v1、DCP、跨节点、prefill Graph 和多种 capture scope 不随此原型自动解 pin。

## 下一次 GPU 验收与停止条件

先做一组小到足以快速失败的 SAVE→完全退出→LOAD：在两 rank 输出注册行数、首尾地址、表地址和注册路径（IPC/VMM），确认 LOAD 的 Graph 实际派发 Custom one-shot push kernel；生成固定短请求，与同版本原生 Custom 的完整 token 对照。若任一 rank 注册失败、Graph kernel 未切换、输出错误或 GPU 残留，先停下定位，不进入吞吐测量。

功能通过后才复用[既有同机四臂脚本](../../experiments/run_sglang_foundry_tp2.py)的 Qwen3-32B BF16、并发 1/8/32、64-token、三轮及反向顺序，报告同机 SSE 吞吐、输出分歧和双 rank dispatch；并发 8 的原负载还需记录第 26 token logits 和实际 batch 形状。若最小修复在同一负载恢复派发与吞吐，则优先把它留在成熟框架/Foundry 集成中；只有其他机制也反复要求相同生命周期接口时，才考虑把它提升为 Ember 核心抽象。
