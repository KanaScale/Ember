# 模块契约与资源责任

这是当前原生 TP 接口导航，不是稳定 SDK。符号以源码为准；更改格式/布局必须同步调用方、测试和归档身份。已暂停的跨 rank 研究接口单独保留在[历史绑定契约](legacy-binding-contracts.md)，退役恢复开关见[阶段归档](../experiments/native-engine-history.md)。

## 模型适配与数值

`model_adapter` 注册 qwen3/llama，负责结构、权重分片迭代和执行组合检查。`models/dense.py` / `dense_tp.py` 共享 dense decoder、paged KV 与 TP packed/vocab 执行；Qwen3 保留 Q/K Norm，Llama 省略 Q/K Norm。原 Qwen3 导入入口为兼容包装。

Llama default/llama3 RoPE 在物化时建立固定 FP32 频率，前向不替换地址或按实时长度重建资源；scaled RoPE 不走默认 theta-only FlashInfer 入口。Llama 禁止 Qwen3 专用 decode_fusion，也未取得其免 forward 初始化资格。

`LlamaConfig.residual_in_fp32=True` 为静态 TP fastpath 策略。`ResidualBackbone` 和混合 dtype add-RMSNorm 原位维护 FP32 残差并返回 BF16 激活；权重、GEMM、KV、通信 dtype 不变。GraphManager 不感知该模型差异。真实 GPU 范围与数值门槛见[最终精度验收](../experiments/2026-12-05-bf16-residual.md)，不能外推未融合 Llama、8B 或长上下文。

`StopTokens` 按 tokenizer→模型 config→generation_config 读取 EOS；显式 null 表示无默认终止。请求入场冻结 `eos_token_ids`，所有完成路径遇任一 EOS 结束并释放请求页引用，缓存引用独立持有。

## 执行计划与初始化合同

`DecodeExecutionPlan` 拥有静态输入、attention workspace、填充及 forward；`PrefillExecutionPlan` 在 decode 图地址固定后建立 eager workspace。`GraphManager` 统一 capture/SAVE/LOAD/replay 与输出所有权，通过 execution resource providers 获取通信地址，不派生模型专属生命周期。

`InitContract` / `InitResource` 声明版本、有序依赖及资源恢复策略；`BoundInitPlan` 绑定当前 `prepare/reset` 回调和强 owner。`record_initialization` 保存 version=2、完整合同和真实 driver events；`restore_initialization` 先核合同再恢复分配。opaque 库内部状态不由该合同自动序列化。

合格 Qwen3 TP4 fused SAVE/LOAD 自动使用真实分配重放、KV/通信重置、CPU 权重双缓冲、提前 module/exec 预热及逐图交接。`WeightPipeline(model, shards)` 分离地址准备和数据填充。`bucket_restored_seconds` 仅表示图交接；权重/运行状态/prefill/全 rank 完成前不得执行或发布 Ready。其他后端保留通用 warmup。

`restore_init.configure_runtime()` 固定合格 Runtime 策略，不接受 prepared/retained/source_graph 等旧实验选择。[活动补丁](../../runtime/native_restore/README.md)不包含这些失败或收益不稳定的分支。

## 图、通信与 rank 所有权

coordinator 通过有序私有 Pipe 提交同一计划，每次一个 RPC 在途。worker 持有权重、KV、图、通信资源和 owned stream；任一 rank 异常整组失败，不静默重建或重试旧 communicator。

当前 symmetric buffer、multicast、peer/signal 表在图前建立并纳入资源核对。push kernel 只嵌入 device 表地址，LOAD 绑定本进程 peer 内容，不使用旧 IPC handle。图、参数/输出 owner 保活至 drain/reset，图销毁先于通信资源释放。

`decode_fastpath` 选择词表分片、残差、通信及 pinned input；`decode_fusion` 要求 BF16、fastpath、context≤256，并通过模型组合检查。`borrow_reduce_output` 限 TP4 fastpath，借用 row 输出只能存活到下一次 collective，必须由残差执行及时消费。它们是执行布局配置，不是恢复策略。

每 rank `rank_N/` 完成后原子发布 `complete.json`。格式 `ember-tp-v2`；执行布局 `batched-prefill-v1`；模型执行 `dense-decoder-v2-fp32-llama-residual`；具有 InitPlan 的后端使用 `restore_protocol=backend-init-plan-v3-batch-prefill`。身份或布局改变须新 SAVE，LOAD 禁止 capture 回退。完整 checkpoint 内容校验在服务外，配置/地址与实际 Runtime 身份核验仍在加载边界。

## 动态 KV、prefix 与调度

`BlockAllocator.grow` 原子追加页，已分配 slot 不变；物理 KV tensor 地址/尺寸固定，block0 保留 padding。入场只分配所需页，压力下回收未入选请求并重算历史，已提交 token 不再次采样或推送。

`PrefixCache.match` 至少留最后一个 token 重算 logits，只能 `publish` 已完成 KV。缓存/请求各持引用，LRU 叶节点回收或 clear 只释放对应引用。prefix 元数据不持久化到执行归档，LOAD 后为空。

`attach/retain/drop/copy_on_write` 共用引用计数。COW 将源请求引用变为 copy pin，并分配私有目标页；`PageCopy` 只复制有效前缀，全部 rank 完成后 coordinator 的 `complete_copies` 才释放源 pin。缓存逐出不能提前复用复制中的源页。

`Scheduler.plan_iteration` 返回不可变 `IterationPlan(decode,prefills,copies)`。分配完成后提交；副本在首批执行前复制一次，不捕获进图。decode 优先，prefill 轮转共享 `max_batch + prefill_chunk_size` 预算；单 chunk 不超过 chunk size。先逐出缓存，再回收未入选请求；选中请求受保护到迭代结束。

`PrefillExecutionPlan.batch` 展平 token、RoPE position、write slot 和最终采样行；FlashInfer query/KV indptr 隔离请求，一次 forward 完成投影/attention/MLP/通信。Torch 参考仅 attention 逐请求 SDPA。每迭代一个 `prefill_batch` RPC，通信容量为 `max(bucket, max_batch + prefill_chunk_size)`。

当前只有一个未完成迭代，不提供跨迭代异步复用或同 forward prefill/decode 混合。跨 batch 或冷/热前缀可以因 BF16 形状与舍入分叉，需独立数值审计；同配置 SAVE/LOAD 逐位一致不放宽。[多请求验证](../experiments/2026-12-05-prefix-batched-prefill.md)与[TinyLlama 修正](../experiments/2026-12-05-bf16-residual.md)分别记录其版本资格。
