# schema 驱动的模型激活复用

状态：已实现，64 项相关 CPU 检查通过；本轮没有 GPU。

12月6日更新：[累计arena GPU验收](2026-12-06-cumulative-schema-gpu.md)已通过Qwen3-32B TP4非fused路径的正确性与SAVE/LOAD；显存增加、吞吐基本持平，无新增收益，保持默认关闭。

## 有界计划

- 假设：显式描述 QKV、gate/up、SiLU 输出的生产/消费关系，能够让不同层、不同算子及串行 decode/prefill 共用固定槽位，减少图内隐式分配及多 bucket 重复存储。
- 实现：扩展 planner 的 transient 内容生命周期；增加 dense TP activation arena，将 GEMM/SiLU 直接写入规划张量；纳入 graph pin、地址核对与 SAVE/LOAD 身份；输出不重复计 alias 的物理槽位账目。
- 范围：packed dense TP，现有串行 worker；只规划 QKV、gate/up、MLP activation。权重、KV、通信和图输出保留独立存储。显式 API 开启，待 GPU 验收后决定默认策略。
- 累积实施：保留现有 workspace 共享、自动 KV、fastpath/fused decode，在同一执行和归档合同中叠加 arena；不新建独立优化分支。消融仅关闭当前被测单项，不能回退其他已验证能力。
- CPU：独立 DAG/生命周期冲突测试、真实 CPU 模型 logits/KV 对照、变化 batch 与 scratch 污染、归档身份及租约检查。
- 后续 GPU：Qwen3-32B BF16 TP4，固定257 KV页、C16、25输入/32输出；唯一变量为 activation arena，原 Runtime/模型/kernel 配置固定；每组各新 SAVE/LOAD 一次。先过全 bucket 图/eager、固定 teacher logits、SAVE/LOAD、污染与零 capture，再测服务端单调时钟吞吐/启动及 allocated/reserved/device used。正确性失败停止性能测量；无收益保留结果，不反复跑。

参考：[ExecuTorch 静态内存规划](https://github.com/pytorch/executorch/blob/main/docs/source/compiler-memory-planning.md) 使用生命周期和 best-fit 复用；本实现直接消费 Ember 的资源合同，不依赖其执行框架。[FlashInfer SiLU API](https://docs.flashinfer.ai/generated/flashinfer.activation.silu_and_mul.html) 支持显式 out，供预分配输出使用。

## 实现与结果

- `ResourceSpec.reuse=transient`：执行内单次完整生产、显式版本读取；依赖偏序证明全部消费者完成后才共槽。按 owner/capability/dtype/初始化策略匹配，选择增长最少的槽位；并行分支、别名根、部分写入保留独占。原 scratch 策略继续运行。
- `ActivationArena`：QKV 和 gate/up GEMM 直接写固定张量，SiLU 使用 out；跨层、串行 decode bucket 与 batched prefill 共用槽位。保持权重对象/名字、原 attention/通信/residual 算子，不在 CUDA replay 中查询 schema。
- 持久化：arena 布局及完整生产/消费合同进入现有 `execution_resources` digest；沿用原 GraphManager 的地址核对、pin/unpin 与销毁时序。开启 `TPConfig(..., activation_arena=True)` 需要新 SAVE；默认关闭待验能力，其他优化保持原设置。可与 fastpath、自动KV、fused decode、borrowed reduction 配置组合，组合的 GPU 资格仍待验。
- 显存账目：`rank_startup.resource_memory` 按 owner 和 device/host/pinned 分类物理 storage，别名只计一次，另列 attention workspace、Torch allocated/reserved。静态 `storage_report` 与实际 storage 统计分开，未把激活规划差额加入 KV 预算。
- Qwen3-32B TP4 静态形状（64层、本地Q/KV heads16/2、head128、MLP6400、192 tokens、BF16）：192个命名激活，两个物理槽位，共 **7,372,800 byte = 7.03125 MiB/rank**。逐资源独占声明总量510 MiB，只用于规划对照。
- CPU 64/64：455种小生命周期组合对照独立区间 oracle；无序分支/alias/capability/部分写入；Qwen FP32、Llama BF16，变化 batch、NaN 污染、单/批量 prefill、完整 logits/KV；真实 CPU gloo TP2 对照独立非分片模型；图租约、合同变化及恢复时序。固定输入同路径结果逐位一致，TP2 对独立模型保持原 `1e-5` 门槛。
- GPU入口扩展原 `compare_current_stock_api.py`：基线加 `--validate-ember`，候选再加 `--activation-arena --baseline <基线summary>`；两边保留自动KV和fastpath，实际257页。资源污染、全部bucket、teacher/chunk logits在计时前校验，LOAD另核SAVE输出及零capture；每组测一次。原SGLang入口拒绝Ember优化参数。
- 证据：本地 `experiments/runs/activation-arena-20261205/`；h20同名目录 `cpu-final/`（`CUDA_VISIBLE_DEVICES=''`）。源码包SHA256 `c0e0bc2358c8b4dfd40ece8fdf7580124b49b24842bd8ad23692d41b6d83d708`，逐文件身份、CPU日志与静态计划均保留。服务器主工作区未覆盖，没有预约或使用GPU。

限制：静态独占资源总量不是 PyTorch/Foundry 实际峰值，已有分配器也会复用激活；规划节省不得直接加入自动 KV 预算。当前复用要求同一 worker stream 串行执行，输出不逃逸执行边界；不支持并发模型调用或 autograd。资源账目仅覆盖显式注册 storage，NCCL、库内部及图私有池的差额还需结合实际测量。CUDA kernel、完整持久化、与 fused/borrowed 路径组合及实际模型性能等待 GPU 验收；没有新增显存/吞吐/启动收益结论，本轮不恢复图启动加速研究。
