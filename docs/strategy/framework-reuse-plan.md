# Ember 借鉴与复用成熟推理框架的实施计划

2026-12-05 状态更新：本文作为历史参考保留。当前按[项目执行原则](../../AGENTS.md#项目执行原则2026-12-05-用户确定)自主搭建 infra，现有框架用于参考和对照；当前任务入口为[当前状态](../team/status.md)。

## 为什么调整

Ember 已完成单 GPU Qwen3、分页 KV、连续批处理、FlashInfer decode，以及 Foundry SAVE→进程退出→LOAD→HTTP 的功能闭环。这个纵向切片有助于观察资源地址、Graph 和请求状态的生命周期，但无需据此继续从零建设完整推理框架。[8/16-token chunk 实验](../experiments/history.md#2026-11-27-h20-chunk-prefill)表明：当前多次 PyTorch prefill forward 虽能与 decode 交错，整体延迟却明显变差。下一步应先检查成熟框架的调度和执行路径，再决定复用、适配或保留 Ember 实现。

已有的[Foundry 兼容性证据梳理](../research/Foundry_框架兼容性损失与Ember机会_证据梳理.md#6-对-ember-的直接判断与下一步验证)也指出，新框架的必要性尚未单独得到证明；若局部修复现有框架可以恢复收益，应优先使用该路径。

## 对照来源与可借鉴点

| 领域 | 已核对的上游实现 | Ember 的下一步 |
| --- | --- | --- |
| Token 调度 | [vLLM V1 Scheduler](https://github.com/vllm-project/vllm/blob/3fadb96f1caefc14a05b87bd33ace4084fd5e1e1/vllm/v1/core/sched/scheduler.py)按请求已计算 token 数和每步 token budget 调度，覆盖部分 prefill；[配置](https://github.com/vllm-project/vllm/blob/3fadb96f1caefc14a05b87bd33ace4084fd5e1e1/vllm/config/scheduler.py)提供完整输入长度预留和 prefill 间隔等选项。 | 用相同负载比较 Ember 当前按请求轮转的 chunk 路径与 token-budget 调度；若引入后能减少等待且不破坏 SAVE/LOAD，再把该策略接入 Ember。 |
| 混合执行 | [SGLang `mix_with_running`](https://github.com/sgl-project/sglang/blob/c269302082327f0899ac3c470bf713fe1446a8fa/python/sglang/srt/managers/schedule_batch.py)将运行中的 decode 请求并入 prefill batch。 | 先验证同一次模型 forward 中混合 prefill/decode 是否比 Ember 当前“一个 chunk forward + 一个 decode forward”更有效；同时追踪 Graph、workspace 和 metadata 的恢复依赖。 |
| KV 管理 | [vLLM 的 KV block pool 与 prefix cache 设计](https://docs.vllm.ai/en/stable/design/prefix_caching/)；SGLang 的请求与 KV 管理随其调度器一起实现。 | 对照容量预留、逐步分配、回收与前缀复用，先补压力测试和资源计数，再选最小可复用机制。 |
| 算子与模型执行 | Ember 已复用 FlashInfer decode、PyTorch 和 Foundry；[可选 FlashInfer paged chunk prefill](../experiments/2026-11-28-h20-paged-prefill.md)已完成跨页与 SAVE/LOAD/HTTP 输出验收及同卡 backend 配对，plan/metadata 成本也已拆分；vLLM、SGLang 的 Qwen3 执行路径可作正确性和性能对照。 | 先核对成熟框架真正的混合 forward 次数与收益；只对持久化要求显式资源所有权的部分加 Ember 适配层。 |

表中的 vLLM 与 SGLang 源码均为快速演进的项目。上述机制是**参考和候选复用对象**，并非已在 Ember 完成集成。直接移入代码前，应固定上游版本、确认依赖与许可证要求、保留来源信息，并在原生 CUDA Graph 与 Foundry SAVE/LOAD 下分别验收。

## h20 上已有的资源

只读检查发现，原有 `foundry-vllm` Python 环境已安装可编辑的 vLLM，版本为 `0.1.dev18535+geed7819a2.precompiled`，指向 `/home/kanascale/foundry-vllm/vllm`；该 checkout 在 `eed7819a258033030a03e0f56d8fc7543434e1dc`，远端为 `foundry-org/vllm`，且 `vllm/compilation/decorators.py` 有未提交改动。该环境还包含 FlashInfer 0.6.13 与 PyTorch 2.11.0+cu130，但没有 SGLang。正式对照因此改用下文的隔离 Foundry fork worktree 和单独的上游 SGLang 环境。

已用该 fork 做[同模型离线与流式 smoke](../experiments/history.md#2026-11-27-h20-vllm-fork-smoke)：输出 token 与参考一致，流式接口可记录逐请求 TTFT/完成时间。这验证了基线负载和测量入口可用；由于 checkout 非干净上游且只运行一次，数据仍是可行性检查。

现已从 `eed7819` 准备[干净的 Foundry fork worktree](../experiments/history.md#2026-11-28-h20-vllm-clean-prep)，并完成[三轮 GPU 流式基线](../experiments/history.md#2026-11-28-h20-vllm-clean-baseline)。测量使用该 worktree 的 Python 源码与同提交现有安装中的预编译组件，排除了原 checkout 的未提交 Python 修改。另在独立 Python 环境运行了[真正上游 vLLM 0.33.0](../experiments/history.md#2026-11-28-h20-vllm-upstream-baseline)与[上游 SGLang 0.5.23](../experiments/history.md#2026-11-28-h20-sglang-baseline)基线，完整 8-token 序列一致。[统一外部 HTTP 客户端的部分交替](../experiments/history.md#2026-11-28-h20-upstream-http-comparison)已完成，但其客户端经 SSH 转发，SSE 到达时间会聚集；[Ember 同机计时定位](../experiments/history.md#2026-11-28-h20-ember-http-streaming)已确认这一边界问题。后续若需跨框架排名，必须在服务器本机重新测量并核对实际调度。

## 实施顺序与决策点

**当前状态：**通信恢复已完成，workspace/tactics/旧切换与直接 rank 文件共享已有停止结论；[正式 LOAD 的图外编译对照](../experiments/history.md#2026-11-29-h20-vllm-load-branch)也已通过，优先复用上游能力，不建设专用编译层。[通信资源契约](../experiments/sglang-communication-resource-contract.md)支持维护最小集成，尚不足以证明必须重建完整框架。当前动作与重新进入条件只维护在[执行计划](ember-prototype-execution-plan.md)。下列内容为历史筛选依据。

1. **筛选可回收的兼容性损失。** 固定一项被 Foundry 关闭或替代的优化，先在成熟框架原生路径比较开/关，并确认实际 dispatch 与完整输出。[SGLang TP2 的 Custom/NCCL](../experiments/history.md#2026-11-28-h20-sglang-tp2-custom-ar)与[Custom/torch symmetric memory](../experiments/history.md#2026-11-29-h20-sglang-tp2-torch-symm)两轮原生筛选均已完成：后者在 Qwen3-32B BF16 上有 +6.7%–10.2% 的配对吞吐优势，GPU trace 确认内核切换；并发 8 的精确输出仍有分歧。下一步进入 Foundry SAVE/LOAD 同口径验收，尚不能把原生差额直接称为 Foundry 损失。
2. **定位可复用的最小单元。** 先比较 token-budget 调度、KV 准入和混合 prefill/decode。对于算法，尽量采用成熟实现的状态与接口约束；对于可稳定调用的算子、loader 或运行时组件，优先直接复用。保留 Ember 的资源生命周期、Graph 兼容性和归档验证边界。
3. **做持久化对照。** 对每个候选优化分别比较原生 Graph、Foundry SAVE 和独立进程 LOAD，检查输出、真实 replay、地址/metadata、启动时间与稳态性能。若现有框架的小范围修改即可保留优化和恢复能力，优先在其集成路径推进。
4. **决定 Ember 的范围。** 只有跨多个独立优化反复出现同一类资源生命周期或 Graph 管理问题，才把对应机制收进 Ember 核心；否则让 Ember 保持为可复现的持久化实验层。任何路线都沿用同一负载和测量口径，避免把框架成熟度差异当作持久化收益。

10 ms 错峰和[同步 forward 计时](../experiments/history.md#2026-11-28-h20-prefill-stage-cost)已完成；单纯替换为 FlashInfer paged attention 仍未解决完整响应延迟。三组同卡 backend 配对、paged 路径 LOAD→HTTP 与上游 vLLM/SGLang 流式基线已完成。[SGLang 定向重叠负载](../experiments/history.md#2026-11-28-h20-sglang-baseline)中，开启混合 chunk 后长请求完成更快、短请求更慢，现有日志缺少实际合并 batch 计数。[Ember 同机 SSE 与内部计时](../experiments/history.md#2026-11-28-h20-ember-http-streaming)已覆盖 eager、native、LOAD，也定位了 SSH 转发聚集事件的问题。近期将[TP2 原生通信两轮筛选](../experiments/history.md#2026-11-29-h20-sglang-tp2-torch-symm)推进到 Foundry 同口径对照；混合 forward 的直接计数作为后续独立候选。

新版同卡 chunk 后端对照入口已增加完整输出 token 配对校验，并把 FlashInfer 的页表生成、CPU 张量构造和 wrapper `plan()` 分开计时；[同步后 GPU 复测](../experiments/2026-11-28-h20-paged-prefill.md)已通过完整序列配对。5 次 plan 合计中位数约 1.02 ms，其中 wrapper 约 0.94 ms，页表与 CPU 张量约 0.08 ms。继续减少完整响应延迟应优先处理多次独立整模型 forward 的结构性成本。
