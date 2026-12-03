# Foundry 与推理框架兼容性约束：已损失的收益和 Ember 的研究机会

> 调研日期：2026-11-26。目的：找出 Foundry 在接入 vLLM / SGLang 时，为保证 CUDA Graph SAVE/LOAD 正确性而关闭、替换或无法利用的原生机制；区分**已测得的性能损失**、**代码明确限制但尚未量化的机会**、**功能尚不支持**和**已修复的历史问题**。本文是代码与公开资料审阅，不包含新的 GPU 实验。

## 1. 版本、范围与判定方法

- 源码基线：Foundry 官方仓库 `main`，提交 [`113ca9b`（2026-11-18）](https://github.com/foundry-org/foundry/commit/113ca9b5727c879bc572a711b137044a36a688f6)。SGLang 集成依赖其 [`foundry-dep` 分支](https://github.com/foundry-org/sglang/tree/foundry-dep)中的适配入口，不能仅用未适配的上游 SGLang 复现。工作目录中另有用户的 `KanaScale/foundry` TP2 分支；本文把它及其[待审 PR #50](https://github.com/foundry-org/foundry/pull/50)作为**独立实验**，不算已合入官方主线。
- 更新状态：另查官方仓库截至 2026-11-26 的 [Issue #25](https://github.com/foundry-org/foundry/issues/25)、[#26](https://github.com/foundry-org/foundry/issues/26)、[#49](https://github.com/foundry-org/foundry/issues/49)、[#51](https://github.com/foundry-org/foundry/issues/51)、[#52](https://github.com/foundry-org/foundry/issues/52)，以及 [PR #41](https://github.com/foundry-org/foundry/pull/41)、[#42](https://github.com/foundry-org/foundry/pull/42)。Issue/PR 晚于上述主线提交，因此不能用主线文档替代其状态。
- 核心证据：官方 [README](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/README.md)、[SGLang `pins.py`](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/python/foundry/integration/sglang/pins.py)、[SGLang 集成总览](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/docs/sglang/overview.md)、[Graph State Checklist](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/docs/sglang/graph-state-checklist-sglang.md)、[vLLM 集成总览](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/docs/vllm/overview.md)和 [Release Notes](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/RELEASE.md)。

本文把损失分成三段，避免把“Foundry LOAD 相对受限配置的 TPOT 接近 0%”误读成“兼容性无代价”：

```text
原生框架（优化正常开启）
  ↓ ① 为使 SAVE/LOAD 可恢复而关闭或替换优化：兼容性代价
原生框架（套用 Foundry 兼容配置）
  ↓ ② SAVE/LOAD 与原生 Capture 的执行差异：恢复机制代价
Foundry LOAD
```

官方 [SGLang recipe](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/recipe/sglang/README.md)要求 baseline、SAVE、LOAD 共用环境；[官方 TPOT 表](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/README.md#performance)主要说明第②段接近零，**不能单独证明第①段接近零**。但也不能反向推断第①段必定很大：必须逐项测量。

证据等级：**A**＝直接对照实验且有数值；**B**＝源码明确 pin/reject 或官方复现，性能尚未量化；**C**＝未合并原型中的验证；**D**＝机制推断，尚待复现。`pin` 表示 Foundry 对持久化模式强制要求某值；用户显式设置相反值时，SGLang 会[回退原生捕获](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/docs/sglang/overview.md#unsupported-configurations)，并非静默运行一个错误的持久化配置。

## 2. Foundry 已有能力与边界

Foundry 已实现 CUDA Driver 拦截、VMM 确定性地址布局、Kernel/Fatbin 提取与重载、Graph 序列化，以及**同一 Rank 内跨 Batch Size 的拓扑分组和模板复用**。[官方 README 的实现说明](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/README.md#how-it-works)和[路线图](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/ROADMAP.md)可相互核对。SGLang 的 single GPU、DP、TP、EP 已有端到端验证；vLLM 官方主线的 TP 仍标为 🚧，其余 single GPU、DP、EP 已验证。[官方状态表](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/README.md#status)

**跨 Rank 共享的版本差异。** [论文 §4.2.2](https://arxiv.org/html/2604.06664v1#S4.SS2.SSS2)描述了单 GPU 离线捕获、用通信 stub 模拟 collective、在 LOAD 中替换函数句柄及 Rank 参数；但公开主线的[路线图](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/ROADMAP.md#stage-3-multi-gpu-and-communication-kernel-support)仍把 NVSHMEM stub layer 列为未完成。当前多 GPU recipe 的 SAVE/LOAD 是逐 Rank 的集成路径。不可把论文设计直接当作公开主线中已可复现的方案 A；[Elastic EP PR #42](https://github.com/foundry-org/foundry/pull/42)另有跨 Rank/EP 宽度共享原型，但仍是 draft、带诊断开关。

## 3. 证据总览

**11 月 29 日 18:10 更新：**[TP4 通信闭环](../experiments/2026-11-29-h20-sglang-tp4-pull.md)已包含受控输出、性能和热缓存重启；不再重复同一通信负载。[Workspace 对照](../experiments/2026-11-29-h20-flashinfer-workspace.md)确认上游新捕获实现已消除旧 rc5 的首次分配错误，真实 FP8 GEMM 独立 SAVE/LOAD 输出正确，剩余 Host cache 身份差异尚无模型性能损失证据。[V2 tactics 原生筛选](../experiments/history.md#2026-11-29-h20-flashinfer-tactics)的 H20 cuBLAS 三形状收益不足 0.5%（新进程），故不继续该负载适配。下方 11 月 26 日源码表及旧 Issue 状态是历史基线，不能取代这些实测更新；当前下一项转向未捕获 forward 的编译边界。

**11 月 29 日 16:35 更新：**TP2 push 的[受控核心及边界验收](../experiments/2026-11-29-h20-sglang-push-controlled.md)已通过，补齐先前缺少的固定 prefill、多 prompt、batch 32 和 EOS 缩批证据。原生/SAVE/LOAD 核心每臂 218 个请求、原生/LOAD 边界每臂 144 个请求均完整配对一致。[最小集成](../experiments/sglang-custom-push-integration.md)显式限制算法和拓扑，无新增输入指针表 sidecar。下文保留原始性能实验的差异记录；它与后续受控验收是不同实验，不能相互替代。

11 月 29 日下午的[push 最小原型](../experiments/2026-11-29-h20-sglang-custom-push.md)进一步发现：当前 H20 TP2 的 `1shot_push` 不依赖图输入指针表，其 slot/epoch 已能由现有路径在 LOAD 重建。受限实验解 pin 后，吞吐相对 Symm 恢复约 6.8%–10.3%，与原生 Custom 差异小于 0.8%；并发 8 严格输出等价尚未通过。下表的主线限制与该实验性原型应区分，不能将它直接推广到 pull、v1 或其他拓扑。

| 机制 / 场景 | Foundry 当前措施或缺口 | 目前可确认的影响 | 证据与状态 |
|---|---|---|---|
| FlashInfer MoE Autotune | 为保持 SAVE/LOAD 分配一致性而关闭在线调优；后改为保存已调优 tactics | 曾在 GB200、并发 512 的 MoE 测得 decode throughput 下降 **12.1%–17.1%**；旧问题已修复 | **A，历史已修复**：[Issue #25](https://github.com/foundry-org/foundry/issues/25)、[rc4 说明](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/RELEASE.md#foundry-010rc4) |
| FlashInfer Autotune V2 | 新 Managed Store 不再写 Foundry 读取的 V1 JSON（受影响的单 Rank 配置） | 会退回默认 tactics；**当前损失未重新测量** | **B，开放**：[Issue #52](https://github.com/foundry-org/foundry/issues/52) |
| FlashInfer 0.7.4 per-stream Workspace | Foundry SAVE 跳过原生 eager warmup，第一次 FlashInfer GEMM 在 Capture 中延迟分配 Workspace | 指定模型的 SAVE 失败，因而无法获得 LOAD 冷启动收益；不是已测得 TPOT 回归 | **B，开放**：[Issue #51](https://github.com/foundry-org/foundry/issues/51) |
| SGLang Custom AllReduce / DCP push-combine | 关闭 CUDA IPC 图输入注册路径，改用 torch symmetric memory / NCCL | Qwen3-32B TP2 同版本原生 Custom 对真实 Foundry LOAD 的首轮吞吐优势在并发 1/8/32 下为 +10.24%/+8.48%/+6.93%；反向顺序复测仍同向，LOAD 与原生 Symm 仅差约 0.1%–0.2%。并发 8 严格输出等价未通过 | **A，主线 pin + SAVE/LOAD 直接对照**：[pins.py L263–280](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/python/foundry/integration/sglang/pins.py#L263-L280)、[真实 Foundry 四臂与复测](../experiments/2026-11-29-h20-sglang-foundry-tp2.md)；DCP [L399–405](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/python/foundry/integration/sglang/pins.py#L399-L405) 单独待测 |
| NCCL Graph/Local Registration、NVLS、cuMem、MSCCL++ | 关闭或按后端限制，避免 LOAD 缺少注册/映射状态 | 可能失去 fast path；幅度与适用条件未测 | **B，主线 pin**：[pins.py L281–301](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/python/foundry/integration/sglang/pins.py#L281-L301)、[L336–359](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/python/foundry/integration/sglang/pins.py#L336-L359) |
| vLLM AllReduce + RMSNorm Fusion | TP recipe 关闭 Fusion，以保持可恢复的显式 symmetric-memory allreduce | Fused 与 unfused 的性能差距未知 | **B，recipe 限制**：[TP script L56–72](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/recipe/vllm/serve_qwen3-1.7b_tp.sh#L56-L72) |
| SGLang Two-Batch Overlap | 由于子 micro-batch Graph/DeepEP Capture 事件未验证而关闭 | 重叠收益是否丢失、丢失多少尚未测 | **B，主线 pin**：[pins.py L303–309](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/python/foundry/integration/sglang/pins.py#L303-L309) |
| SGLang Graph Pool / Memory Saver / Metadata Glue | 关闭 pool precarve、borrow、memory saver、第二张 metadata graph | 可能影响显存/启动/运行时；无可归因数值 | **B，主线 pin**：[pins.py L311–317](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/python/foundry/integration/sglang/pins.py#L311-L317)、[L376–397](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/python/foundry/integration/sglang/pins.py#L376-L397) |
| `torch.compile` 执行路径 | SGLang pin `TORCHDYNAMO_DISABLE=1`；vLLM 主线 LOAD 设置 `do_not_compile=True` | SGLang 当前默认路径是否有损失不明；vLLM 用户 TP2 实验表明未捕获路径可能回归 | **B + 独立实验**：[pins.py L407–415](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/python/foundry/integration/sglang/pins.py#L407-L415)、[vLLM direct edits](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/docs/vllm/direct-edits.md#5-vllmcompilationdecoratorspy-11-lines)、[PR #50](https://github.com/foundry-org/foundry/pull/50) |
| Breakable Prefill Graph | 主线只持久化 full / disabled，默认 breakable 无法持久化 | Prefill Capture 及 TTFT 机会；主线缺口，有未合并验证 | **B + C**：[pins.py L128–170](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/python/foundry/integration/sglang/pins.py#L128-L170)、[PR #41](https://github.com/foundry-org/foundry/pull/41) |
| Elastic EP 扩容 | 当前拒绝持久化下的扩容重捕获 | 原生 EP2→EP4 的 52 图同步重捕获 **18.7–20.1 s**；原型尚未证明端到端消除停顿 | **A + C**：[Issue #26](https://github.com/foundry-org/foundry/issues/26)、[draft PR #42](https://github.com/foundry-org/foundry/pull/42) |

## 4. 关键案例的因果链与现状

### 4.1 FlashInfer Autotune：确凿的历史收益缺口，当前 V2 再现风险

原问题最能说明“兼容性造成的收益损失”。SGLang 原生可为 FlashInfer MoE 选择已测得更快的 Kernel tactic；Foundry 为使 SAVE/LOAD 的分配序列一致，强制关闭调优。在 [Issue #25 的四臂实验](https://github.com/foundry-org/foundry/issues/25)中，GB200、Qwen3-30B-A3B、并发 512 时：原生调优开启 32,819 tok/s，原生关闭 28,667 tok/s，Foundry LOAD 28,842 tok/s。后两者接近，定位到**禁用调优**，而非 Graph Restore 本身。另一轮/模型的 LOAD 相对原生损失 12.8% / 17.1%；低并发或不走 FlashInfer MoE 的配置没有相同结论。

官方随后在 [rc4](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/RELEASE.md#foundry-010rc4)保存 tactics：先在原生启动中调优，将 SGLang per-rank V1 缓存导入 SAVE，再写入 archive，LOAD 恢复同一选择。[`bootstrap_flashinfer_tactics` 的实现](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/python/foundry/integration/sglang/graph_ops.py#L647-L735)同时说明缺缓存时仍使用默认 tactic。因此 **12%–17% 不能当作当前主线仍存在的常态损失**；公开资料也未给出同一负载修复后的四臂吞吐复测，机制修复与收益复测应分开记录。

新的 [Issue #52](https://github.com/foundry-org/foundry/issues/52)指出：SGLang 单 Rank 的一部分配置迁往 FlashInfer V2 Managed Store 后不再生成 V1 JSON，Foundry SAVE 找不到 tactics，可能再次捕获默认 Kernel。该 Issue 明确说**尚未重测当前吞吐差距**；多 Rank、MegaMoE 等仍走 V1 的配置不受同样影响。这里的通用 co-design 抽象是：Kernel tactic 应成为有版本/硬件标识、可导出、可在 SAVE/LOAD 无调优重放的显式状态。但 V2 的跨节点导出/安装接口尚未确认，不能把它作为现成功能。

### 4.2 Lazy Workspace：捕获时序不一致使 Persistence 直接失效

[Issue #51](https://github.com/foundry-org/foundry/issues/51)在 SGLang main `595b59864c`、Foundry 0.1.0rc5、FlashInfer 0.7.4、H100、Llama-3.1-8B FP8 上复现：FlashInfer GEMM 第一次调用时给当前 CUDA Stream 延迟分配 Workspace。原生 SGLang 的两次 eager warmup 会先完成分配；Foundry SAVE 跳过这些 Forward，直接在第一次 Graph Capture 中调用 GEMM，`torch.cuda.use_mem_pool` 因捕获上下文不匹配报错。相同报告中的 Qwen3-30B-A3B FP8 路径未受影响，所以不能推广到所有 FlashInfer 模型。

Foundry 自己的 [Graph State Checklist](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/docs/sglang/graph-state-checklist-sglang.md#L33-L50)概括了根因：SAVE 的首个 Forward 在 Capture 内，LOAD 则根本不执行这个 Forward；任何只有第一次调用才产生的 Workspace、Host latch 或通信状态，都可能出现捕获失败、隐性状态不对称或错误的 Graph 内容。维护者在 [Issue #51 回复](https://github.com/foundry-org/foundry/issues/51#issuecomment-7138383559)提出两条待实现路径：在 SGLang 的 Capture 前显式 prebuild，或由 Foundry 记录并在 LOAD 重建相关分配；还依赖稳定 ABI/torch 原生 CUDAGraph 的工作。**这里失去的是整项冷启动优化的适用性，不是已量化的 token 性能。**

### 4.3 通信优化：真实 LOAD 差额已测，恢复路径待验证

[SGLang `pins.py`](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/python/foundry/integration/sglang/pins.py#L263-L301)强制关闭 Custom AllReduce、NCCL symmetric-memory window、NVLS 和 MSCCL++ 等路径，并把 TP 图内 AllReduce 导向 torch symmetric memory。Custom AllReduce 的图输入/Peer Pointer 注册发生在 `graph_capture()` 退出时；LOAD 只恢复 Graph，不会重做这段副作用，重放 Kernel 会读未重建的 `graph_params` / `rank_data`。[Checklist 的具体说明](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/docs/sglang/graph-state-checklist-sglang.md#L187-L205)

NCCL 的 `NCCL_GRAPH_REGISTER=0`、`NCCL_LOCAL_REGISTER=0` 是另一类：用户 Buffer 的注册由 Host 完成，LOAD 恢复图时并未重做；源码注释记录了 NCCL 2.30 下 DP-attention all-gather 在 bs≥4 曾出现非法地址。[NVLS/cuMem](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/python/foundry/integration/sglang/pins.py#L336-L359)涉及 Foundry VMM 区域未携带的映射标志和多播注册。`NCCL_CUMEM_ENABLE=0` 有 **DeepEP v2 例外**，因为其 NCCL window 需要 cuMem；不能写成所有模式都关闭。DCP push-combine 虽与通用 Custom AR 开关独立，也因自有 `CustomAllReduceV2` 的 CUDA IPC Workspace 被单独关掉。[对应代码](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/python/foundry/integration/sglang/pins.py#L399-L428)

[vLLM TP recipe](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/recipe/vllm/serve_qwen3-1.7b_tp.sh#L56-L72)也禁用 Custom AR，并关闭 FlashInfer AllReduce + RMSNorm Fusion，说明融合 Kernel 的 Workspace 尚无法按此路线恢复。本项目先在 [h20 原生 Custom/NCCL 四臂实验](../experiments/history.md#2026-11-28-h20-sglang-tp2-custom-ar)中测得 Qwen3-32B BF16、TP2、并发 1/8/32 的配对吞吐差异为 +5.3%–9.0%；随后在[原生 Custom/torch symmetric memory 四臂实验](../experiments/history.md#2026-11-29-h20-sglang-tp2-torch-symm)中测得 +6.7%–10.2%。[固定提交的 Foundry SAVE/LOAD 四臂实验](../experiments/2026-11-29-h20-sglang-foundry-tp2.md)进一步直接测得同版本 Custom 相对 LOAD 的 +10.24%/+8.48%/+6.93% 首轮吞吐优势，反向顺序复测仍同向；原生 Symm 与 LOAD 基本重合。两个 TP rank 的 GPU trace 证实 LOAD 派发了 Symm two-shot kernel。并发 8 的严格 token 输出有分歧，故性能差额与功能等价应分别报告。下一步尝试最小的通信资源重建，再验证真实 LOAD 中能否恢复 Custom kernel、完整输出和吞吐。

### 4.4 编译和 Warmup：收益是否丢失取决于执行路径

SGLang 持久化模式 pin `TORCHDYNAMO_DISABLE=1`，因为 SAVE 在 Capture 内执行每种形状的第一次 Forward，torch ≥2.14 的 Dynamo 不接受这时才编译；DeepGEMM 的预编译 sweep 也会在首张图内同步并分配只在 SAVE 出现的 Scratch，故 `SGLANG_JIT_DEEPGEMM_PRECOMPILE=0`。[源码说明](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/python/foundry/integration/sglang/pins.py#L369-L415) 但 SGLang 常见配置本来不开模型级 `torch.compile`，且 DeepGEMM 仍按 shape JIT；两项 pin **不自动意味着稳态 TPOT 下降**。需要指定原生确实利用这些功能的负载。

vLLM 主线走另一种取舍：SAVE 可编译，LOAD 在 `@support_torch_compile` 中令 `do_not_compile=True`，以节省约 2–4 秒的 Dynamo/AOT 缓存加载；已恢复图的 Replay 不调用内层 Forward，因此此路径有合理性。[官方 direct edits](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/docs/vllm/direct-edits.md#L91-L112) 但**未捕获的 Forward**仍可能落到未编译执行路径。用户的[本地实验记录](../strategy/基于%20Foundry%20的%20vLLM%20冷启动加速.md)及公开的[待审 PR #50](https://github.com/foundry-org/foundry/pull/50)显示：Qwen3-32B BF16、TP2、2×H20 的实验中，允许 LOAD 编译后，客户端并发 1/8/32/128 的 TPOT delta 约为 −0.1%/0/−0.1%/−0.1%，但启动至首请求的加速从约 1.60× 降到 1.40×。这说明启动与未捕获路径之间有权衡；该实验还没有证明服务器内部确实出现 mixed prefill/decode step，因而不宜把全部 TPOT 差异直接归因到某一种未捕获路径。

### 4.5 Graph 生命周期、调度和显存：当前主线限制较多

SGLang `Two-Batch Overlap` 因子 micro-batch Graph 和 DeepEP Capture 事件尚未在 Foundry 中验证而被 pin off；这是**未验证所以保守关闭**，不是已证实机制不可能恢复。Memory Saver、Graph Pool Precarve/Borrow、Metadata Glue Graph 分别涉及图内存由外部 allocator 持有、池地址/生命周期不同、第二张 Graph 未被存档。[pin 的原始理由](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/docs/sglang/overview.md#L75-L95) 对 Ember 而言，问题是如何把 Graph Pool/多流/次级 Graph 的所有权、地址和生命周期变成可恢复协议；但尚无可归因的吞吐或显存收益数字。

主线只接受 full decode、full/disabled prefill，默认的 breakable prefill 不被持久化。[官方 `pins.py`](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/python/foundry/integration/sglang/pins.py#L128-L170) [未合并 PR #41](https://github.com/foundry-org/foundry/pull/41)已在特定配置将 breakable 的每个段持久化：Qwen3.5-2B 的 1450 段在 0.057 秒恢复，报告了输出一致性和较短启动时间。这证明**有可行原型**，也说明这项能力可能通过 Foundry + SGLang 增量改造实现，不能直接当作“必须新建 Ember”的论据。原型与当前 rc5 主线仍需 rebase、处理 RNG 和边界条件。

Elastic EP 提供了另一个清楚的“能力被调度生命周期挡住”的例子。[Issue #26](https://github.com/foundry-org/foundry/issues/26)测得在 GB200、Qwen3-30B-A3B、EP2→EP4、52 张 decode 图时，原生扩容中 18.7–20.1 秒耗在所有 Rank 同步重新 Capture；Foundry 当前拒绝该持久化配置。仅让新 Rank LOAD 不够，因为原服务 Rank 仍共同重捕获。[draft PR #42](https://github.com/foundry-org/foundry/pull/42)用一个 archive 跨 Rank/EP 宽度复用，并让服务 Rank 保留已有图，已有正确性验证；但扩容步骤仍有一次被丢弃的 Capture，且尚未测得与 Issue #26 同条件的端到端停顿消除。**可量化的是原生重捕获成本，不是原型已收回了 20 秒。**

### 4.6 只属于启动流水线的负结果

vLLM 的 Foundry 集成曾把 `start_graph_builds()` 放在模型权重加载前，试图重叠图构建与 I/O；[官方文档](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/docs/vllm/overview.md#L33-L39)记载因两者争用 CUDA Driver，整体反而变慢。当前顺序是预分配 → 权重加载/通信初始化 → 异步图构建，与较轻的后续初始化重叠。[执行顺序](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/docs/vllm/hooks.md#L71-L98) 因此“重排初始化”是候选研究题，不能预先假定更深的并行就会缩短关键路径。

## 5. 不应误列为 Ember 可回收收益的事项

1. **FlashInfer V1 tactics 的 12%–17% 历史损失**：已有 rc4 修复；研究意义是“把调优选择显式持久化”的先例。V2 迁移是新的潜在回归，数值需重测。[Issue #25](https://github.com/foundry-org/foundry/issues/25)、[Issue #52](https://github.com/foundry-org/foundry/issues/52)
2. **Foundry 自身的 Graph Restore Replay 缺陷**：PDL Edge 丢失、`cuGraphExecUpdate` 带来的持续 Replay penalty、Batch Size 切换同步等已在 Foundry 侧处理，主要是 Runtime/Driver 问题，不能归为推理框架迫使 Foundry 关闭原生优化。[性能复盘](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/docs/exec-update-penalty.md)、[0.0.3 说明](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/RELEASE.md#foundry-003)
3. **Qwen3.5 GDN CuTe-DSL 每进程重复编译**：官方 [Issue #47](https://github.com/foundry-org/foundry/issues/47)指出该问题原生、SAVE、LOAD 都会付费，主要是 SGLang/FlashInfer 的 JIT 缓存缺口；当前 SGLang warmup 又早于 Foundry 的补丁安装。它可影响 LOAD 的总启动时间，但不应计入“只有 Foundry 兼容性才损失”的性能缺口；优先考虑在 SGLang/FlashInfer 自身修复。
4. **`NVSHMEM_DISABLE_NCCL=1`**：官方说明 DeepEP 低延迟 Kernel 不使用这些每 Team 的 NCCL Communicator，关掉反而省约 2.4 秒 Bootstrap；这是有益的 Pin，不是舍弃收益。[源码理由](https://github.com/foundry-org/foundry/blob/113ca9b5727c879bc572a711b137044a36a688f6/python/foundry/integration/sglang/pins.py#L360-L368)

## 6. 对 Ember 的直接判断与下一步验证

**11 月 29 日 17:30 更新：**通信候选已有[TP2 push](../experiments/2026-11-29-h20-sglang-custom-push.md)与[TP4 表项 pull](../experiments/2026-11-29-h20-sglang-tp4-pull.md)两种资源边界的实际恢复证据。TP2 只需初始化 workspace 与精确准入，不需要输入表；TP4 LOAD 跳过 forward 后缺失本地输入列表，在原生注册位置补回列表、重新建立 IPC/VMM peer 映射即可。TP4 616 个受控请求逐 token/结束原因/形状一致，移除诊断后 LOAD/Symm 相邻吞吐 +2.6%–12.8%。这是同一通信子系统的两个算法案例，**不是多个独立子系统已经验证通用抽象**；也进一步支持先维护成熟框架的小补丁。下方早期“TP4 筛选待做”已由此闭环更新，当前优先收口启动成本与资源契约，再筛选独立 Kernel/Workspace 候选。

目前能严格证明的是：**现有框架存在隐式的 Kernel 选择、Workspace、通信注册、Graph Pool 和调度生命周期；Foundry 为保持 SAVE/LOAD 正确性，确实关闭或绕开了其中一部分路径。** 已量化的 FlashInfer Autotune V1 历史损失由增量修复找回；新的 SGLang TP2 直接对照证明 Custom 通信相对真实 LOAD 在指定负载有稳定吞吐优势，且 LOAD 的稳态表现接近原生 Symm。多流/图池的收益仍缺测量；当前数据也不证明 Ember 自身比成熟框架更快，或必须新建推理框架。

建议按以下顺序建立实验闭环；每项先问“已有框架能否局部修复”，再决定是否值得 Ember 重做抽象：

| 优先级 | 最小实验 | 关键对照与判据 | 可能需要的共设计抽象 |
|---|---|---|---|
| 1. 通信 | TP2 push 受控验收和最小集成已完成；下一候选先筛选 TP4 原生 Custom/Symm 收益与真实派发 | 原生确有收益才测真实 LOAD；区分 push、multicast、输入指针表 pull，不预设需要 sidecar | 按算法声明与核验通信资源；只有现有路径不能重建时才增加恢复机制 |
| 2. Kernel/Workspace | 在 Issue #51 模型上复现失败；测试 Capture 前显式 prebuild，再测 V2 tactics 有/无时的实际吞吐 | 恢复正确性、SAVE/LOAD 地址一致、tactic 一致；若 prebuild 或缓存 API 小改动即可解决，优先 upstream | `prepare → capture → restore` 生命周期，显式 Kernel tactic 与 Workspace 所有权 |
| 3. 编译路径 | 对用户 TP2 配置构造服务器内可确认的纯 Decode、纯 Prefill、混合 step，比较 LOAD 编译开/关 | 同时记录 init→health、init→首请求、TPOT/TTFT；区分 Graph Replay 与 Uncaptured Forward | 按执行路径配置编译，而非全局开关 |
| 4. 多图与调度 | 逐一开启 TBO、Metadata Glue、Graph Pool 和 Breakable Prefill，先做正确性/地址检查，再量化 | 若只需扩展持久化的 Graph 集合/Host 状态，优先维护现有集成；若各路径反复要求重构同一生命周期，再考虑 Ember | 多 Graph/多流资源所有权和调度器到 Graph Runtime 的显式协议 |
| 5. Elastic EP | 对 PR #42 使用 Issue #26 的同一扩容计时点与 52 图负载 | 必须测“扩容请求→新世界可服务”及服务暂停，而不只测 Graph Restore 秒数；区分旧 Rank、Joiner、通信同步 | 拓扑版本化 Archive、Rank Binding、运行中 Graph 切换 |

**研究决策点：**若多项高收益限制能通过较小的 Foundry/SGLang/vLLM 修复解决，Ember 应收缩为复用这些机制的实验框架或特定方向；若通信、Kernel 状态和调度的恢复协议在多个独立场景持续要求修改框架核心生命周期，才有足够理由投入 Persistence-native 推理框架。论文中的跨 Rank Sharing 可作为独立能力线推进，但不应替代上述性能损失证据。

### 11 月 29 日 16:00：分歧诊断后的判断更新

[流式采样前诊断](../experiments/history.md#2026-11-29-h20-sglang-push-output-diagnostic)在原生 Custom 和 LOAD 中同时复现第 26 token 分歧，全部 12,288 个输出 token 与真实 argmax 对齐。首轮两臂序列与计数相同；序列变化与 prefill 分组相关，首次分歧候选为并列或相差 0.125。尚无 LOAD 独有错误的证据，但同步观测会改变时序，固定调度、多 prompt 验收仍必要。已加入 LOAD replay 前的 rank/slot/epoch/stride 校验并通过独立进程短验收；这是固定 push 配置的防护边界，不是通用通信状态恢复方案。
