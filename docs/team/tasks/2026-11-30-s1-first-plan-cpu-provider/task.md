# S1：batch1 首次 FlashInfer plan 的隔离 CPU 实现切片

- 状态：两项 P1 修复并通过独立 CPU 复核；仍缺真实资源前置，不得进入已冻结的 GPU smoke。
- 主 Agent：当前会话；Framework 专家独占实现，Reviewer 后续独立审查。专家不得继续委派。
- 目标贡献：在固定 SGLang fork 的 graph 63 静态 runner 上增加显式、只覆盖 batch1 的首次 plan 入口，使真实设备实验能够逐项验证输入播种、plan、fast replan 和 stream 完成。此切片不宣称全图绑定或模型收益，也不在正常 startup 自动调用。
- 工作位置：本地新 `experiments/results/h20-2026-11-30-s1-first-plan-cpu-provider/source/` 隔离副本。已取回的固定 fork `b8eab207d843333be3a5a6739678dd59fe47e89a` 相关只读源码快照位于 `experiments/results/h20-2026-11-30-s0-binding-evidence/server-overlay-audit/`，按既有 overlay 审计它们仅与 HEAD 有 CRLF 差异；叠加本地已审查的 `startup-optin.patch`，SHA256 `96b47ffc6dd62e6e2f321e0de752c0ac26c7ce0704bb2bae003c3c7143652de8`。没有当前任务的 SSH 批准，不在服务器建立 clone 或写入。不得改 smoke clone、原固定 fork或其他工作树；现有 dirty/untracked 文件全部保留。
- 必读：`AGENTS.md`、`docs/team/{README,project,status,interfaces}.md`、[Framework 首次 plan 合同](../2026-11-30-s1-first-plan-framework-contract/framework-report.md)、[Researcher 来源核验](../2026-11-30-s1-flashinfer-plan-provider/researcher-report.md)、[静态 startup 审查](../2026-11-30-s1-graph63-startup-smoke-entry/reviewer-report.md)、固定 fork 对应源码。安装 FlashInfer 0.7.4 的 `decode.py` 本地 SHA256 为 `38fecaeff6eef57b2ea48fb8fe0bc06069970999c2edf34b1487ca0fc35edae3`。
- 集成版本：上述固定 fork commit 加三文件 opt-in 补丁；Qualified Foundry v2 so `49df293aad18ba68e16fc9094babf0e8b221e8e38b76f43d8d335cdda0443310`，但本任务不调用。旧环境自带 so 不是该构建。旧实验静态 marker 不证明 plan Ready。
- 可写白名单：仅本地新 `experiments/results/h20-2026-11-30-s1-first-plan-cpu-provider/` 中候选副本、补丁与版本证据，本地新 `tests/test_graph63_first_plan_provider.py`、本任务 `framework-report.md`。候选补丁原则上只改 `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py`；为修复 Reviewer 已证实的全局 override 异常污染，可在**本地隔离副本**中另外改 `python/sglang/srt/layers/attention/flashinfer_backend.py` 的精确 try/finally 清理及对应 CPU 负例，其他跨文件改动需报告。不得修改固定 smoke/manifest/驱动、canonical 文档或其他任务报告。Framework 是这些文件唯一写入者；共享工作区可能有其他 Agent 编辑，不能回退。
- 实现边界：入口只对固定 graph 63 static owner、batch1、无活请求且独占资源 lease 被真实调用方证明时可用；播种当前 buffers、在实际 CUDA capture 外沿既有 context 调用首次 `init_forward_metadata_out_graph(..., in_capture=True)`，核对同一 wrapper/缓冲区的首次 plan 与 fast replan，形成包含 owner/generation、storage、stream 和完成事件的候选 receipt。条件不能从 marker 或空 wrapper 推断。若独占 lease/首次 workspace 零初始化没有可用真实回执，入口必须 fail closed 或保持未接线，不能用布尔假声明绕过。不得执行模型完整 capture/forward，不得读取 rank 自身节点归档，不接正常 startup。
- 验收：本地候选 patch 仅修改上述 decode runner 单文件；在已取回固定源码快照+startup 补丁上重放，若快照不足则明确标识未验。CPU AST/fake 测试证明固定 gate、播种→首次 plan→replan→完成顺序、异常不发布 receipt、owner/stream/storage 换代拒绝、实际 capture 标志拒绝、未接线默认路径不变。若真实框架无法在无 GPU 下证明 lease/零化，明确留作 GPU 前置阻断，不造可用 receipt。`py_compile`、补丁检查、目标测试通过；不运行 GPU。
- 假设/反证：源码接缝可以在完整 `torch.cuda.graph` 外单独表达。若必须调用完整 forward/capture 或旧 rank 归档才能成立，停止此路径并写报告。GPU 行为、模型正确性和收益均另设实验。
- 预算/停止：仅本地有界 CPU 代码/测试；不使用 SSH/GPU、不启动模型、不碰已有预约。首次 SSH 请求已被 auto-review 以任务禁止 SSH/GPU 为由拒绝，故本任务不重试。若需跨文件修改或无法安全表达真实 lease，先报告最小缺口，不扩大实现。实现后由主 Agent 安排独立审查，报告按模板只写本任务文档并返回简短摘要。

## 首审后修复范围

[Reviewer 报告](reviewer-report.md)以真实 CPU fake 复现：`require_first_plan_resources` 返回惰性 `@contextmanager` 时，锁内仅调用 factory 不会执行资源/epoch 复查，fast replan 后换代仍返回 probe；独占 manager 的 `__exit__` 在 plan/replan 后抛错时，worker poisoned 标志未置位。Framework 在既定本地隔离源/测试/补丁/报告白名单内修复：定义锁内同步 `assert_current` 或等价真实执行的检查，并补惰性 manager 负例；把整个独占 context 退出纳入异常路径，任何已开始的计划失败都置 poisoned，补 `__exit__` 负例。若仍没有普通 serving 的 poisoned 停用钩子，报告保留上线阻断；本任务不擅自接正常 startup。补丁身份与重放证据随修复更新。Reviewer 再独立复核。

## 主 Agent 验收记录

Framework [修复报告](framework-report.md)记录本地隔离两文件 patch SHA256 `2d9ad82a7fd5cd0e7b0f50593f8a94eac7e1eeebd8c2e9c4fde83c63dbcd7a53`；我复跑 13 项 CPU 测试与哈希核对。[Reviewer 复核](reviewer-report.md)重现旧惰性 manager/退出异常反例后确认新版拒绝，并核对本地重放。仅接受 CPU 控制流与异常清理；真实 `graph63_owner_manager`、同 storage float workspace 零化/完成回执、普通 serving 的 poisoned 停用入口及服务器/GPU 行为均未实现。原固定 fork和已冻结 smoke 未改。
