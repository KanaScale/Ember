window.EMBER_DATA = {
  updated: "2026-11-28",
  repository: "https://github.com/KanaScale/Ember",
  sourceRoot: "https://github.com/KanaScale/Ember/blob/codex/chunk-prefill/",
  experiments: [
    {
      id: "smoke", date: "2026-11-27", status: "已验证", type: "功能验收",
      title: "SAVE → 新进程 LOAD → HTTP Serving",
      summary: "H20、Qwen3-1.7B BF16：eager、原生 Graph、Foundry SAVE/LOAD 的短 prompt 输出与 Hugging Face 参考 token 一致；LOAD 后 HTTP 生成通过。",
      boundary: "验证功能路径；尚未证明冷启动加速。",
      source: "docs/experiments/2026-11-27-h20-smoke.md"
    },
    {
      id: "batch", date: "2026-11-27", status: "已验证", type: "功能验收",
      title: "Continuous batching 与 Graph bucket 1/2/4",
      summary: "四路 HTTP 请求实际形成 batch 4；Foundry LOAD 恢复三张 Decode Graph 并 replay，结束后 KV blocks 归还。",
      boundary: "尚未测量吞吐或延迟分布。",
      source: "docs/experiments/2026-11-27-h20-batch.md"
    },
    {
      id: "decode", date: "2026-11-27", status: "已验证", type: "功能验收",
      title: "FlashInfer decode 持久化路径",
      summary: "FlashInfer paged KV decode 已在 eager、原生 Graph、Foundry SAVE/LOAD 和 HTTP 路径完成输出验收。",
      boundary: "资源与 metadata 在 replay 前显式准备；尚未证明性能收益。",
      source: "docs/experiments/2026-11-27-h20-flashinfer.md"
    },
    {
      id: "chunk", date: "2026-11-27", status: "已验证", type: "功能与配对测量",
      title: "PyTorch chunked prefill：正确性与混合请求",
      summary: "16-token chunk 的跨页、SAVE/LOAD 和 LOAD→HTTP 并发路径通过；长短请求配对中，短请求完成时间高于整段 prefill。",
      boundary: "交错执行成立，延迟收益未获验证。",
      source: "docs/experiments/2026-11-27-h20-chunk-prefill.md"
    },
    {
      id: "stagger", date: "2026-11-28", status: "已记录", type: "三组配对",
      title: "10 ms 错峰长短请求",
      summary: "三组 full 与 16-token chunk 配对：长请求 TTFT 中位数约 17.8 → 135.3 ms，短请求 TTFT 约 24.9 → 25.2 ms，短请求完成时间约 150.8 → 217.3 ms。",
      boundary: "当前负载下，chunk 没有稳定的短请求 TTFT 收益，完整响应更慢。",
      source: "docs/experiments/2026-11-28-h20-mixed-prefill-stagger.md"
    },
    {
      id: "cost", date: "2026-11-28", status: "已记录", type: "诊断计时",
      title: "Prefill / decode 分段成本",
      summary: "同步 forward 计时中，full 的 2 次 prefill 合计约 42 ms；chunk 的 5 次合计约 96.4 ms。",
      boundary: "同步改变运行时序；只用于定位多次整模型 forward 的成本，不能当作端到端服务延迟。",
      source: "docs/experiments/2026-11-28-h20-prefill-stage-cost.md"
    },
    {
      id: "paged", date: "2026-11-28", status: "进行中", type: "可选算子路径",
      title: "FlashInfer 分页 chunk prefill",
      summary: "跨页、batch、eager、原生 Graph、Foundry SAVE/LOAD 输出验收通过。单组错峰配对中，chunk 的长请求 TTFT 与短请求完成时间仍高于 full。",
      boundary: "同卡多组 PyTorch/FlashInfer 配对及分页路径 LOAD→HTTP 尚待验证；目前不作为默认 prefill。",
      source: "docs/experiments/2026-11-28-h20-paged-prefill.md"
    },
    {
      id: "fork", date: "2026-11-28", status: "进行中", type: "基线准备",
      title: "Foundry-vLLM 隔离基线",
      summary: "已建立干净的 Foundry fork worktree，流式入口支持 10 ms 错峰并记录实际导入路径。",
      boundary: "隔离 worktree 尚未运行 GPU 配对；它不是上游 vLLM，跨框架 TTFT 计时边界也不同。",
      source: "docs/experiments/2026-11-28-h20-vllm-clean-prep.md"
    }
  ],
  questions: [
    {
      id: "compat", status: "进行中", title: "持久化原生执行模型能恢复哪些兼容性损失？",
      summary: "定位 Foundry 与成熟推理框架集成时被关闭、绕开或难以发挥的优化，再比较局部修复与 Ember × Foundry 协同设计。",
      boundary: "新框架的必要性尚未单独得到证明。",
      source: "docs/research/Foundry_框架兼容性损失与Ember机会_证据梳理.md"
    },
    {
      id: "startup", status: "待验证", title: "Graph Restore、权重加载和 Kernel 初始化如何安排？",
      summary: "拆分启动关键路径并测量资源准备、restore/build 与 I/O，检验更细的流水线是否有效。",
      boundary: "直接前移 Graph 构建可能造成 CUDA driver 争用。",
      source: "docs/strategy/基于 Foundry 的 vLLM 冷启动加速.md"
    },
    {
      id: "prefill", status: "进行中", title: "Chunked prefill 的额外开销来自哪里？",
      summary: "现有同步诊断指向多次独立整模型 forward；下一步同卡拆分页表、CPU 张量构造与 FlashInfer plan 成本。",
      boundary: "尚未确定优化 metadata、合并 forward 或复用成熟框架何者更合适。",
      source: "docs/strategy/framework-reuse-plan.md"
    },
    {
      id: "rank", status: "待验证", title: "跨 Rank Graph Template 能否减少重复 Capture？",
      summary: "在单 GPU 纵向路径之后，再用 TP=2、通信资源重建与 Rank-specific 状态检验跨 Rank 共享。",
      boundary: "仍属后续方向；当前没有跨 Rank 实验结论。",
      source: "docs/strategy/ember-co-design-roadmap.md"
    }
  ],
  mechanisms: [
    {
      id: "lifecycle", stage: "P0", title: "资源生命周期契约",
      summary: "把稳定地址、长期存活的 Graph 输入和 workspace 与动态请求状态分开；在 SAVE/LOAD 前后明确 materialize 顺序。",
      source: "docs/strategy/ember-co-design-roadmap.md"
    },
    {
      id: "restore", stage: "P0", title: "Restore 作为执行分支",
      summary: "服务就绪前恢复 Graph，不重新 capture；对静态 GPU 地址和配置进行校验。",
      source: "docs/strategy/ember-prototype-execution-plan.md"
    },
    {
      id: "scheduler", stage: "P1", title: "调度与 Graph 的边界",
      summary: "对照 token-budget 调度、KV 准入和混合 prefill/decode，只在持久化约束需要时添加 Ember 适配层。",
      source: "docs/strategy/framework-reuse-plan.md"
    },
    {
      id: "attention", stage: "P1", title: "分页 Attention 的资源准备",
      summary: "decode 的 FlashInfer workspace、plan 与 metadata 显式准备；分页 chunk 路径单独维护未捕获 workspace。",
      source: "docs/experiments/2026-11-28-h20-paged-prefill.md"
    },
    {
      id: "sharing", stage: "P1", title: "跨 Rank Template 候选",
      summary: "研究共享 Graph 模板减少重复 Capture 的可行性，先验证通信和 rank-specific 状态。",
      source: "docs/strategy/ember-co-design-roadmap.md"
    }
  ],
  decisions: [
    {
      id: "scope", date: "2026-11-27", title: "首条路径聚焦单 GPU Qwen3 Dense",
      summary: "先验证分页 KV、Decode Graph、SAVE → 独立进程 LOAD → HTTP Serving。TP/EP、MoE 与跨 Rank Template 留给后续证据驱动阶段。",
      source: "docs/strategy/ember-co-design-roadmap.md"
    },
    {
      id: "position", date: "2026-11-27", title: "Framework × Runtime Co-design",
      summary: "以 CUDA Graph Persistence & Restore 为原生约束，研究兼容性损失与可恢复的优化；跨 Rank Sharing 是方向之一。",
      source: "docs/strategy/Ember_研究定位与Co-design核心共识.md"
    },
    {
      id: "reuse", date: "2026-11-28", title: "优先评估成熟框架机制复用",
      summary: "先用 vLLM / SGLang 建立匹配基线，再决定复用调度、KV 管理和算子路径的最小单元。保留 Ember 的持久化资源与归档验证边界。",
      source: "docs/strategy/framework-reuse-plan.md"
    }
  ]
};
