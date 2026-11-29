window.EMBER_DATA = {
  updated: "2026-11-29",
  repository: "https://github.com/KanaScale/Ember",
  sourceRoot: "https://github.com/KanaScale/Ember/blob/main/",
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
      id: "paged", date: "2026-11-28", status: "已验证", type: "功能与配对测量",
      title: "FlashInfer 分页 chunk prefill",
      summary: "跨页、batch、eager、原生 Graph、Foundry SAVE/LOAD 与 LOAD→HTTP 输出验收通过；同卡配对改善部分时间，但没有稳定消除多次整模型 forward 的成本。",
      boundary: "FlashInfer plan 和页表准备并非主要瓶颈；尚未证明稳定的端到端收益。",
      source: "docs/experiments/2026-11-28-h20-paged-prefill.md"
    },
    {
      id: "fork", date: "2026-11-28", status: "已记录", type: "隔离基线",
      title: "Foundry-vLLM 隔离基线",
      summary: "在干净的 Foundry-vLLM fork worktree 上完成三轮 Qwen3-1.7B 流式运行，核对导入路径与完整输出。",
      boundary: "Python 源码隔离，但引用同提交的预编译组件；这不是上游 vLLM，也不能与经 SSH 转发的 HTTP 计时直接排名。",
      source: "docs/experiments/2026-11-28-h20-vllm-clean-baseline.md"
    },
    {
      id: "local-timing", date: "2026-11-28", status: "已定位", type: "计时边界",
      title: "服务器同机 SSE 计时",
      summary: "Windows 经 SSH 转发时 SSE 事件会成批到达；h20 同机客户端与 Ember 内部 /profile 通常仅差约 1–2 ms。",
      boundary: "此前跨框架的转发计时只用于协议与输出核对；性能判断需在服务同机记录时间戳。",
      source: "docs/experiments/2026-11-28-h20-ember-http-streaming.md"
    },
    {
      id: "tp2-nccl", date: "2026-11-28", status: "已测原生", type: "TP2 通信筛选",
      title: "SGLang Custom AllReduce 与 NCCL",
      summary: "Qwen3-32B BF16、TP2、并发 1/8/32 的四臂交替测量中，Custom 输出吞吐在两次相邻配对均高于强制 NCCL；双 rank trace 确认通信内核切换。",
      boundary: "这是原生 SGLang 0.5.23 的筛选，不是 Foundry LOAD 的性能损失；并发 8 的精确输出尚有分歧。",
      source: "docs/experiments/2026-11-28-h20-sglang-tp2-custom-ar.md"
    },
    {
      id: "tp2-symm", date: "2026-11-29", status: "已测原生", type: "TP2 通信筛选",
      title: "SGLang Custom 与 torch symmetric memory",
      summary: "同配置四臂交替测量中，Custom 对实际派发的 symmetric memory 路径有约 6.7%–10.2% 的相邻配对吞吐优势；双 rank trace 确认 one-shot 与 two-shot 内核切换。",
      boundary: "这是旧版原生筛选；后续已用固定版本实测 Foundry SAVE/LOAD。严格逐请求 token 等价仍未通过。",
      source: "docs/experiments/2026-11-29-h20-sglang-tp2-torch-symm.md"
    },
    {
      id: "tp2-foundry", date: "2026-11-29", status: "已测 LOAD", type: "TP2 兼容性损失",
      title: "SGLang TP2 Foundry SAVE/LOAD 直接对照",
      summary: "Qwen3-32B BF16、同版本四臂同机计时：原生 Custom 相对真实 LOAD 在并发 1/8/32 下的吞吐优势为 +10.24%/+8.48%/+6.93%；反向顺序复测仍同向。LOAD 与原生 Symm 仅差约 0.1%–0.2%。",
      boundary: "双 rank trace 确认 LOAD 使用 Symm two-shot kernel；严格 token 等价未通过，尚未恢复 Custom，也不能宣称 Ember 已加速。",
      source: "docs/experiments/2026-11-29-h20-sglang-foundry-tp2.md"
    }
  ],
  questions: [
    {
      id: "compat", status: "进行中", title: "持久化原生执行模型能恢复哪些兼容性损失？",
      summary: "同版本的原生 Custom、原生 Symm、Foundry SAVE/LOAD 已完成真实对照；Custom 相对 LOAD 的吞吐优势在三种并发下均成立。下一步尝试最小 IPC/通信资源重建。",
      boundary: "严格 token 等价未通过；当前结果只定位通信替代路径的损失，新框架的必要性尚未得到证明。",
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
      summary: "同步诊断与同卡配对指向多次独立整模型 forward；五次 FlashInfer plan 约 0.94 ms，页表与 CPU 张量约 0.08 ms。",
      boundary: "需直接核对成熟框架真正的混合 forward 次数，再决定是否在 Ember 实现。",
      source: "docs/strategy/framework-reuse-plan.md"
    },
    {
      id: "rank", status: "待验证", title: "跨 Rank Graph Template 能否减少重复 Capture？",
      summary: "在单 GPU 纵向路径之后，再用 TP=2、通信资源重建与 Rank-specific 状态检验跨 Rank 共享。",
      boundary: "TP2 通信路径已有原生实验，跨 Rank Graph Template 仍无实验结论。",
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
      summary: "先测原生优化开/关的收益，再比较 Foundry 集成与最小修复；若成熟框架能恢复收益，就复用现有机制。",
      source: "docs/strategy/framework-reuse-plan.md"
    },
    {
      id: "timing", date: "2026-11-28", title: "性能计时固定在服务器同机",
      summary: "在 h20 运行计时脚本，保存原始结果，结束后再传文件；SSH 转发链路不进入 TTFT 或 token 间隔。",
      source: "experiments/README.md"
    },
    {
      id: "tp2-next", date: "2026-11-29", title: "优先验证通信资源的最小重建",
      summary: "真实 Foundry LOAD 的 TP2 吞吐与原生 Symm 接近；先在现有集成中恢复 Custom AllReduce 的资源生命周期，再决定是否扩建 Ember 核心。",
      source: "docs/strategy/ember-prototype-execution-plan.md"
    }
  ]
};
