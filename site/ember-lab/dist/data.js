window.EMBER_DATA = {
  updated: "2026-12-01",
  repository: "https://github.com/KanaScale/Ember",
  sourceRoot: "https://github.com/KanaScale/Ember/blob/main/",
  sourceOverrides: {
    "docs/experiments/2026-12-01-graph63-current-native.md": "https://github.com/KanaScale/Ember/blob/8ffca48648165430a7cea6e227462f992c00a1a2/docs/experiments/2026-12-01-graph63-current-native.md",
    "docs/experiments/2026-12-01-graph63-sharedpath-throughput.md": "https://github.com/KanaScale/Ember/blob/8ffca48648165430a7cea6e227462f992c00a1a2/docs/experiments/2026-12-01-graph63-sharedpath-throughput.md",
    "docs/experiments/2026-12-01-all-graph-call-trace.md": "https://github.com/KanaScale/Ember/blob/8ffca48648165430a7cea6e227462f992c00a1a2/docs/experiments/2026-12-01-all-graph-call-trace.md"
  },
  experiments: [
    {
      id: "smoke", date: "2026-11-27", status: "已验证", type: "功能验收",
      title: "SAVE → 新进程 LOAD → HTTP Serving",
      summary: "H20、Qwen3-1.7B BF16：eager、原生 Graph、Foundry SAVE/LOAD 的短 prompt 输出与 Hugging Face 参考 token 一致；LOAD 后 HTTP 生成通过。",
      boundary: "验证功能路径；尚未证明冷启动加速。",
      source: "docs/experiments/2026-11-27-h20-smoke.md"
    },
    {
      id: "paged", date: "2026-11-28", status: "已验证", type: "功能与配对测量",
      title: "FlashInfer 分页 chunk prefill",
      summary: "跨页、batch、eager、原生 Graph、Foundry SAVE/LOAD 与 LOAD→HTTP 输出验收通过；同卡配对改善部分时间，但没有稳定消除多次整模型 forward 的成本。",
      boundary: "FlashInfer plan 和页表准备并非主要瓶颈；尚未证明稳定的端到端收益。",
      source: "docs/experiments/2026-11-28-h20-paged-prefill.md"
    },
    {
      id: "tp2-foundry", date: "2026-11-29", status: "已测 LOAD", type: "TP2 兼容性损失",
      title: "SGLang TP2 Foundry SAVE/LOAD 直接对照",
      summary: "Qwen3-32B BF16、同版本四臂同机计时：原生 Custom 相对真实 LOAD 在并发 1/8/32 下的吞吐优势为 +10.24%/+8.48%/+6.93%；反向顺序复测仍同向。LOAD 与原生 Symm 仅差约 0.1%–0.2%。",
      boundary: "这是修复前的基线：LOAD 使用 Symm two-shot kernel。后续 push 原型已收回该负载的大部分差距；不能把它写成 Ember 引擎整体加速。",
      source: "docs/experiments/2026-11-29-h20-sglang-foundry-tp2.md"
    },
    {
      id: "tp2-push", date: "2026-11-29", status: "局部已恢复", type: "最小兼容修复",
      title: "恢复 Custom push：收回通信替代成本",
      summary: "隔离环境中，Foundry LOAD 相对 Symm 的配对吞吐提高约 6.8%–10.3%，与原生 Custom 相差不到 0.8%。8,256 个 push 节点的 slot/epoch 与独立 LOAD 的 workspace 一致。",
      boundary: "固定版本、H20 TP2、Qwen3-32B BF16 的局部结果；尚未证明冷启动收益，也不代表任意 Custom AllReduce 都能恢复。",
      source: "docs/experiments/2026-11-29-h20-sglang-custom-push.md"
    },
    {
      id: "push-controlled", date: "2026-11-29", status: "受控已验证", type: "严格配对验收",
      title: "多 prompt、batch 32 与 EOS 缩批通过",
      summary: "核心矩阵中原生/SAVE/LOAD 各 218 个请求完整输出一致；边界矩阵原生/LOAD 另各 144 个请求一致，包含 batch 32 与 EOS 后 batch 8→5 的 Graph 切换。",
      boundary: "完整 token、结束原因和实际执行形状均配对；仅限固定 H20 TP2、Qwen3-32B BF16 与软件版本，不等于任意异步调度下 bitwise 一致。",
      source: "docs/experiments/2026-11-29-h20-sglang-push-controlled.md"
    },
    {
      id: "tp4-pull", date: "2026-11-29", status: "受控已验证", type: "恢复与性能闭环",
      title: "TP4 pull：重建每 rank 的 3,354 行输入表",
      summary: "616 个请求、36,200 个 token 完整配对一致，含 64→38 Graph 切换。无诊断 LOAD 对 Symm 吞吐提升 2.6%–12.8%，四 rank 派发与原生一致。",
      boundary: "并发 1/32 接近原生 Custom；64 仍低约 1.0%–2.6%。不宣称完全收回、通用兼容或冷启动收益。",
      source: "docs/experiments/2026-11-29-h20-sglang-tp4-pull.md"
    },
    {
      id: "rank-structure", date: "2026-11-29", status: "CPU 审计完成", type: "共享候选筛选",
      title: "四 rank 依赖结构相同，绑定不能直接互换",
      summary: "每 rank 64 张图、72,067 条依赖边逐项一致，含 PDL 端口和类型；embedding / all-gather 的二进制身份及大量参数仍随 rank 改变。",
      boundary: "832.57 MiB 归档按完整文件去重仅 0.064%；未证明 I/O 或构建瓶颈，不实现直接共享 rank 0 归档。",
      source: "docs/experiments/2026-11-29-h20-tp4-rank-structure.md"
    },
    {
      id: "graph63-native", date: "2026-12-01", status: "固定配置已验证", type: "当前 rank 全图重建",
      title: "Graph 63：四 rank 当前参数独立建图",
      summary: "Qwen3-32B BF16 TP4 的四个 rank 各自准备当前函数、activation、attention 与通信参数，生成 1,095 节点 native 图；单次 replay 的 logits 与同 rank eager 逐元素一致，完整 decode capture 计数均为 0。",
      boundary: "只验固定 batch 1 图和受控输出；目标 rank 完整归档读取尚未做系统调用追踪，64 图与一般 serving 生命周期未验收。",
      source: "docs/experiments/2026-12-01-graph63-current-native.md"
    },
    {
      id: "graph63-attribution", date: "2026-12-01", status: "已归因", type: "同通信性能对照",
      title: "Graph 63：稳态收益来自通信恢复",
      summary: "同二进制、同服务入口、同 Custom AllReduce 下，模板重建与完整 capture 的服务吞吐为 116.665 与 116.216 token/s，CUDA event replay 为 7.293 与 7.297 ms；固定负载基本持平。",
      boundary: "先前约 13.67% 的差距主要来自普通 capture 改用 Torch symmetric memory，不能归给模板；当前图仍未取得净启动收益。",
      source: "docs/experiments/2026-12-01-graph63-sharedpath-throughput.md"
    },
    {
      id: "all-graph-trace", date: "2026-12-01", status: "代表 rank 已验证", type: "多图扩展前置证据",
      title: "Batch 2/8/39/64：调用归属已闭合",
      summary: "代表 rank 的四类边界图完成逐节点调用映射；四 rank 的完整 SAVE 受控输出 308 请求、18,100 token 与参考一致。batch 2 当前参数接缝只有 CPU 证据。",
      boundary: "代表 rank 的 SAVE 不是目标 rank 重建；新增图的 native 构建、模型输出和 64 图净收益均未验证。",
      source: "docs/experiments/2026-12-01-all-graph-call-trace.md"
    }
  ],
  questions: [
    {
      id: "compile", status: "功能已通过", title: "LOAD 的编译开关是否拖慢未捕获 forward？",
      summary: "原生 mixed forward 的编译优势已定位；补齐第二阶段 SAVE 后，编译 LOAD 完整输出与执行形状验收通过。",
      boundary: "下一步如继续，应在合规归档上做同图、同形状的开关对照；当前尚无服务性能恢复结论。",
      source: "docs/experiments/2026-11-29-h20-vllm-two-pass.md"
    },
    {
      id: "compat", status: "进行中", title: "持久化原生执行模型能恢复哪些兼容性损失？",
      summary: "TP2 push 只需初始化 workspace；TP4 表项 pull 需要补回输入注册列表并重建 peer 映射。两条路径已找回局部吞吐；TP4 热缓存重启仍保留约 1.25× 的首请求完成优势。",
      boundary: "两个算法仍属同一通信子系统；支持最小集成修复，尚不足以证明通用抽象或必须新建推理框架。",
      source: "docs/research/Foundry_框架兼容性损失与Ember机会_证据梳理.md"
    },
    {
      id: "startup", status: "已测重启", title: "恢复通信后，启动优势是否保留？",
      summary: "TP4 六次交替重启中，恢复 LOAD 至首请求完成中位数 35.06 s，原生 43.70 s；比未修复 LOAD 多约 1.07 s。已单列归档检查和输入注册成本。",
      boundary: "每模式两次，权重和缓存已存在；不是受控冷存储启动，也没有验证更深的初始化流水线。",
      source: "docs/experiments/2026-11-29-h20-sglang-tp4-pull.md"
    },
    {
      id: "prefill", status: "进行中", title: "Chunked prefill 的额外开销来自哪里？",
      summary: "同步诊断与同卡配对指向多次独立整模型 forward；五次 FlashInfer plan 约 0.94 ms，页表与 CPU 张量约 0.08 ms。",
      boundary: "vLLM 已观察到真实 mixed 1+63、1+63、1+2；这不等于 Ember 已实现混合执行，也不自动证明持久化收益。",
      source: "docs/experiments/2026-11-29-h20-vllm-compile-boundary.md"
    },
    {
      id: "rank", status: "固定图已验证", title: "跨 Rank Graph Template 能否减少重复 Capture？",
      summary: "Graph 63 的四 rank 当前参数独立建图和受控输出已通过；同通信对照显示稳态基本持平，启动尚无净收益。",
      boundary: "只有固定 batch 1 图完成；其余图、完整 serving 生命周期和相同覆盖范围的端到端收益仍待验证。",
      source: "docs/experiments/2026-12-01-graph63-sharedpath-throughput.md"
    }
  ],
  mechanisms: [
    {
      id: "pull-registration", stage: "实验实现", title: "在原生注册位置重建输入表",
      summary: "SAVE 保留本地输入地址、尺寸和顺序；LOAD 检查空表与归档，再调用原生 IPC/VMM 注册获取新句柄和 peer 映射。replay 不增加 Python 层。",
      boundary: "固定 BF16 TP4 的表项 pull；不保存旧进程 IPC 句柄，也不代表 multicast Graph 已恢复。",
      source: "docs/experiments/2026-11-29-h20-sglang-tp4-pull.md"
    },
    {
      id: "push-guard", stage: "实验实现", title: "Push-only 捕获与恢复检查",
      summary: "捕获前拒绝未验证的算法、dtype 和通信回退，LOAD 前核对归档与实际 workspace。安装和回滚均校验原始源码，默认行为保持不变。",
      boundary: "固定版本的 TP2 实验集成；不是任意 CUDA Graph 的通信依赖分析器。",
      source: "docs/experiments/sglang-custom-push-integration.md"
    },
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
      id: "sharing", stage: "固定图已实现", title: "跨 Rank Template 候选",
      summary: "Graph 63 使用代表结构和各 rank 当前参数构建 native 图；其他图按调用来源与资源类别继续扩展。",
      source: "docs/experiments/2026-12-01-graph63-current-native.md"
    }
  ],
  decisions: [
    {
      id: "exec-default", date: "2026-11-29", title: "复用已验收的上游 Graph 执行策略",
      summary: "新版默认独立 executable 已通过小图与整模型诊断，停止专用切换缓存。编译 LOAD 也在补齐上游必需 SAVE 阶段后通过，不重复建设已有能力。",
      source: "docs/strategy/ember-prototype-execution-plan.md"
    },
    {
      id: "candidate-gate", date: "2026-11-29", title: "上游已修复或原生收益不足时停止扩建",
      summary: "旧捕获错误由上游解决，停止专用补丁；V2 cuBLAS 筛选收益不足，停止该负载适配。保留可复现边界，继续有新证据的候选。",
      source: "docs/strategy/ember-prototype-execution-plan.md"
    },
    {
      id: "tp4-close", date: "2026-11-29", title: "通信闭环后停止同负载吞吐扫描",
      summary: "TP2 无需输入表，TP4 必须重建注册：按真实资源依赖处理。当前收口启动代价与最小集成，再筛选独立子系统，不先扩建通用管理器。",
      source: "docs/strategy/ember-prototype-execution-plan.md"
    },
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
      id: "tp2-next", date: "2026-11-29", title: "TP2 首轮：先量化通信替代成本",
      summary: "真实 Foundry LOAD 的 TP2 吞吐与原生 Symm 接近；先在成熟框架集成中尝试最小修复，再决定是否扩建 Ember 核心。",
      source: "docs/strategy/ember-prototype-execution-plan.md"
    },
    {
      id: "push-boundary", date: "2026-11-29", title: "按实际算法限定持久化兼容范围",
      summary: "源码与归档证明当前 one-shot push 不依赖输入指针表，停止 sidecar 预设。先核验 workspace 与捕获的算法，再扩展负载；没有证据需要的新机制不先建。",
      source: "docs/strategy/ember-prototype-execution-plan.md"
    },
    {
      id: "controlled-gate", date: "2026-11-29", title: "输出验收同时控制真实执行形状",
      summary: "并发数不等于 prefill batch。等待后台 warmup 完成后一次提交请求组，按请求逐 token 对齐输出、EOS 与形状；已验证样例通过后转向新边界，不反复扫描同一计数差异。",
      source: "docs/experiments/2026-11-29-h20-sglang-push-controlled.md"
    }
  ]
};
