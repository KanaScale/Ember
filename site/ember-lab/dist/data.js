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
      id: "push-output", date: "2026-11-29", status: "已定位", type: "输出分歧诊断",
      title: "流式分歧：批次历史与候选并列",
      summary: "四臂 12,288 个 token 与采样前 argmax 全部对齐。第 26/48 token 的分歧在原生 Custom 和 LOAD 中都出现，序列变化对应不同 prefill 分组。",
      boundary: "同步诊断会影响调度，不能作为吞吐结果；后续受控批次验收已通过，任意异步调度仍不保证 bitwise 一致。",
      source: "docs/experiments/2026-11-29-h20-sglang-push-output-diagnostic.md"
    },
    {
      id: "push-controlled", date: "2026-11-29", status: "受控已验证", type: "严格配对验收",
      title: "多 prompt、batch 32 与 EOS 缩批通过",
      summary: "核心矩阵中原生/SAVE/LOAD 各 218 个请求完整输出一致；边界矩阵原生/LOAD 另各 144 个请求一致，包含 batch 32 与 EOS 后 batch 8→5 的 Graph 切换。",
      boundary: "完整 token、结束原因和实际执行形状均配对；仅限固定 H20 TP2、Qwen3-32B BF16 与软件版本，不等于任意异步调度下 bitwise 一致。",
      source: "docs/experiments/2026-11-29-h20-sglang-push-controlled.md"
    },
    {
      id: "tp4-baseline", date: "2026-11-29", status: "已量化", type: "真实 LOAD 对照",
      title: "TP4：Symm 替代与原生通信差额",
      summary: "未修复 Foundry LOAD 与原生 Symm 吞吐相差不足 0.31%；原生 Custom 相对 LOAD 的优势约 3.2%–13.2%。四 rank trace 确认替代内核。",
      boundary: "固定 H20、Qwen3-32B BF16 与版本；异步序列有差异，不替代受控正确性验收。",
      source: "docs/experiments/2026-11-29-h20-sglang-tp4-foundry.md"
    },
    {
      id: "tp4-pull", date: "2026-11-29", status: "受控已验证", type: "恢复与性能闭环",
      title: "TP4 pull：重建每 rank 的 3,354 行输入表",
      summary: "616 个请求、36,200 个 token 完整配对一致，含 64→38 Graph 切换。无诊断 LOAD 对 Symm 吞吐提升 2.6%–12.8%，四 rank 派发与原生一致。",
      boundary: "并发 1/32 接近原生 Custom；64 仍低约 1.0%–2.6%。不宣称完全收回、通用兼容或冷启动收益。",
      source: "docs/experiments/2026-11-29-h20-sglang-tp4-pull.md"
    },
    {
      id: "workspace", date: "2026-11-29", status: "边界已验证", type: "上游与独立恢复",
      title: "Workspace：上游捕获修复与 Host cache 身份",
      summary: "新版 Foundry 消除旧 rc5 首次分配异常；真实 FP8 GEMM 的原生、SAVE、独立 LOAD 全部输出通过。lazy LOAD 后 eager 另取 workspace，同 stream 提前准备可复用地址。",
      boundary: "API 请求 40 MiB workspace，但未测净显存或模型性能代价；不开发旧版补丁或通用 rebind。",
      source: "docs/experiments/2026-11-29-h20-flashinfer-workspace.md"
    },
    {
      id: "tactics-screen", date: "2026-11-29", status: "停止扩大", type: "原生收益筛选",
      title: "V2 tactics：三种 GEMM 尚无明显原生收益",
      summary: "H20 FP8 cuBLAS 的新进程 strict replay 51 次查询全命中；三形状默认/replay 时间比 1.0006×、1.0001×、1.0044×，完整输出与参考相等。",
      boundary: "Hot-cache 算子筛选，未运行 Foundry 或模型；不能外推 GB200 MoE，也不据此开发归档格式。",
      source: "docs/experiments/2026-11-29-h20-flashinfer-tactics.md"
    },
    {
      id: "compile-boundary", date: "2026-11-29", status: "结论已更正", type: "执行路径诊断",
      title: "图外编译有收益，旧 LOAD 失败来自不完整流程",
      summary: "同一组 Graph 下，mixed forward 约 8 ms 与 30 ms，decode 约 1.96 ms 不变。此前 LOAD 停滞使用了漏做第二阶段 SAVE 的归档；补齐流程后已通过。",
      boundary: "同步诊断不等于服务吞吐；旧失败保留为流程错误证据，不能据此判断合规归档的恢复能力。",
      source: "docs/experiments/2026-11-29-h20-vllm-compile-boundary.md"
    },
    {
      id: "rank-structure", date: "2026-11-29", status: "CPU 审计完成", type: "共享候选筛选",
      title: "四 rank 依赖结构相同，绑定不能直接互换",
      summary: "每 rank 64 张图、72,067 条依赖边逐项一致，含 PDL 端口和类型；embedding / all-gather 的二进制身份及大量参数仍随 rank 改变。",
      boundary: "832.57 MiB 归档按完整文件去重仅 0.064%；未证明 I/O 或构建瓶颈，不实现直接共享 rank 0 归档。",
      source: "docs/experiments/2026-11-29-h20-tp4-rank-structure.md"
    },
    {
      id: "new-foundry-buckets", date: "2026-11-29", status: "已验证", type: "整模型功能与诊断",
      title: "新版 Foundry：实际 bucket 切换验收",
      summary: "Qwen3-1.7B 四模式输出通过；native/LOAD/LOAD/native 每臂 36 请求完整 token 一致。LOAD 切换调用约 54–55 μs，native 约 48 μs。",
      boundary: "当前固定组负载没有旧版毫秒级切换开销；复用上游默认策略。不是旧负载倍速或服务吞吐结论。",
      source: "docs/experiments/2026-11-29-h20-foundry-graph-switch.md"
    },
    {
      id: "archive-identity", date: "2026-11-29", status: "已验证", type: "兼容边界",
      title: "归档格式 2：校验实际 Foundry 构建",
      summary: "同名 rc5 可能对应不同构建。新归档保存运行库文件指纹；独立 SAVE/LOAD 输出通过，错误构建与旧格式三个 CPU 负例提前拒绝。",
      boundary: "所选运行库身份不是完整环境锁；旧归档需保留原环境或新目录重新 SAVE。SGLang 既有归档协议不受影响。",
      source: "docs/experiments/2026-11-29-h20-archive-runtime-identity.md"
    },
    {
      id: "source-preflight", date: "2026-11-29", status: "已验证", type: "复现检查",
      title: "SGLang 启动前核验源码与构建",
      summary: "TP2/TP4 两个有效环境通过；错误 commit、错误 overlay 和同名新版 rc5 在服务启动前拒绝。",
      boundary: "限定已有通信验收环境，不是任意依赖的兼容认证；未为包装重新跑吞吐。",
      source: "docs/experiments/2026-11-29-h20-source-preflight.md"
    },
    {
      id: "vllm-two-pass", date: "2026-11-29", status: "已验证", type: "流程修正与功能验收",
      title: "补齐第二阶段 SAVE，编译 LOAD 通过",
      summary: "复用容量信息在新目录正式 SAVE，归档从 6 张含重复标识变为 4 张无歧义图。独立 LOAD 的 4 请求、64 token、40 step 与原生编译参考完整一致。",
      boundary: "修正实验漏做的上游必需阶段，不是新增 co-design 机制；尚未量化合规归档的编译开关恢复收益。",
      source: "docs/experiments/2026-11-29-h20-vllm-two-pass.md"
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
      id: "rank", status: "停止直接共享", title: "跨 Rank Graph Template 能否减少重复 Capture？",
      summary: "已证实同名图的节点和完整依赖边一致，但两个同名内核的二进制身份不同，参数也不能统一套用 rank 0。",
      boundary: "缺少重复构建瓶颈证据；结构相同不代表可共享 executable，先保留逐 rank 的有效归档。",
      source: "docs/experiments/2026-11-29-h20-tp4-rank-structure.md"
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
      id: "sharing", stage: "结构已审计", title: "跨 Rank Template 候选",
      summary: "CPU 审计已分离相同结构与不同内核/参数绑定；当前停止直接共享，未实现通用模板运行时。",
      source: "docs/experiments/2026-11-29-h20-tp4-rank-structure.md"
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
