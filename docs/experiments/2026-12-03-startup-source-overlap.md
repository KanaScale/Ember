# 启动来源准备 overlap

基线：main `8356120` 的最终批量绑定实现；Qwen3-32B BF16 TP4，全部 64 图，Runtime `804bff74`，固定代表来源 manifest `92a1a3af`。上一轮 50ms health 轮询重建 47.999/47.315s，capture 47.733/46.775s；不能用这些旧运行直接评价新代码。

## 有界假设和实现

目前每图都串行读取/校验来源文件、解析公共结构和算子配方，再从当前 rank 资源生成参数、plan、通信绑定与 native 图。将下一图的这些纯 CPU 来源准备提前，与当前图的 CUDA lowering/等待重叠，并复用同一已认证字节快照，有机会从约 47–48s 启动关键路径中再移除可测开销。

本轮只加一条 rank 内 CPU 生产流水线：单后台线程，最多保留当前图和下一图两份来源。输入为代表图结构/语义配方，不接收当前 CUDA 句柄、权重张量、VMM、attention workspace 或 communicator。实际参数和函数仍在原线程从当前资源取得。来源文件先匹配固定 manifest SHA，再交付不可变字节；当前图上下文内所有已接通消费者读取同一快照。算子语义解析与结构读取在生产线程完成，Python 描述转移给单个消费者，不与生产者同时修改。

开关 `EMBER_CURRENT_SOURCE_PREPARATION=off|serial|overlap`，性能 runner 对应 `--source-preparation`。默认 off；serial 使用同样快照/解析但在主线程执行，用于拆分“减少重复读取”与“overlap”各自贡献。此实现不保证 Python CPU 计算能与主线程 Python 同时执行；I/O/hash/CUDA 等释放 GIL 的区间是否足够，要看实测。

## 验收与停止条件

1. CPU：串行与后台产物一致，来源损坏拒绝，graph/path 错配拒绝，确实在当前消费结束前启动下一生产，异常后清空上下文/关闭 worker。
2. GPU：先全部 64 图逐图 logits、边界切换及 308 请求与合格参考一致；目标 rank 完整模型 capture 仍为 0，不读取自己的完整节点 archive。
3. 同版本净性能：统一 50ms health 轮询、服务器单调时钟 Popen→health、同二进制/服务入口/通信策略；比较 off、serial、overlap，再与 capture 交错比较。记录每 rank producer/wait 秒数与来源字节量，但不将四 rank 时间求和解释为启动收益。
4. 输出差异立即停止；同一方案两轮无净收益且无新信息即停止扩展，检查 GIL/额外解析/资源争用，避免靠挑慢控制组得出收益。诊断输出验收不混入净启动时间。

用户已重新授权必要实验。GPU 限 4–7；当前已有用户 reserve 为北京时间 2026-12-03 11:00–14:00，作业结束保留 reserve。服务器源工作区不得覆盖，候选另置隔离目录；部署时记录实际代码与输入哈希。

## 首轮验收

26 项相关 CPU 检查通过。独立服务器候选位于 `experiments/runs/source-overlap-20261203/`，冻结基线和服务器工作区均未覆盖。

`validate-overlap` 四 rank 全 64 图、六次边界切换及 308 请求/18,100 token/26 EOS 与参考一致，完整模型 capture=0。84.167s 为首次冷启动且包含逐图输出验收的诊断时间，不能与净性能基线比较。每 rank 读取来源 140,025,640 字节；生产线程累计墙钟约 4.45–4.51s、消费者显式等待约 0.0008s。这仅证明队列已就绪，不证明净收益，因为后台 Python 可能争用 GIL/CPU。现已开始同入口 off/overlap/serial/capture 交错性能实验。

## 调整方向：把准备提前到权重加载期

首轮 off 47.561s、overlap 48.728s、serial 48.260s，暂不支持原流水线收益。rank0 operators 从7.332降至6.834s，但 remaining lowering/build 从4.748升至6.098s；后台线程可能与其他 Python 绑定争用，显式等待为零没有转化为总时间下降。

第二候选把同一 CPU producer 放在 `ModelRunner.__init__` 的权重加载之前，最多提前准备当前固定 64 图。假设是模型加载的 I/O/H2D/原生初始化可以隐藏纯 CPU 来源准备，避免让它与后续密集绑定争用。`early` 模式需显式 Framework hook；消费时校验 root/图集并转移唯一所有权，缺 hook 即拒绝，不回退冒充 early。记录 `framework_lead_seconds`。代价是原先两份来源上限提高至本次固定图集（原始字节每 rank 约140 MB，另有 Python 描述）；不把这项内存成本隐藏。

新增 overlay 只接受已冻结的正确性/性能两份 ModelRunner SHA，记录改前/改后 SHA；性能两臂共用修改后的 Framework 源，capture/off 不启动后台准备。Runtime、模型权重、通信和计时边界不变。28 项相关 CPU 检查通过。第一候选服务器目录冻结保留，第二候选必须重新全图/服务验收再交错测量，当前未有第二候选 GPU 结果。

第一候选已完成：off 两次47.561/47.407s，overlap两次48.728/63.439s，serial48.260s，capture两次48.419/47.907s。均通过性能轮次受控输出。图间线程预取没有净收益，停止扩大该路径。慢的第二次overlap中rank0 plan/communication从约0.7升至6.95s，不能把全部16s差额归因于GIL；原因仍未充分分解，保留原始结果，不挑选删除该轮。

第二候选在独立 `experiments/runs/source-overlap-early-20261203/` 运行全图与服务验收，沿用同一有效预约，第一候选已停止全部作业。

`validate-early` 已通过四 rank 全64图、六次切换及308请求/18,100 token/26 EOS；诊断启动55.029s。CPU来源准备累计墙钟约2.31–2.32s，Framework hook至正式绑定有约10.75s提前量，显式等待约0.0008s。随后完成同一新Framework源码下off/early/capture三组交错净性能测量，结果如下。

## 最终结果：加载期提前准备取得净收益

全部运行使用同一patched Framework、同一Runtime二进制和Custom AllReduce。唯一主要变量为图来源准备/生成方式，服务器单调时钟从Popen计至health就绪，轮询间隔50ms。执行顺序：off-1、early-1、capture-1、early-2、off-2、capture-2、early-3、off-3、capture-3。

| 模式 | 第一次启动/s | 第二次启动/s | 第三次启动/s | 中位数/s | 服务吞吐中位数/token/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原重建 off | 51.953696 | 47.558696 | 47.399999 | 47.558696 | 124.9997 |
| 加载期准备 early | 45.686619 | 46.380724 | 46.146630 | 46.146630 | 124.9985 |
| 完整 capture | 47.309046 | 47.956363 | 47.263980 | 47.309046 | 125.3781 |

early相对原重建中位数减少1.412066s（2.97%），相对capture减少1.162417s（2.46%）。三次early均快于三次capture；首个off明显偏慢，原值保留，不用该轮宣称约6s收益。吞吐基本持平，没有稳态增益证据。这里比较的是完整capture启动，不是Foundry LOAD。

最终正确性：四rank各64图、72,131节点，完整模型capture计数为0，逐图logits与当前eager最大误差0；64→39→38→8→2→1切换、308请求、18,100 token、26 EOS与参考一致。九次性能运行均另通过5轮64 token参考输出。28项相关CPU测试通过。上述证据限定Qwen3-32B BF16 TP4、当前64 buckets和固定版本；early暂存每rank140,025,640字节来源以及解析对象，尚未量测峰值RSS。

这次收益支持“把纯CPU来源准备放进Framework权重加载窗口”，不支持“后台准备天然加速”。图间预取两次未获收益后已停止该路径；没有进一步删掉当前资源或Runtime校验。实现默认off，显式early需安装[固定版本Framework hook](../../experiments/overlays/source-prefetch/README.md)，并向性能runner传入对应`--framework-source-manifest`。

## 版本、证据与作业收尾

- 本地分支`codex/startup-source-overlap`，基于main `8356120302a310a29478f05a2a2fc34d344e54db`，本轮实现未提交。13份实测运行源码与第二候选`source-hashes.json`逐字节一致。
- SGLang基线commit `b8eab207d843333be3a5a6739678dd59fe47e89a`；性能ModelRunner patch前SHA `d8d9a04b7d809e9395727ce4d330afe4af8041da21d53bf4040babcb723b0fd2`，正确性版本patch前SHA `bcfa5d068eca382c512b5509c5d80aa812029e4814f4675005f4abfe07f1c449`。改后SHA、命令和源文件保存在各候选manifest与快照，不以基线commit替代overlay身份。
- Runtime ops SHA `804bff74b7f66c7f650fbea24009864744c62f0f6aebeb3563e39b0b5e69a2f8`；代表来源manifest SHA `92a1a3af17b70d3a7431ef8ddec5e6efe2bf0f66cc8d36cba59a85ae70a940c6`。
- 本地证据目录`experiments/results/h20-2026-12-03-startup-source-overlap/`，两个候选及全部失败/无收益轮次保留。归档`startup-source-overlap-evidence-20261203.tar.gz`为4,583,573字节，SHA256 `a3fd313fe2f7478c13f971bee048dc21325828014fb6198700990692ad463926`；498个归档文件已逐项SHA核验。`analysis-summary.json`提供按原始结果计算的汇总。
- 北京时间2026-12-03 11:36:23调度器检查GPU4–7为空、无claim。使用现有用户reserve，无新增claim；今日及用户后续reserve均保留。服务器原工作区与此前合格快照未覆盖。
