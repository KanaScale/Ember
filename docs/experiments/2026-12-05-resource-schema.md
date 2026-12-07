# 统一资源合同与 attention workspace 规划

日期：2026-12-05，北京时间。实现依据[统一资源生命周期方案](../strategy/unified-resource-lifecycle-plan.md)。原始证据根为 h20 `/home/kanascale/Ember/experiments/runs/resource-schema-20261205`，基线 A 为本地 `c3b2d9408886fdfc4dddcc666a2e1bf279907a3e` 加与 B/C 一致的 idle 诊断入口/测试脚本，模型热路径不变。服务器主工作树仍为历史 dirty `5d244af84a7161af69cad218601badfcf7c2cc32`，实验不覆盖它。

## 实验定义

可证伪假设：通用 FlashInfer 的 float workspace 在当前串行 worker 中可跨 decode bucket 和 prefill 共用固定 storage，节省真实非 KV backing，同时维持原算法、模型精度与 SAVE/LOAD；schema 接入本身不应增加明显稳态开销。

固定 TinyLlama-1.1B-Chat-v1.0、BF16 TP4、context64、max_batch64、七 bucket、40 KV blocks、page16、chunk128、decode_fastpath；仍用合格 Runtime v4。A 为原实现，B 为 schema 加独占 storage，C1 仅共享 decode，C2 共享 decode/prefill。每组新 SAVE/LOAD，各自正确性后对 A/B/C2 做五轮交错进程测量，每进程十次 C1/C8 冷热请求；25 输入/32 输出。计时在 h20 用 perf_counter，吞吐包含 prefill/调度，API 构造时间不含外部 import，不与 HTTP Popen→health 混比。

验证包含七 bucket graph/eager 完整 logits、scratch 填充 0xA5 后再执行、mixed/pressure 独立 FP32、COW/重算、生成/回收/EOS。各策略同配置完整 logits 和生成输出与 A 逐位一致，LOAD 禁止 capture。NRMSE≤2%、max_abs≤1.0 不放宽。CPU 校验先行，实际 GPU 完成条件另验。

继续条件：B/A 稳态变化在预设 3% 容忍带内；C2/B 至少节省 128 MiB 实际 backing且没有超过 3% 的性能回退。资源容量实验独立改变 KV blocks，不能将其结果混入同 KV 的单变量比较。任一正确性失败停止性能结论；同假设两次失败且无新信息停止路径。

用户在实现中明确授权本轮使用 GPU0–3，使用现有 reserve `r_64343a3484e44eb8b56c53d5553b8405`，2026-12-05 15:00–18:00 北京时间。每条命令重新核有效分配与实际空闲；任务有界清理本任务进程，保留 reserve，无额外 claim。GPU4–7 此时由他人占用，未使用。

## 代码与依赖审计

实际环境为 `/home/kanascale/ember-baselines/envs/sglang-foundry-seeded-b8eab` 的 Python3.12。FlashInfer package 版本不足以识别源码：冻结实际 decode/prefill Python、scheduler/decode/prefill CUDA headers SHA，见 `backend-audit.json`。所查 plan 实现仅在 float arena 计算临时 v/s 偏移；调度状态和 block mask 位于独立 int workspace。正式模型覆盖 decode auto 路径与 prefill fa2，GPU 污染实验验证该配置对旧 scratch 值不敏感。

代码将资源描述、使用关系、计划与当前进程 owner 分离。`ResourceCatalog` 继续承担单槽位 alias/范围/lease 校验；新绑定层按首次需求物化，保持 B 的分配顺序。GraphManager 先销毁图再释放资源，prefill wrapper 仍在 decode 图冻结后创建。初始化合同可导出有序资源描述，未改变已暂停的恢复时序。

此切片只迁移 attention workspace；权重、KV、通信仍由原专用模块管理。schema 并不自动覆盖第三方所有隐藏分配，也没有实现通用 GPU DAG 调度器、VMM 物理页换入换出或跨 rank 模板。

## 第一轮正确性与显存

八次 A/B/C1/C2 SAVE/LOAD 全部通过。每 rank 的七 bucket logits、mixed/pressure 数值和生成输出相同；LOAD capture 次数均为 0。压力 batch NRMSE0.64578%、max_abs0.289594，mixed batch NRMSE0.63009%、max_abs0.605851。

| LOAD 后每 rank | A 原实现 | B 独占合同 | C1 共享 decode | C2 共享 decode 与 prefill |
| --- | ---: | ---: | ---: | ---: |
| float workspace | 1024 MiB | 1024 MiB | 256 MiB | 128 MiB |
| Torch allocated | 1784499712 B | 1784499712 B | 979193344 B | 844975616 B |
| Torch reserved | 1830813696 B | 1830813696 B | 1025507328 B | 891289600 B |
| device used | 2452488192 B | 2452488192 B | 1647181824 B | 1512964096 B |

三个独立口径均显示 C2 相对 B 减少 939524096 B，即 **896 MiB/rank**。它们彼此包含，不相加；四 rank 也不求和当作单个模型可用容量。device used 为该进程独占已分配设备时 CUDA mem_get_info 的 total−free。

## 后续容量实验预注册

在上述结果已确认后，固定 C2 的模型/kernel/资源策略，仅把 KV blocks 从 40 增到 257（足以覆盖 max_batch64、context64 的页需求，含 padding 页）。测量是否减少同一 C16 请求负载的压力重算，并改善完成时间、吞吐和尾延迟；两组的实际设备占用都必须小于 A 的原预算。

先分别新 SAVE/LOAD，继续同一独立 FP32 和各自逐位恢复门槛。不同 KV 容量可能改变批形状，不预设跨容量自由生成逐 token 一致。正确性通过后五轮交错，两组均测 C1/C16 冷热各十次，不改提示或挑选较好轮次。保存每轮 preemption 和请求计时。失败或无收益均保留。

## 同 KV 性能消融

以下均为五个独立 LOAD 进程的进程内十次中位数，再取跨进程中位数。全部原始请求计时保存在 `measure/*/summary.json`，聚合在 `aggregate.json`；不是选取最好一轮。共享阶段冻结源码为 `source-shared`，最终交付代码另作资格检查与复测。

| 指标 | A 原实现 | B 独占合同 | C2 共享 |
| --- | ---: | ---: | ---: |
| API 启动 s | 12.0963 | 12.1045 | 12.0533 |
| C1 冷 token/s | 570.39 | 568.65 | 570.74 |
| C8 冷 token/s | 3453.42 | 3448.50 | 3453.41 |
| C8 热 token/s | 4057.77 | 4047.23 | 4065.48 |
| C1 冷 TPOT ms | 1.4975 | 1.4943 | 1.4937 |
| C8 冷 TPOT ms | 2.0040 | 2.0059 | 2.0003 |
| C8 热 TPOT ms | 1.7178 | 1.7260 | 1.7154 |

B 对 A 的吞吐变化均小于 0.31%，C2 对 B 在 0.14%–0.45% 之间，TPOT 变化也在 3% 工程容忍带内。结论是同 KV 下未见明显抽象成本或吞吐回退；不把约 0.4% 的变化当作可确认的提速，也不宣称启动优化。

## 容量实验结果与解释

两组均使用 C2，共四次新 SAVE/LOAD 正确性通过，随后五轮交错进程、每场景每进程十次。`capacity-old` 为 40 blocks，`capacity-new` 为 257 blocks；源码/算法相同，仅 KV 容量变化。

| 指标 | 40 blocks | 257 blocks |
| --- | ---: | ---: |
| 每 rank Torch allocated B | 844975616 | 866536960 |
| 每 rank Torch reserved B | 891289600 | 916455424 |
| 每 rank device used B | 1512964096 | 1538129920 |
| C16 冷 token/s | 3275.69 | 5267.39 |
| C16 热 token/s | 6071.29 | 7151.87 |
| C16 冷每波重算次数 | 21 | 0 |
| C16 热每波重算次数 | 3 | 0 |
| C16 冷 TTFT ms | 21.562 | 21.838 |
| C16 冷 TPOT ms | 3.3619 | 2.3815 |
| C16 冷请求完成 p95 ms | 160.456 | 100.190 |
| C16 热请求完成 p95 ms | 89.136 | 74.706 |

吞吐冷提升 60.80%，热提升 17.80%；冷 p95 完成时间下降 37.56%。p95 为每进程 160 个请求的经验分位数，再取五进程中位数，不是生产尾延迟保证。C1 冷吞吐为 547.44→553.34 token/s，只作非压力场景对照，不能与上一阶段不同时间的 A 数据混成单变量对比。

这里的预算是原 A 的观测占用 2452488192 B/rank，额外 KV 只增加约 20.56 MiB allocated，C2 大容量配置仍低于这个预算。实验展示了显式给 KV 更多容量可消除压力重算；它不是 H20 整卡 OOM 边界，也没有证明这份小模型负载在真实 H20 上必须依靠节省的 896 MiB 才能扩容。空余显存足够时，原实现同样可手动增加 blocks。当前实现不自动扩大 KV 或修改 admission，只交付可用于其他需求的真实 backing 节省，容量结果是固定预算条件下的可用性证据。

## 最终代码与失败记录

初始消融源码把后端 scratch 描述为不读取旧值的 `discard_write`。审查后细化成独立 `scratch` 访问：它不声称写满所有字节，也不导出内容版本。最终代码同时增加实际 backend/配置资格守卫、外部 owner 保活、跨槽地址重叠检查及完整 resource plan 归档核验。这些变动的 CPU/GPU 资格单独验证，不直接继承早期消融结论。

最终首轮 TinyLlama 与 Qwen3 native/SAVE 通过，但两者 LOAD 均在资源计划相等性校验处拒绝启动。原因是 dataclass 内存 tuple 经 JSON 变为 list，原 CPU fake plan 使用空字典未暴露问题；不是模型输出错误。修复为 JSON 原生列表描述，加入 JSON 往返断言，并把 restore ordering 测试改成真实 workspace plan。失败输出、源码及归档分别保留在 `final-json-failed`、`regression-json-failed`、`source-final-json-failed`、`archive-final-json-failed`、`archive-final-qwen-json-failed`，不删除或篡改。

修复版 `candidate-final-v3.tar` / `source-final` 的相关 CPU 回归 78 项全部通过，本地依赖无关子集 42 项全部通过。TinyLlama 新 native/SAVE/LOAD 再次通过全部正确性检查，四 rank 自动选择单一 128 MiB float 槽位；与 A 完整 logits/生成逐位相等，LOAD capture 为 0。

自动共享资格固定为 TP4、max_batch64、context64、page16、chunk128、本地 Q heads8/KV heads1/head_dim64、BF16、pinned input、SM90、Torch2.14.1+cu130、七个 bucket 和已审计的五份 FlashInfer 文件哈希。资格不满足时独占分配；它不是整个 FlashInfer0.7.4 或全部模型的共享保证。外部文件哈希是实际审计范围的守卫，不代表对所有库/JIT 二进制的完整证明。完整计划和 digest 纳入归档；任何布局变化要求新 SAVE。

收尾审查进一步补强通用绑定：保存 provider 返回的真实 `Allocation` 范围与 owner，跨槽检查包括其超额 backing；根槽物化前核对所有逻辑 alias 的实际对齐。原 attention provider 返回精确大小、无 alias，未触发这两个边界。新增两项 CPU 回归；首个测试样例的 offset 非法在已有 `_ordered` 就被拒绝，改为合法声明但实际基址不满足更强 alias alignment 的样例。最终冻结为 `candidate-final-v4.tar` / `source-final-v4`，相关 CPU 80 项全部通过、本地依赖无关 44 项全部通过；v3 证据保留。

v4 的 TinyLlama 与 Qwen3-32B fused 均重新通过 native/SAVE/LOAD，后者只保留独占 prefill workspace，并不套用通用 decode 的显存收益。Qwen3 的七 bucket graph/eager logits 与同配置 native/SAVE/LOAD 输出一致，teacher/chunk/split 和 C4 生成通过；chunk 对串行 teacher NRMSE1.20454%、max_abs0.210938，非新的独立 FP32 质量报告。两种模型 LOAD 均为零 capture。

完整 eager 请求补验首轮误用了 `prefill_numerics` 的 graph-only replay 诊断，在无 graph 的 entry 上失败；未出现模型输出比较失败。该轮证据保留在 `eager-v4-diagnostic-failed`，不据此宣称 eager 已通过全部检查。eager 适用的 teacher-forcing/请求检查另存脚本，不改变产品源码或 native/SAVE/LOAD 门槛。

第二轮 eager 的独立 FP32 已通过（NRMSE0.62628%、max_abs0.622369），但与 native 的 cold 自由生成不相等，记录于 `eager-v4`。代码核对发现 eager decode 走不带 graph/FlashInfer wrapper 的执行分支，跨模式逐 token 等价不是 workspace 变更的有效对照。随后以冻结 A 的 eager 为基线重做一次同模式对照：A 与最终 v4 的 cold/mixed/C16 pressure/recycled 输出逐位相等，128 个 teacher-forcing 位置独立 FP32、EOS、页回收和零 capture 均通过，证据为 `eager-compare-v4`。不把这个结果扩展成 eager/native 算法逐位等价；两次失败保留，不调整原 FP32 门槛。

## 交付版本与复现证据

最终 v4 的四 rank LOAD 后 backing 与前述 C2 完全相同，确认保留 **896 MiB/rank** 节省。v4 独立五轮、每进程十次复测中位数为 API 启动 12.1703s、C1 冷 567.02、C8 冷 3430.72、C8 热 4029.90 token/s。原始轮次见 `final-v4-metrics.json`，原始请求见 `final-measure-v4/*/summary.json`；这是最终代码的观测，与先前交错 A/B/C 分开，不把不同时间的小幅差异解释成新增提速。容量扩展结果仍属于 `source-capacity-old/new` 的冻结消融版本，未冒充 v4 新性能测量。

最终五轮有一轮的三个场景同时放缓，C1 进程中位数范围 538.44–575.64 token/s；该轮未剔除，原因未单独隔离。前述 3% 是交错消融的工程判据，不保证任意一次独立运行的性能偏差小于 3%，也不据此宣称统计显著提速。

| 身份 / 文件 | 记录 |
| --- | --- |
| 最终源码包 | `candidate-final-v4.tar`，SHA256 `9108631d46862cdd7dfe7662340c7321ada63f407d51fb57b662ef18dac8b4fd` |
| 当前产品源码 | 本地 371 份 `.py/.cuh` 与服务器 `source-final-v4` 逐字节 SHA256 全同，清单为 `final-v4/source-sha256.json` |
| Runtime hook | `e011175215eac81c15029dd6a6d4dbc8b613887adb2263494931b0784ee16adc` |
| Runtime ops | `61afdcf610d3ef3d44835b78c794736e8e58d5e372977f02918010a5be9a72e2`；完整 Python/二进制清单见每阶段 `runtime-sha256.json` |
| 模型与依赖 | TinyLlama-1.1B-Chat-v1.0 / Qwen3-32B，`model-files.json` 记录 config/tokenizer SHA 与 weight 文件大小/mtime；本轮未重新计算完整 weight 内容 SHA。实际 FlashInfer 文件哈希见 `backend-audit.json` |
| 归档 | 最终 `archive-final-v4`、`archive-final-qwen-v4`；各自新 SAVE、完整 rank 与 resource plan；不沿用原基线归档 |
| 执行与清理 | 每阶段 `commands.json`、`scheduler-before/after.json`、`remaining-gpu-processes.json`，所有本任务作业结束后均为空；`scheduler-delivery.json` 确认保留用户 reserve，无额外 claim |
| 本地轻量证据 | `experiments/results/unified-resources-20261205/evidence/`，529 份日志/JSON/脚本逐文件 SHA 已核验；`.pt` 和大图归档仍在服务器原位，不自动提交 |

证据包 `evidence.tar.gz` SHA256 为 `801cce2d71450394c8dc7e99b72432a49a32427545cb74f6d9d41661479b84be`。本地最终检查为 370 份 Python AST、pyproject TOML、833 处文档链接和 `git diff --check` 通过。代码、计划与验收文档尚未提交或推送，原有工作区成果保留。

复现入口为 `experiments/run_resource_validation.py`：先准备冻结源码与合格 Runtime/模型/oracle；`acceptance/measure/capacity` 对应早期消融，`final/regression/final-measure --revision <标签>` 对应独立 `source-final-<标签>`、新输出及归档。脚本要求当前自己的有效 GPU 分配，拒绝占用中的设备，命令上限 180s；不会预约、取消 reserve 或更改服务器主工作树。eager 补验独立脚本及其实际命令保存在证据根，初始 graph-only 诊断不应作为 eager 复现入口。
