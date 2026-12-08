# Ember、SGLang + Foundry、普通 SGLang 三组指标实验计划

状态：**已于 2026-12-08 执行；结果见[三组指标对照报告](2026-12-08-three-way-metrics-results.md)。** 入口为 [`experiments/three_way_metrics.py`](../../experiments/three_way_metrics.py)、[`experiments/three_way_metrics_server.py`](../../experiments/three_way_metrics_server.py) 和[配置样例](../../experiments/three_way_metrics.example.json)。

## 研究问题与主比较

固定 Qwen3-32B BF16、H20 GPU4–7、TP4，比较当前 Ember 相对两条独立基线的**完整服务收益**：①普通 SGLang 的本机 CUDA Graph 构建；②相同 SGLang 源码 + 原始 Foundry wheel 的 SAVE/LOAD；③当前 Ember 的原生 SAVE/LOAD。先比较三组各自的启动、请求延迟、吞吐和实际显存，再以②→③估计原生 co-design 的净差异、以①→②观察持久化带来的差异。两种差异都包含各自框架的实现和配置影响，不作单机制归因。

主指标：进程创建前→服务 `/health` Ready 的墙钟启动；同机 HTTP SSE 的整批输出 token/s、请求 TTFT、平均 TPOT、请求完成时间；各 GPU Ready、空闲、请求期间采样峰值及请求后 NVML used。SAVE 用独立记录计时和资源，不混入 LOAD 启动。四 rank 并行启动只看墙钟，不求和。输出数量固定且 `ignore_eos`，每个正式波次保存完整 token ID；不以吞吐替代正确性。

## 版本与隔离

普通 SGLang 和 SGLang + Foundry 使用**同一冻结 SGLang commit 和同一 Python 环境**，分别在独立进程中启动；普通组不设置 `cuda_graph_persistence` 且 `PYTHONPATH` 不加入 Foundry runtime，Foundry 组加载原始 wheel 并设置 `save`/`load`。沿用历史可核对的 SGLang commit `b8eab207d843333be3a5a6739678dd59fe47e89a`、Foundry 0.1.0rc5 作为预设，实际执行前以源码、wheel RECORD、Python 导入路径、运行库哈希和 resolved args 核对。不得把已有 Ember overlay 注入任一 SGLang 进程。Ember 使用当前仓库的固定 commit/源码快照及合格 Runtime v4；若运行前源码变化，重新固定身份并新 SAVE。三组分开进程，单轮结束清理本任务进程后再启动下一组。

设计时本地 Ember 位于 `codex/chunk-prefill` 的 `651b516`，不是状态文档中更早的 `main` 基线。正式执行以服务器上实际生产源码、Runtime 二进制摘要和本轮 `identity-before/after.json` 为准；当前脚本本身还需同步到服务器。

统一：同模型与 tokenizer、BF16、TP4、page 16、context 4096、max running 64、逻辑 KV 上限 262144 token、FlashInfer、decode graph bucket 1/2/4/8/16/32/64、greedy、固定输出长度、相同 prompt JSON 和请求释放时序。保留三组各自的真实物理 KV 策略；Ember 用当前已验证累计选项及 24576 MiB 物理预算，SG 两组用同一 `mem_fraction_static=0.6`。这些差异是系统对照的一部分，另记录 Ready/实际 KV 容量与内存。若任一组无法完成同一负载，记录失败/容量边界，不降低其他组配置后仍称同配置比较。

## 场景矩阵

| 场景 | 并发 | 输入/输出 token | 状态与目的 |
| --- | ---: | ---: | --- |
| `short_decode` | 1 | 128 / 128 | 单请求 decode、TTFT/TPOT |
| `balanced_c16` | 16 | 512 / 128 | 中等并发综合服务 |
| `long_prefill_c64` | 64 | 2048 / 32 | 无共享前缀的大批 prefill，连接历史 C64 负载 |
| `shared_prefix_c16_cold` | 16 | 2048 / 64 | 至少 1536-token 公共前缀，新进程冷测 |
| `shared_prefix_c16_warm` | 16 | 2048 / 64 | 同输入先预热一波，随后重复测量 |
| `mixed_c16` | 16 | 128/512/1024/2048 各四条 / 64 | 异长混合调度 |
| `long_context_c4` | 4 | 3072 / 128 | 接近 4096 上下文边界 |

脚本 `prepare` 在服务器用同一 tokenizer 生成固定文本、token ID 和 SHA256；逐条验证 encode/decode 往返及上下文长度。每个场景、每组、每轮均启动独立进程，先做不计入正式指标的短 canary。冷场景在新进程里直接测量，避免依赖不同引擎的清缓存接口；warm 场景在同一新进程里先以相同 prompt 跑一波预热，紧接着测正式波次。三组交错三轮，场景顺序固定；每轮组顺序轮换为普通 SG→SG+Foundry→Ember，SG+Foundry→Ember→普通 SG，Ember→普通 SG→SG+Foundry。所有波次保留，报告逐轮值及均值/标准差，不挑最好轮。

完整计划为两次 SAVE、三次资格启动和 7×3×3＝63 次正式启动；每次正式启动只测一个场景。若需先确认成本，可在独立输出目录用 `--rounds 1` 试运行，再以新目录执行三轮；试运行数据单独报告，不并入正式均值。

## 执行阶段和判定

1. **离线准备**：固定模型、源码、wheel、Runtime 与缓存版本；生成 fixture；检查三个环境导入路径。写入配置及身份清单。普通 SG 源码和 Foundry wheel 应复用已核验的隔离副本；不得直接拿历史结果充当本轮第三组。
2. **资格检查**：查询 gpu-scheduler 并取得 GPU4–7 有效分配；一次 Foundry SAVE、一次 Ember SAVE，分别验证可恢复。随后三组各一次启动和 canary，检查跨组/SAVE-LOAD 输出、图数/零 LOAD capture、逻辑 KV 和内存余量。资格失败先定位，不进入正式性能轮。普通 SG 无 SAVE 阶段。
3. **正式三轮**：每个场景在独立新进程中执行。请求计时由 h20 同机 `time.perf_counter()` 采集；SSE 逐 token 到达时间在服务器脚本记录，避免经远端 SSH 转发计时。脚本记录原始事件、输出、显存采样和进程日志；每个进程完成后仅清理本任务进程。所有任务结束释放本次 claim，保留 reserve。
4. **汇总**：先验证每场景的请求数、输入长度、输出长度、三组 token 序列与失败数；再出性能表。对 BF16 近分数导致的输出分叉，保存首个分叉位置并做数值/文本审计，不静默丢弃该场景。比较②/①、③/②、③/①的相对变化，给出吞吐、启动、峰值显存及 TTFT/TPOT 的逐轮值、均值和波动。若某场景波动超过预先设定的 5%（吞吐/启动 CV），先检查日志、GPU 占用和缓存状态，再决定是否补一轮，并如实保留原轮次。

启动计时包含 Python 导入、模型加载和 native graph 构建或归档 LOAD；不包含 SAVE、fixture 生成及外部命令准备。吞吐为整批实际输出 token 数除以同机最早请求提交到最晚请求完成的墙钟；TPOT 按每条请求首末 token 到达差除以 `N-1`。若 SSE 一次发布多个 token，保留原事件，间隔统计须说明同事件 token 的零间隔，不能解释为 GPU kernel TPOT。显存采样使用 NVML `nvidia-smi`，峰值受采样周期限制；同时报告请求后快照。过去 C64 API 指标与本次 HTTP SSE 口径不同，不直接相减。

## 运行入口

先复制样例配置，填入已核验的三组 Python、SGLang 隔离源码、原始 Foundry wheel 目录、Ember 与 Runtime 路径和输出目录。`prepare` 不用 GPU；`run` 默认核对/取得有效 GPU4–7 分配，先 SAVE 后独立 LOAD，清理本任务进程并释放自己创建的 claim。本轮按用户已协商的借用授权在实际配置中记录 `borrowed_gpu_permission`，由执行脚本跳过调度器分配和额外占用检测。

```bash
python experiments/three_way_metrics.py prepare --config /path/to/three-way.json
python experiments/three_way_metrics.py run --config /path/to/three-way.json --rounds 3
python experiments/three_way_metrics.py summarize --config /path/to/three-way.json
```

适用说明：矩阵是用户本次明确要求的全方位对照，覆盖场景和三轮重复优先于项目默认“每组一次”；仍只用一个模型/TP4 固定后端。本轮实际配置、修正过程和结果见[实验报告](2026-12-08-three-way-metrics-results.md)。
