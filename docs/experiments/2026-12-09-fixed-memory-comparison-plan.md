# 固定显存预算：Ember、vLLM、SGLang 对照方案

状态：**仅方案，未运行、未分配GPU、未改实现或环境。** 主实验固定每卡24 GiB实际服务显存、Qwen3-32B BF16/TP4、冷C64/2048输入/1024输出；三个框架各一次正式测量。先做每框架一次短容量校准，校准数据不参与性能排名。

## 1. 要回答的问题

在相同实际显存上限下，Ember是否因为非KV占用更低而提供更多KV容量，减少排队/重算并提高HTTP吞吐？同时比较TTFT、请求完成时间及流式延迟，判断收益和代价。

依据：[Ember容量实验](2026-12-09-kv-capacity-throughput.md)中，24→32 GiB配置预算使吞吐提高27.63%，但实际峰值为24.50→29.75 GiB；此前三框架C16显存数据的KV预算不同。这两项历史结果都不直接充当本轮等预算基线。

本轮只选**一个模型、一个正式负载、一个预算**。选24 GiB是因为64条请求的最坏KV需求约12 GiB/卡，加上非KV资源会造成容量压力；32 GiB可能已允许三者全部接纳，不能优先检验容量优势。实验允许得出“优势缩小、无优势或吞吐更低”。

## 2. 共同配置与版本

| 项目 | 固定设置 |
|---|---|
| 设备 | 同一台h20、同一完整TP4组；本任务沿用用户授权GPU0–3，执行时重新查询/取得有效allocation |
| 模型 | `/home/kanascale/models/Qwen3-32B`，相同权重、配置和tokenizer |
| 精度 | BF16权重、BF16 KV；无量化、无CPU/KV offload、无推测解码 |
| 服务能力 | TP4；context4096；最多64活动请求；prefill预算/块大小采用已验收2048-token设置，记录各框架实际语义 |
| 压测 | AIPerf 0.14.0，同机loopback `/v1/completions`，流式、greedy、忽略EOS、包含usage |
| 正式负载 | 64条请求、客户端并发64，每条2048输入/1024输出；一次冷波次 |
| 输入 | 冻结`three-way-metrics-20261208e/results/fixture.json`的`long_prefill_c64`，文本/顺序完全相同 |
| 缓存 | 新服务、无正式prompt预热；保留正常prefix cache，记录批内命中，不循环重放请求 |
| 测量范围 | Ready之后最早客户端请求开始→最后SSE包；使用服务器单调时钟 |

Ember直接使用服务器`/home/kanascale/Ember`及当前累计未提交成果，不复制源码快照。复用`experiments/runs/decode-reduce-norm-c16-20261208/archive`，不新SAVE；沿用上轮24 GiB组的TPConfig，保留`decode_reduce_norm`、coalesce16、relay、4ms接纳、`batch_token_budget=2048`及`mixed_forward=true`，仅校准`load_device_memory_budget_mib`。SAVE身份中的`device_memory_budget_mib=24576`保持。

vLLM、SGLang使用**执行当天最新稳定版的独立原生安装**；`benchmarks/configs/baselines.json`目前记录的0.35.0／1.0.0只是已安装基线，执行前调用`benchmarks.upstream.verify_latest`并保存返回值，核对官方稳定发布及安装版本。过时则独立升级、保留旧环境；不可用时记录阻塞，不静默回退。Ember归档依赖和AIPerf保持已验收版本。

外部框架保留正常attention、算子融合、通信、图与KV分配机制，不继承Foundry禁用项。以已验收启动参数为起点，核对新版本默认值：不为“对齐”强制关闭prefill图或新版本弹性KV，不扩大到超过64请求的无用图容量。实际生效的chunk/mixed策略、graph buckets、KV dtype、prefix策略、attention与通信后端在正式运行前冻结；不看吞吐结果后再逐框架调策略。

## 3. 固定的是实际总显存，不是相同KV或相同比例

每卡预算`B = 24 × 2^30 bytes`，服务期目标`T = B − 256 MiB`。从Ready到最后请求结束后3秒，**四张卡各自的NVML峰值均须≤B**；不以四卡平均值掩盖单卡超限，不减去CUDA context或框架常驻开销。记录无服务时的设备占用，确认无其他计算进程。

模型、KV、图、激活、workspace、通信、运行时占用都计入NVML。框架日志中的KV容量、Torch allocated/reserved、虚拟地址跨度另列；不能用它们替代NVML，也不能强制三者KV token数一致，否则会消掉要测的显存收益。NVML使用已有`MemorySampler`、目标20ms采样并记录最大采样间隔。

另记录启动峰值：主表的预算资格指上述服务期；启动超24 GiB须标注“不能据此认定可部署到24 GiB显卡”。Ember LOAD启动与其他框架native启动单列，不混入请求吞吐，也不称为LOAD对LOAD对比。

### 预算参数映射

| 框架 | 优先调整项 | 校准要点 |
|---|---|---|
| Ember | `load_device_memory_budget_mib` | 首次可用23808 MiB，即23.25 GiB配置预算；上轮CUDA预算与NVML约差0.5 GiB，此值仅为起点。保留保存的24 GiB字段，读取实际`memory_budget`及KV驻留报告 |
| vLLM | `--gpu-memory-utilization` | 起点为`23 GiB / 最小单卡NVML total`，以实测校准，不能沿用旧0.4。记录当前版本是否启用弹性KV及其预算行为 |
| SGLang | `--mem-fraction-static` | 同样可从`23 GiB / 最小单卡NVML total`起步；它控制静态池，不覆盖所有动态图/临时内存。旧0.6不可沿用；`max-total-tokens`不设成限制更小的统一容量 |

vLLM显式KV字节参数可覆盖比例参数，并可能改变默认KV分配路径；主实验优先校准比例、保留原生机制。SGLang静态比例与Ember准备后总预算也不等价。参数语义以执行版源码/`--help`为准，依据：[vLLM参数文档](https://docs.vllm.ai/en/stable/configuration/engine_args/#--gpu-memory-utilization)、[SGLang内存与调度参数](https://docs.sglang.io/docs/advanced_features/server_arguments#memory-and-scheduling)。

### 一次短校准，然后冻结

1. 每框架独立启动一次校准服务；用相同64条2048输入，仅输出32token。这是容量/协议预检，不比较其吞吐。采集Ready、请求峰值、结束3秒显存，以及每卡物理KV额度/峰值和实际token池大小。
2. 确认物理KV已达到额度或有明确容量接纳限制。若只是负载未填满，不能根据低峰值盲目放大配置；使用日志中的完整物理额度估算最坏占用，并记录估计依据。
3. 用最满rank决定共同参数。若校准已填满KV，设`Δ = T − max_rank(校准峰值)`：Ember配置预算增加`floor(Δ/MiB)`；外部比例按`Δ/该参数实际对应的设备字节基数`修正，最后按页/slab向下取整。这只是初始估计，正式运行的峰值仍是资格判据。
4. 保存校准值、KV容量和最终参数，关闭校准服务。正式组用全新服务，避免把校准prompt变成热缓存；保留编译缓存并对三者采用相同流程。
5. 正式组若OOM、超预算或容量参数未生效，标记无效，保留全部数据；仅据明确异常修正并重跑该组一次，不能修改其他策略挑最好吞吐。持续不合规则报告失败。若KV已顶满却距T仍超过512 MiB且没有页粒度/布局约束，视为校准未完成，不用于得出Ember优势结论。

外部框架若在24 GiB内连Ready和最小请求都无法完成，报告“该配置不可行”，不给吞吐填0，也不单独替它抬高预算。若三者均无容量压力，报告假设未被触发，不临时增加负载或改预算。

## 4. 使用现有 benchmark

复用[统一体系](../../benchmarks/README.md)的`prepare → plan → run → summarize`。`benchmarks.compare`当前只直接支持short/C16，`kv_capacity_probe.py`只实现Ember两预算对照，**都不能原样当本轮三框架24 GiB一键入口**。服务启动/清理由执行者管理，NVML和证据流程复用[gpu_smoke.py](../../benchmarks/gpu_smoke.py)、[kv_capacity_probe.py](../../experiments/kv_capacity_probe.py)。本方案不新增runner。

以下是执行时的准备模板；`RUN`使用一个全新目录，正式三组共享同一个prepared，不逐框架重做数据。

```bash
cd /home/kanascale/Ember
export RUN=experiments/runs/fixed-memory-c64-NEW
BENCH_PY=/data/nvme2/kanascale/envs/ember-benchmark/bin/python
AIPERF=/data/nvme2/kanascale/envs/ember-benchmark/bin/aiperf
mkdir -p "$RUN"
"$BENCH_PY" - <<'PY'
import os
from pathlib import Path
from benchmarks.core import read, write
r = Path(os.environ['RUN'])
s = read('benchmarks/configs/core.json')
s['gpus'] = [0, 1, 2, 3]
s['slo_ms'] = {}  # 不把短C16的2秒TTFT阈值套到本轮长负载。
s['scenarios'] = [dict(name='fixed_memory_c64', case='long_prefill_c64',
    load='concurrency', concurrency=64, requests=64, output_tokens=1024, cache='cold')]
write(r/'suite.json', s)
c = dict(s, scenarios=[dict(s['scenarios'][0], name='capacity_calibration', output_tokens=32)])
write(r/'calibration-suite.json', c)
PY
"$BENCH_PY" -m benchmarks prepare --suite "$RUN/suite.json" \
  --fixture experiments/runs/three-way-metrics-20261208e/results/fixture.json \
  --output "$RUN/prepared"
"$BENCH_PY" -m benchmarks prepare --suite "$RUN/calibration-suite.json" \
  --fixture experiments/runs/three-way-metrics-20261208e/results/fixture.json \
  --output "$RUN/calibration-prepared"
```

启动命令从已核实的框架环境生成，确保实际`CUDA_VISIBLE_DEVICES=0,1,2,3`，不能继承`native_environment()`默认4–7。Ember用原推理Python及原Runtime/BLAS环境；另两框架使用独立原生环境，不注入Foundry。每组`server.json`按[示例](../../benchmarks/configs/server-manifest.example.json)填写真实framework、revision、model、gpus、args、fresh_process、dedicated，另附TP配置、依赖和图/KV策略。

先对每框架完成上述校准，再冻结正式配置；正式顺序固定为 **vLLM → Ember → SGLang**。每组按以下流程，不能同时启动三个服务：

1. 取得有效allocation，确认GPU无其他计算进程；保存git状态/diff、Ember及benchmark源码、Runtime、归档、模型配置/index哈希和外部依赖清单。记录功耗上限、时钟状态及其他GPU组负载。
2. 在服务启动前记录NVML基线并开始采样；启动后等待真实Ready，记录Ready单独快照；确认配置生效、KV dtype正确、Ember每rank LOAD capture为0。
3. 用下面的`run`测一次；采样线程一直覆盖客户端执行到最后原始SSE时间戳之后至少3.1秒。`benchmarks run`本身不采NVML，需调用现有`MemorySampler`包裹执行；结束后用`summarize_memory(rows, raw, before, ready)`保存`memory.json`及`memory-samples.jsonl`。
4. 先保存计数/输出，再正常关闭本任务服务，保存Ember`load-evidence/final.json`及外部日志/计数；检查源码身份未变、GPU已清空，进入下一组。

```bash
# TARGET依次为vllm、ember、sglang；服务和NVML采样已按上文启动。
"$BENCH_PY" -m benchmarks run --prepared "$RUN/prepared" \
  --target "$TARGET" --scenario fixed_memory_c64 --aiperf "$AIPERF" \
  --output "$RUN/$TARGET/client" --execute \
  --allocation-id "$ALLOCATION_ID" --server-manifest "$RUN/$TARGET/server.json"

# 三组结束后汇总；显存资格和完整输出核对仍须按下文另做。
"$BENCH_PY" -m benchmarks summarize \
  --runs "$RUN/vllm/client" "$RUN/ember/client" "$RUN/sglang/client" \
  --output "$RUN/report"
```

校准阶段同样使用`run`，但改用`calibration-prepared`／`capacity_calibration`和独立输出目录。每组校准一次、正式一次，共3次短校准＋3次正式波次。请求超时沿用120秒、客户端阶段上限900秒；超时计为失败，不删掉慢请求。作业结束释放本任务claim、保留reserve；历史allocation不能复用为当前授权。

## 5. 指标、正确性与归因

主指标是**有效完成的输出token／完整HTTP批次秒数**；固定成功输出总数应为65536。失败、缺失、超限组不能进入成功吞吐排名。

| 类别 | 必报数据 |
|---|---|
| 吞吐 | usage输出token/s、请求/s、整批秒数、成功/失败/超时数 |
| 响应延迟 | TTFT均值/P50/P95/P99；请求完成时间均值/P50/P95/P99 |
| 流式延迟 | 请求平均ITL的分布；全段非空内容chunk间隔P50/P95/P99/最大；每请求最大间隔及超过100ms的次数 |
| 显存 | 每rank启动峰值、Ready、请求峰值、结束1秒/3秒；服务期是否≤24GiB；采样最大间隔 |
| 容量 | KV物理上限、实际峰值、有效token/page容量、非KV估计、KV是否饱和 |
| 执行 | 活动/等待请求数、decode实际批量分布、prefill总token/批次、prefix命中、抢占/重算/撤回计数 |
| 身份 | 版本、依赖、resolved args、源码/Runtime/归档/fixture哈希及GPU分配 |

流式指标从raw SSE的非空内容时间重算；空包、usage、DONE不算token。所有请求首token后的间隔只作补充，因为三者此时的活动批量可能不同。现有`normalize`已核对TTFT、usage和流结束；每请求最大间隔及超100ms次数由raw补算，不把当前report输出冒称已有这些字段。此轮无业务SLO，不输出未经定义的goodput。

按prompt文本关联结果，检查每条输入2048token、输出1024token、HTTP成功、无流内错误、finish/DONE完整。三框架比对全文与回分词ID；另用既有历史前32token参考检查。若BF16自由生成出现分叉，保留第一分叉及相关输出，将数值资格标为待核实，不能直接判实现错误或宣称完全一致；先定位再决定性能结果是否可用于主结论。

优先使用现成低开销计数；Ember`execution`已有budget、admission_deferrals、preemptions、planned_batch_sizes和rank_final。外部框架若缺少同口径计数，标记未知，不用字段名称相近就做定量归因，也不用TTFT反推纯排队时间。正式组不运行Nsight/完整逐步trace；只有结果矛盾时再申请针对诊断。

最终表每框架一行，至少包括：**预算合规、实际峰值、KV容量、吞吐、平均TTFT、完成P99、内容间隔P99、最大间隔、错误数**。同时报告Ember对另两者的变化百分比，不只挑有利指标。

结论判断：若Ember在合规预算内确有更多KV、较少容量等待/重算或更大有效batch且吞吐更高，则支持“显存优势转为吞吐优势”；若KV更多但吞吐未提高，应转查执行/调度；若KV容量本就接近，则说明最新版外部框架或本配置没有形成预期资源差距。只有吞吐更高而缺少容量/调度证据时，结论限定为系统性能差异。

适用说明：这是相同服务期显存上限下的一次冷突发比较，不是稳态最大吞吐、真实24GiB显卡部署或普遍框架排名；启动峰值单列，NVML采样不是硬件内存隔离，也可能漏掉短峰值。短校准不能保证长decode没有新增非KV占用，正式预算验收必须重新做；较大的batch可能恶化流式延迟。不同框架可以采用不同的正常优化和分配机制，本轮不消融具体kernel。方案仅写入文档，执行时仍需核实最新版本、有效GPU分配及实际配置。
