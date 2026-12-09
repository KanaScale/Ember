# 显存余量转 KV 承载与 HTTP 吞吐

已实现并验证 LOAD 物理预算覆盖，保留显式入口。相同归档、相同调度，设备预算24→32 GiB后，本轮吞吐1398.996→1785.582 token/s（**+27.63%**），实际每卡峰值多5.248 GiB，整批少10.142秒。

## 配置与结果

Qwen3-32B BF16、TP4、H20 GPU0–3；冷缓存64请求/C64，沿用冻结`long_prefill_c64`的2048-token输入，输出扩至1024、忽略EOS。两组各一次新进程LOAD，保留融合、16请求prefill容量、首token流水、接纳4ms、整批2048预算＋mixed，其余配置相同。假设：24 GiB下物理KV限制接纳，增加容量可扩大decode批量并减少后续prefill碎片。

| 指标 | 24 GiB预算 | 32 GiB预算 |
|---|---:|---:|
| 实际输出吞吐 token/s | 1398.996 | **1785.582（+27.63%）** |
| 整批HTTP时间 s | 46.845 | **36.703** |
| 平均TTFT s | 17.924 | **9.763** |
| TTFT P99 s | 34.951 | **19.488** |
| 请求完成时间均值 s | 35.439 | 36.313 |
| 请求完成时间P99 s | 46.839 | **36.684** |
| 内容间隔均值 ms | 17.122 | 25.953 |
| 内容间隔P99／最大 ms | 191.625／307.011 | 323.243／336.547 |
| 所有请求首token之后间隔P99 ms | 16.130 | 27.629 |
| 每卡Ready显存 GiB | 17.744 | 17.744 |
| 每卡请求峰值／结束3秒显存 GiB | 24.498／24.498 | 29.746／29.746 |
| LOAD引擎启动 s | 23.091 | 21.782 |
| KV物理上限 GiB／组 | 6.781／217 | 14.781／473 |
| KV实际峰值 GiB | 6.781 | 12.031 |

计时使用h20本机AIPerf 0.14.0原始`perf_ns`，整批范围为最早请求开始到最后SSE包；吞吐为usage确认的65536个输出token除以该区间。NVML以20ms目标间隔采样整个设备，Ready、请求峰值和结束3秒分别记录，未执行trim。

## 机制与实现

原预算仅允许约36条最大3071-token KV需求同时接纳；32 GiB可承载全部64条。实际容量推迟计数1052→0、抢占重算均0；decode主批次由36条987步＋28条986步，变成64条959步。prefill处理量均130460token、prefix命中均612token，但prefill批次151→65、mixed批次110→64。收益来自扩大并行承载和减少分批接纳后的prefill碎片，不是单个decode步更快。

新增`TPConfig.load_device_memory_budget_mib`／CLI `--load-device-memory-budget-mib`，默认0继承原预算。仅允许LOAD已有预算型elastic归档，SAVE原有`device_memory_budget_mib`继续参与兼容身份。覆盖字段不进入图身份；各rank准备完成后，以原`physical_kv_budget`按最紧rank、设备容量和已保存VA范围绑定共同物理组上限。KV地址/布局、图、SAVE规划、worker映射及完成边界不变，不新增capture、不复制归档。

32 GiB是吞吐配置：更大的活动集合让先进入的请求承受更长的mixed阶段和较慢的单步decode，因而平均请求完成时间及流式间隔升高；后来请求免去整波排队，TTFT、整批时间和完成P99下降。保留此容量入口，不统一提升所有部署的默认显存预算。

## 验证与复现

64项CPU检查通过，覆盖旧归档身份、上下限、36→64接纳、物理组、调度与token relay；同时修复旧`test_tp_engine`夹具缺少既有`batch_token_budget=0`的问题。两组128请求均成功结束、各生成1024token；64对完整文本及回分词ID一致，每条历史前32token文本一致。两组LOAD全部rank零capture，raw时间/NVML独立重算通过，测量前后源码、Runtime、模型元数据和归档身份相同。

服务器直接使用`/home/kanascale/Ember`，commit `a91a1bcc1e9aa0faf6fa2219751ad70a3dec4e03`加累计未提交改动；实际文件哈希、diff和状态在两组`identity-before/after.json`、`source.patch`、`git-status.txt`。沿用`experiments/runs/decode-reduce-norm-c16-20261208/archive`，没有新SAVE。入口：[kv_capacity_probe.py](../../experiments/kv_capacity_probe.py)；原数据：`experiments/runs/kv-capacity-c64-20261209/`；本地证据：[analysis.json](../../experiments/results/kv-capacity-20261209/kv-capacity-c64-20261209/analysis.json)。

```bash
CUDA_VISIBLE_DEVICES='' /data/nvme2/kanascale/envs/ember-benchmark/bin/python \
  -m experiments.kv_capacity_probe \
  --comparison-config experiments/runs/comparison-v2-20261208/config.json \
  --archive experiments/runs/decode-reduce-norm-c16-20261208/archive \
  --output experiments/runs/kv-capacity-NEW \
  --allocation-id CURRENT_VALID_ALLOCATION --gpus 0 1 2 3 \
  --aiperf /data/nvme2/kanascale/envs/ember-benchmark/bin/aiperf
```

GPU作业已清理，claim `c_50e5d048a8f045feaeaa33daa744ba2d`已释放；本轮分配为北京时间12月9日10:34–10:37，原11:00–13:00预约保留。

适用说明：固定冷C64长输入/长输出、每组一次，不能外推原512/128 C16或相对最新版vLLM/SG的排名；本轮没有重测外部框架。所有首token后的两组活动批量仍不同，不能把其间隔当等batch kernel对照。配置预算由CUDA准备时占用推导物理KV额度，不是NVML整设备硬上限，实际峰值以表中NVML为准；长期动态非KV增长仍需余量。更大的batch/context需重新SAVE规划，覆盖预算不能突破已有VA或max_batch64。
