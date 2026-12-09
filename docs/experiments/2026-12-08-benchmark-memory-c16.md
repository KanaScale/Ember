# C16 三框架实际显存与吞吐

结论：当前固定配置下，Ember请求期整卡采样峰值平均 **17.633 GiB/卡**，相对SGLang 1.0.0的35.383少 **50.17%**，相对vLLM 0.34.0的39.197少 **55.02%**。吞吐850.87 token/s，对SG **+6.83%**、对vLLM **-4.99%**。本轮实际测到两组明确显存节省，旧基线和全部原始结果保留。

## 配置与计时

2026-12-08，服务器主目录HEAD `a91a1bc`及当前benchmark未提交成果；Ember生产源码/Runtime身份前后不变。Qwen3-32B BF16、H20 GPU4–7/TP4、context4096，同批16条不同prompt，512输入/128输出，C16一波。三框架各新进程各测一次，沿用上一轮资源/调度设置及已有编译缓存，不增加请求预热；Ember复用现有归档LOAD，SG/vLLM原生启动。运行前再次核实PyPI最新稳定版与实际安装版本一致。

NVML每20ms采样`nvmlDeviceGetMemoryInfo.used`，取整卡实际占用，包含CUDA上下文、缓存池、外部VMM及空卡背景；不是Torch allocated或配置预算。Ready是在服务健康检查通过后、正式请求前的快照。请求期为AIPerf raw SSE中首请求发出到最后收到packet，同机`perf_counter_ns`对齐；结束后取首个超过1秒、3秒的样本。保留prefix/KV和allocator缓存，不调用trim/empty_cache。吞吐为每组2048输出token/同一请求区间，服务启动不计入。

## 实测

单位GiB/卡，表内为四卡平均；每卡空卡背景均为0.502747 GiB，三组完全相同。

| 框架 | Ready | 请求期采样峰值 | 结束后约1s | 结束后约3s | 输出token/s | 平均TTFT ms | SSE内容间隔P99 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ember LOAD | 17.006 | 17.633 | 17.633 | 17.633 | 850.87 | 1055.30 | 38.64 |
| SGLang 1.0.0 | 34.467 | 35.383 | 35.383 | 35.383 | 796.51 | 1129.98 | 133.11 |
| vLLM 0.34.0 | 39.031 | 39.197 | 39.197 | 39.197 | 895.58 | 755.14 | 209.06 |

四卡**同一时刻总峰值**：Ember 70.530、SG 141.533、vLLM 156.788 GiB；Ember分别少 **71.003 GiB** 和 **86.258 GiB**。本轮三组结束后均保持请求期峰值水平，不能把请求完成等同于显存全部释放。

扣除相同空卡背景后，平均请求峰值净增占用为Ember 17.130、SG 34.881、vLLM 38.694 GiB/卡。该口径用于区分空卡背景与服务带来的新增占用，主表保持整卡口径。

| 框架/GPU | Ready GiB | 请求峰值GiB | 后1s GiB | 后3s GiB |
|---|---:|---:|---:|---:|
| Ember LOAD / GPU4 | 17.006 | 17.633 | 17.633 | 17.633 |
| Ember LOAD / GPU5 | 17.006 | 17.633 | 17.633 | 17.633 |
| Ember LOAD / GPU6 | 17.006 | 17.633 | 17.633 | 17.633 |
| Ember LOAD / GPU7 | 17.006 | 17.633 | 17.633 | 17.633 |
| SGLang 1.0.0 / GPU4 | 34.491 | 35.430 | 35.430 | 35.430 |
| SGLang 1.0.0 / GPU5 | 34.538 | 35.524 | 35.524 | 35.524 |
| SGLang 1.0.0 / GPU6 | 34.538 | 35.524 | 35.524 | 35.524 |
| SGLang 1.0.0 / GPU7 | 34.303 | 35.055 | 35.055 | 35.055 |
| vLLM 0.34.0 / GPU4 | 39.031 | 39.197 | 39.197 | 39.197 |
| vLLM 0.34.0 / GPU5 | 39.031 | 39.197 | 39.197 | 39.197 |
| vLLM 0.34.0 / GPU6 | 39.031 | 39.197 | 39.197 | 39.197 |
| vLLM 0.34.0 / GPU7 | 39.031 | 39.197 | 39.197 | 39.197 |

## 配置解释与验证

Ember物理预算24GiB、KV按需提交；SG chunk2048、mixed-chunk、正常通信路径、mem-fraction0.6、max-total-tokens262144、prefill图关闭；vLLM max-num-seqs64、max-num-batched-tokens2048、gpu-memory-utilization0.4。全部命令及实际依赖保存在`server.json`。显存差主要应从这些配置下的KV预留/驻留和执行资源策略理解，不能解释为模型权重缩小。尤其vLLM日志中的可扩展KV/容量预算不能代替物理测量；本轮NVML直接确认其请求峰值39.197GiB/卡。

48条请求完整通过，文本及重新分词token ID与历史参考一致；Ember各rank LOAD零capture。30项服务器CPU检查通过，涵盖请求窗口排除初始化峰值、后1/3秒选择及同时总峰值。原始NVML和SSE离线重算与`memory.json`逐字段一致，各组空卡compute进程为空、模型/Runtime身份不变。

请求期分别采到120/128/114条样本；最大实际间隔20.460/20.636/20.821ms；单次四卡查询最大耗时2.539/3.915/3.927ms。结束后快照实际位于末packet后1.012–1.016秒和3.003–3.019秒。采样线程位于独立的benchmark控制进程，不向模型执行路径插入CUDA同步。

## 证据与复现

服务器：`experiments/runs/benchmark-memory-c16-20261208/`。汇总`memory-comparison.json`，各组`memory.json`、`memory-samples.jsonl`、`client/normalized.json`、`client/measure/profile_export_raw.jsonl`、`output-check.json`；完整版本、分配及清理记录一并保留。本地：`experiments/results/benchmark-memory-c16-20261208/artifacts.tar.gz`。

沿用[compare入口](../../benchmarks/compare.py)，追加`--sample-memory`；[采样实现](../../benchmarks/memory.py)、[使用说明](../../benchmarks/README.md)。本轮命令：

```bash
/data/nvme2/kanascale/envs/ember-benchmark/bin/python -m benchmarks.compare \
  --comparison-config experiments/runs/comparison-v2-20261208/config.json \
  --output experiments/runs/benchmark-memory-c16-20261208 \
  --aiperf /data/nvme2/kanascale/envs/ember-benchmark/bin/aiperf \
  --allocation-id r_1e040be9d20241aa93e7598c4a624bfc --sample-memory
```

复用GPU4–7 reserve（北京时间2026-12-08 18:00–19:00），无新claim。全部本任务作业已于19:00前清理，scheduler确认四卡无进程，reserve保留。

边界：各组一次短批次，20ms采样峰值可能漏掉更短瞬时峰值；未单独做采样开/关消融，不声称零采样开销或统计显著性。结论是当前配置完成同一负载时的真实显存差，包含KV容量/预留策略差异，不代表相同KV容量或将SG/vLLM预算压低后仍有相同比例优势，也不代表最大并发容量排名。结束后未手动回收，不能外推trim后的最低占用；SSE尾间隔不等于kernel耗时。
