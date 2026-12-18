# 原始 SGLang + Foundry LOAD：TinyLlama TP4 单轮对照

2026-12-05，北京时间。用户要求旧版 SGLang + Foundry LOAD、不使用我们的新适配，TinyLlama TP4、25 输入/32 输出、并发1、GPU0–3，只测一轮。

## 结果

| 指标 | 原始 SGLang + Foundry LOAD（本轮） | Ember LOAD（上一轮合格结果） |
|---|---:|---:|
| Engine API 构造至可用 | **15.804526 s** | **11.756603 s** |
| 预热后一次同步生成耗时 | **75.524 ms** | **55.996 ms** |
| 输出吞吐，32 / API完成时间 | **423.71 token/s** | **571.47 token/s** |

这两次单轮结果中，Ember API启动少4.047922秒（25.61%），输出吞吐高34.87%。**Ember未重跑**，引用同日11:42–11:43的[精度修正后合格结果](2026-12-05-bf16-residual.md)；SGLang于12:09测量，不是同时交错A/B或稳定排名。没有第二个正式请求、重复取优或删去outlier。

两组正式请求的完整32个token完全相同；SGLang新SAVE/LOAD及LOAD预热/正式请求也全部一致。只支持本提示的输出一致，不由此推断两个框架通用精度等价。

## 计时与配置

执行前假设：原始基线能在TinyLlama上原生持久化运行，与Ember比较API启动及C1吞吐；比较的是框架/Runtime整体，不单独归因某种优化。正确性/真实LOAD检查失败即停止，无回退结果充当LOAD；作业570秒工作截止、600秒有界清理。

- 相同checkpoint：`/home/kanascale/models/TinyLlama-1.1B-Chat-v1.0`，BF16、TP4、GPU0–3。使用上一轮冻结的同一prompt和token序列，tokenizer及SGLang实际返回均确认25输入；greedy、ignore_eos=True、输出32，并发1。
- 同context64、max running/batch16、decode bucket1/2/4/8/16、chunked prefill128、配置KV总容量640token。
- SGLang关闭radix、prefill CUDA Graph、FlashInfer allreduce fusion；保留原始Foundry pins、overlap等原有能力。原pins实际为`disable_custom_all_reduce=True`、`enable_torch_symm_mem=True`，不是不使用AllReduce。
- Ember使用page16、640物理slot中624可用于请求；SGLang page1、配置640token。Ember采用本轮前已验收的FP32残差/BF16 GEMM，SGLang保留原始BF16路径，不能把比较当成同kernel消融。
- 全部计时在h20用`perf_counter`。启动为已导入Engine类后，构造调用开始→全部初始化完成、API可用；**不是Popen→HTTP health**。构造器内部导入仍计入，外部导入排除。本次SGLang外部模块导入另记录9.064102秒，不把15.805秒描述为完整进程启动时间。
- 请求为一次blocking `generate(prompt)` 完成区间，包含tokenization、prefill、调度、decode与返回处理，没有HTTP/SSE。Ember引用同类blocking `generate_many([prompt])` 完成区间。各自父进程模块导入与功能初始化分工不同，该边界不代表同等初始化工作量。
- SGLang新SAVE只用于准备与输出校验，构造45.895265秒，含首次构图/编译；不混入LOAD比较。新进程LOAD后一次非计时预热，再唯一一次正式测量。radix关闭，正式返回cached_tokens=0；Ember引用C1冷前缀结果，命中也是0。未清磁盘/JIT缓存。

## 原始基线身份及真实恢复

SGLang固定commit `b8eab207d843333be3a5a6739678dd59fe47e89a`，使用此前由git archive导出的干净源码：

`/home/kanascale/Ember/experiments/runs/stock-load-20261204/sglang-original/python`

Foundry使用相同旧基线保留的原始wheel包：

`/home/kanascale/Ember/experiments/runs/stock-load-20261204/stock-runtime`

执行前及执行后6972个SG源码文件、26个Foundry文件均匹配冻结身份；Foundry的26个文件另外重新匹配原wheel RECORD。原始0.1.0rc5构建指纹：

- hook SHA256：`e66444086bdac852dcdeff1b06b97b9450a70df2e49e5510c9d7b741cf446dc9`
- ops SHA256：`adc1f5b44d6def18af6e0f79bebe4f33a4ff1b32dc8dda2b17e0561c1c62f542`

Python仍为`sglang-foundry-seeded-b8eab`；依赖未升级。实际`sglang.__file__`与`foundry.__file__`指向上述路径。SG子进程PYTHONPATH仅含原SG/Foundry；清除继承的EMBER/FOUNDRY/SGLANG适配变量及LD_PRELOAD，由原始集成自己设置必要运行环境。没有Custom AR恢复overlay、compact-load helper、新memcpy预热、Ember原生Runtime或worker观测补丁。外部测量脚本只调用原生Engine API，没有改类、打补丁或注入Ember模块。

四rank均记录`Loaded 5 SGLang graphs`，无`continuing natively`回退。每个实际bucket归档含90个MemcpyNode、45处`multimem_all_reduce_kernel`名称；符合原始Torch Symm路径。每rank3个topology模板、2个按需成员。局部计时保留：原始Runtime Phase1约1.3ms，Phase2为12.5–15.3ms；SG框架Loaded窗口约15–17ms。Ember上一轮原生graph_build为14.470–21.610ms，完整materialize为约1.136s含warmup。边界不同，不将四rank相加，也不将API启动差额全部归因于构图速度。

原始SGLang日志出现Torch Symm同group多stream警告；本轮未修改原基线来消除警告，没有实际挂起且输出校验通过。该单请求结果不保证更复杂并发场景没有问题，原日志完整保留。

## 证据和清理

服务器目录：`/home/kanascale/Ember/experiments/runs/stock-tinyllama-20261205`。入口：[外部API测量脚本](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/stock_tinyllama_api_benchmark.py)。计划、原始SAVE/LOAD summary、完整日志、import路径、解析后的server args、基线身份/RECORD核验、归档审计、对照计算和scheduler记录均保存；65份完整归档文件留服务器并记录SHA256。本地精简证据位于`experiments/results/h20-2026-12-05-stock-tinyllama/evidence/`，20文件逐项SHA核验通过。

作业12:07:19–12:09:40，共141.378秒，退出0。每次启动查询有效分配，使用GPU0–3预约`r_569cb3a5063a45e291b3cf8d8442c5dc`（2026-12-05 10:00–13:00，北京时间）；结束后本任务进程及这些GPU进程为空。没有新claim，按用户要求保留reserve。没有修改任一推理框架、没有升级旧基线、没有提交/推送。
