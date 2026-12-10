# 权重加载期 CPU 线程与服务期分离

Qwen3-32B BF16 TP4/B64/context4096、GPU0–3、相同非打包归档和已有 decode＋prefill InitPlan、tokenizer/worker 重叠、早期 H2D 流水。假设权重 host 拷贝能从更多 CPU 算子线程获益，但服务请求无需继承该线程数。对照保持 `EMBER_WORKER_CPU_THREADS=4`；候选只在模型建好至权重/图物化完成期间设 `EMBER_WEIGHT_CPU_THREADS=8`，Ready 前恢复4。最终同源码、dirty diff、Runtime和归档各一次 LOAD；h20 子进程测 Popen→直接引擎 Ready。原始身份、配置、逐rank计时和输出在 `experiments/runs/runtime-phase-threads-20261210/`。

| LOAD 指标 | 全程4线程 | 权重8 / 服务4线程 |
| --- | ---: | ---: |
| Popen→Ready | 10.954 s | **10.756 s** |
| rank0 权重就绪，自 worker 起 | 9.537 s | **9.346 s** |
| rank0 pinned host 拷贝累计 | 1.772 s | **1.236 s** |
| 首次单请求32 token | 0.651 s | 0.618 s |
| 四请求32 token 吞吐 | 310.69 | 316.90 token/s |
| Ready / 请求后显存 | 17,653 / 17,813 MiB/卡 | 相同 |

启动单次少 **0.197 s（1.8%）**，权重就绪提前0.191s。首次和四请求 token ID 全同，四rank各七图、LOAD零capture；相关35项CPU `unittest`通过。只增加运行期线程数切换，无SAVE、归档或权重布局变化，保留为显式候选。此前保持8线程贯穿服务的试验虽有10.948→10.565s启动改善，四请求吞吐却为316.09→307.83 token/s；阶段切换使服务期仍使用四线程。

另在同一 h20 服务脚本以 HTTP `/health` 验 Popen→Ready。首个4线程基线13.233s，rank0 host准备4.857s，属异常慢值；候选8/4为11.133s、host准备2.157s。针对该异常仅复测4线程基线一次，得到11.429s、host准备2.866s。按复测基线比较，HTTP启动再少**0.296s**；首次32-token请求1.779→1.707s，四请求吞吐416.45→415.20 token/s，Ready显存17,653MiB/卡相同。三组首次及四请求文本一致、四rank零capture，服务器脚本保存逐请求计时和进程清理于`experiments/runs/runtime-phase-threads-http-20261210/`。原13.233s不用于收益归因。

另试 CUDA 初始化与 meta 模型构建并行。首次配对候选11.158s、基线12.898s，但基线 host 拷贝异常升至3.853s；基线定位复测恢复到10.716s、host拷贝1.677s。候选模型就绪5.851s，对照5.755s，未缩短该阶段；并行 meta 构建在四rank竞争下约3.8s，单进程CPU探针1.18s。已撤回预建与 collective 重新绑定代码，仅保留分段计时。当前启动主要仍受首次 CUDA 初始化约2.6s、模型构建约2.8s和权重流水约3.1–3.5s影响。

适用范围：单模型/配置、各组单次正式测量，HTTP基线因异常另做一次定位复测；启动改善只有约0.2–0.3s，暂不默认启用，也不作跨模型收益承诺。服务性能仅四请求短负载单轮。GPU0–3进程清空，既有预约保留。
