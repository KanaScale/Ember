# 设备与通信初始化分解 · Qwen3-32B TP4

**vLLM 的分布式初始化耗时 2.474 s，其中 PyNCCL 占 65.8%，导入后端占 22.2%。Ember 的主通信窗口为 342.5 ms，主要用于建立对称显存映射和融合通信工作区。四个 rank 的这一段都与权重读取及传输重叠。**

[12 月 24 日时间线](https://github.com/KanaScale/Ember/blob/d4afea9a107270cec8d0a2c66f199bddc8cfd7bf/docs/experiments/2026-12-24-startup-timeline.md) · [本次逐卡记录与分段时间](../figures/2026-12-26-device-init.csv) · [历史分段](https://github.com/KanaScale/Ember/blob/d4afea9a107270cec8d0a2c66f199bddc8cfd7bf/figures/timeline/stages.csv)

| 计时区间 | 原图 | 12 月 26 日复测 |
|---|---:|---:|
| vLLM 的整个 `Worker.init_device` | 5,203.3 ms | 5,463.2 ms |
| 其中设备选择及首次 CUDA 访问 | 2,386.7 ms | 2,582.4 ms |
| 其中分布式环境初始化 | 2,415.5 ms | 2,473.7 ms |
| 其中分布式返回后的准备 | 401.1 ms | 407.2 ms |
| Ember 的 Decode 通信与融合归一化 | 334.7 ms | 342.5 ms |

## vLLM 的 2,473.7 ms 分布式初始化

[Worker](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu_worker.py#L502-L639) 创建分布式环境。[TP 通信器](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/device_communicators/cuda_communicator.py#L90-L166)单独占 2,403.6 ms。四个 rank 进入该构造函数的时间相差不到 0.04 ms，各自耗时相差不到 0.14 ms。

| 互斥部分 | 耗时 | 探针定位 |
|---|---:|---|
| 后端导入 | 549.7 ms | `flashinfer_all_reduce` 的导入占 548.2 ms，其中 FlashInfer 顶层包执行占 507.6 ms |
| PyNCCL 初始化 | 1,628.0 ms | `ncclCommInitRank` 建立通信器 1,167.5 ms，首次预热 457.1 ms，其余约 3.3 ms |
| Torch 对称显存通信器 | 100.9 ms | 其中跨卡 rendezvous 93.3 ms |
| FlashInfer AllReduce 对象构造 | 2.4 ms | 日志到 19:02:08 才报告融合归一化工作区就绪，已离开 `init_device` |
| Custom AllReduce | 121.8 ms | 其中 MNNVL 缓冲区 rendezvous 85.4 ms |
| 其他建组、协调与调用间隙 | 70.9 ms | TP 通信器之前 47.3 ms，之后 22.8 ms，内部其余约 0.9 ms |

[PyNCCL 的首次预热](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/device_communicators/pynccl.py#L165-L194)对单元素张量做一次 AllReduce。`self.all_reduce(data)` 主机调用占 436.9 ms，紧随其后的流同步占 0.36 ms。该调用包括首次调用相关的主机和库工作，不能当作单元素稳态通信耗时。四个后端的日志描述可选分派顺序，不能据此判断请求期全部命中。

**分布式窗口以外**　`torch.accelerator.set_device_index` 占 2,581.9 ms，里面的 `_lazy_init` 占 2,275.1 ms。返回后另一个 407.2 ms 窗口中的 `freeze_gc_heap` 占 328.1 ms，矩阵运算预热占 64.5 ms，工作区与执行器占 10.8 ms。

## Ember 的 342.5 ms 主通信准备

[Worker](../../ember/distributed/worker_runtime.py#L490) 从进入 `_bind_decode` 到发布 `communication_monotonic`。本组使用 Gloo 控制组和 `multimem` 归约，按镜像恢复通信分配状态，Decode、Prefill 的通信预热均为零。

| 互斥部分 | 耗时 | 探针定位 |
|---|---:|---|
| 进入主通信至开始交换对称显存映射 | 69.5 ms | 其中 `flat_storage` 分配占 66.0 ms |
| [对称显存 rendezvous](../../ember/distributed/collective.py#L111) | 153.3 ms | 建立当前进程的对端映射，包含各卡等候会合 |
| 复位、复现临时分配及校验等 | 2.2 ms | 保持 SAVE 记录的地址和分配游标 |
| [ReduceNorm](../../ember/distributed/reduce_norm.py#L9) | 117.4 ms | 创建融合工作区占 117.1 ms，其中 `McastGPUBuffer` 占 113.3 ms，供 AllReduce、残差加法与 RMSNorm 融合执行 |
| 发布通信就绪 | 0.1 ms | 结束时间取 Worker 记录的通信时间戳 |

**各 rank 的实际耗时**　rank 0–3 分别为 513.7、513.7、342.4、514.0 ms。最早 3.541 s 进入，最晚 3.712 s 进入，四卡在 4.055 s 附近结束，结束时刻相差约 0.06 ms。时间线使用最晚结束减最晚开始。最早到达的卡在分配、映射等环节花了更多时间，不能将整个 172 ms 差值都归于屏障等待。

**在这个窗口之外**　[后台 CUDA 主上下文初始化](../../ember/distributed/bootstrap.py#L46)用时 2.831 s，绑定设备时等该线程返回最多 0.051 ms。[预先加载后端](../../ember/models/exact_cute_norm.py#L47)用时 399.7 ms，其中 `flashinfer.comm` 导入 176.6 ms。随后设备绑定窗口 70.5 ms，Gloo 建组 21.0 ms，Foundry 准备 217.6 ms。独立 Prefill 通信另占 91.2 ms。各 rank 的 Decode 通信区间都处于本卡读权重和异步 H2D 窗口内。

## 测量与校验

h20 GPU 4–7、CPU 90–179，Qwen3-32B BF16、TP4、上下文 4096、并发 64。按原图固定 vLLM 0.35.0（Torch 2.14.0、FlashInfer 0.7.6.post1、NCCL 2.30.7），Ember `0d2268b` 加现场未提交改动（Torch 2.14.1+cu130、FlashInfer 0.7.4、Foundry v4、`archive-p17a`）。原图以来五个已记录的 Ember 文件有差异，涉及 Worker 派发、协调器和权重加载，新增传输选项未启用。通信核心源码、图归档、原生传输库及 BLAS 库已核对。每个引擎先用独立字节码目录预热 5 条、退出并释放 GPU，确认 17 个分片驻留，随后启动新进程测量一次。正式组各 133 条的 token ID 和文本与历史参考一致，计时窗口内四个 Worker 的源码编译计数均为零。

| 框架 | 预热进程 Ready | 正式 Ready | 首 token | 首条 32 token | 稳态 token/s | 平均在途 | 请求峰值 MiB/卡 |
|---|---:|---:|---:|---:|---:|---:|---:|
| vLLM | 64.780 s | 45.990 s | 46.017 s | 46.265 s | 1779.79 | 64.00 | 31953.69 |
| Ember | 10.645 s | 4.733 s | 4.800 s | 5.050 s | 1895.53 | 64.00 | 32563.69 |

vLLM 四个 rank 均命中 AOT。Ember 每卡绑定 515 个视图、245 次 H2D、22 个 Prefill 计划，零在线捕获、零模型预热前向、零抢占。每组运行前后身份一致，均清理完毕。使用已有预约 `r_ee0be0d0e05446d687e95ea28300fc98`（北京时间 2026-12-26 19:00–20:00），未创建 claim，预约保留。

[同机驱动](../../experiments/device_init_detail/runner.py) · [局部探针](../../experiments/device_init_detail/detail.py) · [分段复算](../../experiments/device_init_detail/analyze.py)。h20 工作区下 `experiments/runs/device-detail-20261226/{Vwarm,V,Ewarm,E}` 保留命令、输入输出、版本、缓存和资源回执、运行前后哈希、`detail-*.tsv` 调用与行事件、`sources-*.tsv` 源码位置及原时间线探针。服务器上运行 `python3 -B experiments/device_init_detail/analyze.py` 可复算 CSV。

**口径**　沿用服务器单调时钟及原始边界，增加 CPython 3.12 局部调用与行事件，未额外插入 GPU 同步。每个阶段的时间线耗时为四卡最晚结束减最晚开始，CSV 还含各卡起止和耗时，嵌套区间不能相加。正式进程的 Ready 和首 token 均从创建进程前计时，稳态取中间 65,536 个输出 token。两次测量有主机负载、版本和探针差异，分项解释本次观测，不能精确反推旧图、更不能把两行之比当作通信加速比。
