# Ember 启动复现清单

**复现约 5 秒，测的是同机、缓存已热、新进程 LOAD，从创建进程前到四卡引擎就绪。** [历史对照](2026-12-18-cross-engine.md)记录 Ready 4.861 s、首 token 4.928 s。[反序时间线](https://github.com/KanaScale/Ember/blob/65a2a83bfe0f69c7f2dc49b7490adc067dab0729/figures/timeline/ember-startup.png)记录 4.642 s、4.706 s。两次均使用离线 SAVE 归档。

## 1. 固定测试条件

- [ ] **硬件与负载**　在 h20 上用调度器确认分配和实时空闲。历史组为 H20 4–7、CPU 90–179，按 NUMA 绑核，`OMP_NUM_THREADS=1`，每 Worker 4 个 CPU 线程、8 个权重读取线程。同机同卡顺序测，记录后台 I/O、CPU 负载和运行顺序。
- [ ] **模型与配置**　Qwen3-32B BF16，17 个权重分片，TP4，FlashInfer，上下文 4096，最大并发 64。反序组 Ember 的 `prefill_chunk_size=128`、`batch_token_budget=2048`，SAVE / LOAD 每卡规划预算分别为 24576 / 32008 MiB。固定输入文本、分词器、贪心解码、忽略 EOS 和首条输出 32 token。
- [ ] **版本与产物**　保存实际命令、环境变量、commit、未提交差异、驱动、依赖版本及权重、Runtime、扩展库、归档身份。反序组用 Ember `0d2268b`、Foundry v4、Torch 2.14.1+cu130、FlashInfer 0.7.4、Transformers 5.19.0、`service-20261217/archive-p17a`。核对 `complete.json`、各 rank 归档、原生权重传输库和 BLAS 工作区库。更换模型、并行布局、图配置或不兼容的构建后按[手册](../../GUIDE.md)重新 SAVE。

## 2. 逐框架准备缓存

| 检查 | 正式计时前的操作 | 留下的证据 |
|---|---|---|
| ☐ Python 字节码 | 在实际虚拟环境中预生成或复用有效的 `.pyc`。预热与正式运行使用相同解释器、源码和缓存目录。若启动器固定加 `-B`，另行准备字节码 | 记录 `-B`、`PYTHONDONTWRITEBYTECODE`、`PYTHONPYCACHEPREFIX`。抽查主进程及 Worker 是否大量现场编译源码 |
| ☐ 依赖文件页缓存 | 预先访问实际会用到的 Python 包、PyTorch、动态库和后端文件 | 记录 Worker 导入耗时、进程树读盘量和重大缺页 |
| ☐ 权重页缓存 | 检查全部分片驻留，记录是刚预读还是已有完整加载历史 | 分片数、驻留字节、上次访问方式。只预读权重也要单独标注 |
| ☐ 编译缓存与归档 | 按各自配置准备 AOT、JIT、算子缓存或 SAVE 归档，确认正式进程实际复用 | 记录路径、命中、重新编译和在线捕获情况 |

**统一顺序**　每个引擎在正式组前按相同配置完整启动一次，跑相同的短请求后退出，确认所有 Worker 和 GPU 上下文已释放。复核缓存，再创建全新进程测一次。准备成本单列。测首次启动或仅预读权重时另设组，保留原始结果和顺序。

## 3. 核对 LOAD 和计时

- [ ] **实际生效**　逐 rank 查 `rank_startup` 中的 `stages` 和 `graph_materialize`。核实完整执行镜像、InitPlan、原生分块传输、提前 CUDA 初始化、分词器与 Worker 并行、通信和图外算子准备。反序组每卡 `execution_image.weights=515`、`weight_pipeline.chunks=245`、`prefill_plan_source=archive`、`prefill_plan_calls=22`，预热前向和 `cuda_capture_calls` 均为 0。
- [ ] **计时边界**　用服务器单调时钟，在父进程创建子进程前取零点。分别报全组 Ready、首 token、首条完成的累计时间。另列请求发出后的 TTFT、HTTP `/health` 和引擎内部 `startup_seconds`，记录探针是否开启。跨卡按关键边界取最晚时刻。
- [ ] **输出与性能**　核对首条及另外 4 条短请求的 token ID 和文本。验收优化时另按 [C64 稳态协议](2026-12-12-steady-transfer.md)检查输出吞吐、有效并发、抢占和请求期显存。保留命令、进程时间戳、逐卡日志、输出和运行前后身份核对结果。

**偏慢时先分段**　对照[缓存排查](2026-12-23-startup-cache.md)，反序组在 3.159 s 开始读权重、4.480 s 完成传输、4.642 s 就绪。读得晚先看主进程和 Worker 导入、CUDA、地址映射与读取放行。传得慢查文件页访问历史和主机读盘。传完后仍慢查图交接、算子准备及最晚就绪的 rank。

**适用范围**　上述版本、计数和时刻用于定位历史配置差异，其他模型按实际优化选择核对。新对照统一缓存准备流程，保留各框架原生优化并记录差异。历史时间线未统一验证所有框架的字节码缓存，约 5 秒只代表特定热缓存条件下的新进程启动，不能作为完全冷启动承诺。
