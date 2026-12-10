# Tokenizer 与 GPU worker 启动重叠

原 coordinator 在派发四个 worker 前导入并加载 tokenizer；h20 独立 CPU 探针测得导入3.708s、加载0.413s。假设先派发 worker，再在 coordinator 加载 tokenizer，可以把纯 CPU 工作藏入 worker 的 GPU 准备期，不增加 CUDA Driver 并发。`EMBER_TOKENIZER_OVERLAP=1` 仅调整启动顺序，完整 Ready 仍等待 tokenizer 与四rank 图/权重均就绪；默认保持关闭。复用非打包归档 `runtime-rank-packed-three-way-20261210/ember/baseline-archive`，保留 decode＋prefill InitPlan；Qwen3-32B BF16 TP4/B64/context4096、GPU0–3、LOAD物理预算32008MiB。基线和候选各一次 LOAD，服务器端 Popen→Ready 计时；原始配置、源码/Runtime哈希与dirty diff在 `experiments/runs/runtime-tokenizer-overlap-20261210/`。

| LOAD 指标 | 原顺序 | worker 先启动 |
| --- | ---: | ---: |
| Popen→Ready | 18.340 s | **13.805 s** |
| coordinator 派发完 worker | 4.159 s | 0.181 s |
| coordinator tokenizer 耗时 | 3.976 s | 4.039 s |
| rank0 图就绪（自 worker 起） | 13.005 s | 12.422 s |
| 首次单请求32 token | 0.652 s | 0.647 s |
| 四请求32 token 吞吐 | 313.913 | 314.127 token/s |
| Ready 后 NVML | 17653 | 17653 MiB/卡 |
| 请求后 NVML | 17813 | 17813 MiB/卡 |

完整启动减少 **4.535 s（24.7%）**；两组首次与正式四请求 token ID 一致，四rank七图、LOAD零capture。27项相关CPU检查通过，实验前后生产源码SHA一致。保持原权重/图/执行路径，无新SAVE；保留显式候选。实验完成后本任务GPU进程清空，既有0–3预约保持。

剩余rank0关键路径至权重就绪约12.415 s，图恢复窗口仅0.178 s。CPU探针确认 safetensors 的行切片已是零拷贝映射，17个文件的 key 顺序也与物理数据顺序一致；因此简单改用`get_tensor`或重排读取顺序不会省掉一次CPU复制。下一步先区分页故障/磁盘读取、pinned host填充与H2D的实际墙钟贡献。

适用范围：单配置各一次，尚未在其他模型、传入 tokenizer 的调用方、SAVE 或HTTP服务入口测量；这里只证明所选 LOAD 直接引擎启动。吞吐/显存是短请求单轮观测，不作通用性能排序。
