# CUDA primary context 与 worker 导入重叠

Qwen3-32B BF16 TP4/B64/context4096、GPU0–3、同一非打包归档。沿用 decode＋prefill InitPlan、tokenizer/worker 重叠、早期权重 H2D、权重期8线程/服务期4线程。假设每个 worker 的首次 CUDA context 初始化约2.7s，可从收到启动请求前就与 Python/PyTorch 导入并行。`EMBER_EARLY_CUDA_INIT=1` 使 worker 启动时在独立线程调用 Driver `cuInit`、`cuDeviceGet`、`cuDevicePrimaryCtxRetain`；主线程在首次 `torch.cuda.set_device` 前 join，退出时 `cuDevicePrimaryCtxRelease`。NVIDIA 文档确认 primary context 与 CUDA Runtime 共享：[Driver API](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__PRIMARY__CTX.html)。

同源码/dirty diff/Runtime/归档各一次直接引擎 LOAD，h20 同机子进程 Popen→Ready 计时。原始配置、关键SHA、四rank阶段、首次及四请求输出在`experiments/runs/runtime-early-cuda-20261210/`。

| LOAD 指标 | 原时序 | 提前 primary context |
| --- | ---: | ---: |
| Popen→Ready | 10.656 s | **9.436 s** |
| rank0 首次设备就绪，自 worker 开始 | 2.697 s | **1.568 s** |
| rank0 模型就绪 | 5.660 s | **4.574 s** |
| rank0 权重就绪 | 9.248 s | **7.968 s** |
| 首次单请求32 token | 0.642 s | 0.639 s |
| 四请求32 token 吞吐 | 315.55 | 317.00 token/s |
| Ready / 请求后显存 | 17,653 / 17,813 MiB/卡 | 相同 |

启动少**1.220s（11.5%）**。候选 Driver 初始化耗时约2.74s，其中主线程只等待约1.56s，实际与导入重叠约1.17s。四rank各七图、LOAD零capture，首次和四请求 token ID 全同；35项相关CPU回归通过。该时序只影响当次进程的上下文建立，不改变SAVE、图、权重和服务调度。

同机 HTTP `/health` Popen→Ready 配对为**11.026→10.122s（少0.904s）**；首次32-token请求1.678→1.956s，四请求吞吐418.22→422.03 token/s，Ready显存17,653MiB/卡相同。针对候选首次请求偏慢另做一次定位复测，启动9.924s、首次1.796s、四请求420.70 token/s；三组首次与四请求文本一致，四rank零capture。worker各阶段均在Ready前完成，未见初始化成本整体后移。原始服务端单调时钟、请求时间和退出记录在`experiments/runs/runtime-early-cuda-http-20261210/`。

适用范围：单模型/配置，直接引擎及HTTP各一组配对，候选首次请求另有一次定位复测；首次请求差异不能判定为稳定回退或收益。primary context引用在worker正常关闭后释放；不同驱动、CUDA版本和异常退出路径未完成更广泛验证。GPU0–3任务进程清空，05:00–06:00 UTC追加预约及既有后续预约保留。
