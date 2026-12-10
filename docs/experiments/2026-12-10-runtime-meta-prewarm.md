# CUDA 初始化窗口内预热模型元数据

Qwen3-32B BF16 TP4/B64/context4096、GPU0–3，同一非打包归档和已启用的 InitPlan、tokenizer/worker 重叠、早期权重 H2D、权重期8线程/服务期4线程、提前 CUDA primary context。假设首次创建 PyTorch meta 模块约1s，可放进 worker 原本约1.5s 的 CUDA 初始化等待窗口。`EMBER_MODEL_META_PREWARM=1` 仅在 `EMBER_EARLY_CUDA_INIT=1` 时创建临时 meta Linear/Embedding，随后照常构建模型，不改变参数、图、权重或 SAVE 合同。独立 CPU 探针显示：未预热时首次模型元数据构建1.065s；预热0.985s后构建0.134s，说明工作被前移而非省略。

同源码/Runtime/归档配对各一次 LOAD，h20 同机单调时钟。直接引擎 Popen→Ready **9.277→8.637s（少0.640s，6.9%）**；rank0预热0.942s，CUDA join 1.509→0.628s，模型就绪4.575→3.706s，权重就绪7.824→7.222s。首次32-token请求0.640→0.708s，四请求吞吐316.81→313.33 token/s。两组首次和四请求 token ID 一致、各rank恢复七图、LOAD零capture。身份、阶段、输出在 `experiments/runs/runtime-meta-prewarm-20261210/`。

HTTP `/health` Popen→Ready **9.625→8.723s（少0.902s，9.4%）**；首次32-token请求1.734→1.724s，四请求吞吐411.57→419.42 token/s。Ready显存17,653MiB/卡、请求后17,707MiB/卡均相同；首次和四请求文本一致、四rank零capture。原始时间、环境、身份与退出记录在 `experiments/runs/runtime-meta-prewarm-http-20261210/`。相关35项 CPU pipeline 回归通过，保留为显式开关。

同轮另试权重 staging 的连续同类型 tensor 直接字节复制，HTTP启动9.925→10.763s、四请求吞吐416.74→405.01 token/s，输出与显存一致但没有收益；生产改动已撤回。原始结果保留在 `experiments/runs/runtime-host-memcpy-http-20261210/`。

适用范围：一个模型/配置，直接引擎及HTTP各一次配对；直接引擎首次请求单次偏慢，HTTP未复现，不能据此判断稳定回退。启动收益来自当前 CUDA 与 CPU 首次使用的相对时序，其他驱动、框架环境尚未验证。GPU任务进程清空后，13:22:29取消GPU0–3的13:00–14:00预约`r_ed5bdcc6944244c4934bdd6bd7c868c2`；独立的14:00–17:00预约保留。
