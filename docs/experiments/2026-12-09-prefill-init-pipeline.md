# prefill 初始化前移至 SAVE

## 目标与实现

在已验证的非 fused decode InitPlan 基线上，Qwen3-32B TP4 LOAD 的权重就绪→prefill ready 仍有约1.7–1.8 s。假设：小采样 prefill 与预算诊断 prefill 的首次执行可在 SAVE 进入同一个初始化记录窗口，LOAD 重放驱动分配事件并仅绑定当前进程的 FlashInfer planner，跳过两次模型前向。新方案沿用原 GraphManager、权重流水线和 Runtime v4；`EMBER_PREFILL_INIT_PLAN=1` 在 `EMBER_NONFUSED_INIT_PLAN=1` 与 prefill graphs 已启用时把 `bf16-paged-tp` 合同修订为2，要求新 SAVE。前移的 eager warmup 在 prefill 图 capture 之前运行，临时禁用尚未创建的图重放；归档与实际推理仍走同一图路径。

GPU前置假设为同一Qwen3-32B BF16 TP4/B64/context4096、LOAD物理预算32008MiB、现有全部执行优化；仅改变 prefill 初始化阶段。服务端单调时钟测 Popen→Ready、首次单请求和四请求32输出token的完成时间。完整命令、commit/dirty diff、源码与 Runtime 哈希、两组新归档及原始日志均在 h20 `experiments/runs/runtime-prefill-init-bind-20261209/`；脚本为 `experiments/runtime_startup_pipeline_gpu.py`。

## 结果

首次候选 SAVE 成功，LOAD 在 `WorkerPreparation` 发现 FlashInfer wrapper 的 `_backend` 未绑定而停止；日志保留于 `runtime-prefill-init-20261209`，claim正常释放。InitPlan只重放驱动事件，不还原 Python wrapper 状态；随后在LOAD增加一次不执行模型的plan绑定（四rank 0.66–0.75ms），重新新SAVE及同源码基线/候选LOAD各一次。

| 指标 | 原 decode InitPlan | 再加 prefill InitPlan |
| --- | ---: | ---: |
| Popen→Ready | 19.920 s | 18.277 s |
| 首次单请求32 token | 0.311 s | 0.627 s |
| Ready＋首次请求 | 20.231 s | 18.904 s |
| 四请求吞吐 | 316.631 | 317.252 token/s |
| Ready 后 NVML | 17693 | 17653 MiB/卡 |
| 请求后 NVML | 17821 | 17813 MiB/卡 |

LOAD启动少 **1.643 s（8.25%）**，即使首次请求增加0.316 s，Ready至该请求完成仍少1.327 s。四组SAVE/LOAD的首次与正式4×32输出逐token一致；四rank七图检查通过，两次LOAD均零capture，候选LOAD四rank的prefill warmup forward为0。相关25项CPU测试通过。

随后只保留LOAD的小采样prefill预热、继续跳过预算诊断prefill：同源码新SAVE/LOAD各一次，Popen→Ready 19.812→19.439 s（少0.373 s），首次请求0.313→0.315 s，Ready后每卡少40MiB，输出与零capture通过。小预热本身约1.477 s，吞噬多数启动收益；该变体已撤回，生产文件恢复到上表成功候选的逐字节SHA，证据在 `runtime-prefill-small-20261209/`。全部本任务claim已释放，GPU 4–7 无残留进程，既有预约未改。

适用范围：这是单配置、每组一次的模型结果；四请求吞吐差异仅作观测，NVML是Ready和请求后采样而非请求期峰值。新候选仍为显式实验入口，尚未对长请求、首次流式TTFT、完整logits或其他后端取得资格；首次请求约0.316 s回退需纳入启用策略，不能只按Ready时间判定收益。
