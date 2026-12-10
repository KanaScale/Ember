# LOAD 权重流水的 CPU 线程控制

Qwen3-32B BF16 TP4/B64/context4096、GPU0–3、原非打包归档，decode＋prefill InitPlan、tokenizer/worker 重叠和其余既有能力均开启。假设每 rank 默认 90 个 PyTorch CPU 算子线程使四路 64 MiB pinned host 权重拷贝争用；仅设置 `EMBER_WORKER_CPU_THREADS=4`。最终源码/Runtime/归档一致、同一工作区顺序执行，关闭/开启各一次 LOAD。计时在 h20 实验子进程，从 Popen 到 `TensorParallelEngine` 构造完成并写 Ready；请求也在 h20 同进程测量。原始身份、命令、逐 rank 数据和输出在 `experiments/runs/runtime-weight-path-20261210/{runtime-threads-default,runtime-threads-four}/`。

| 指标 | 默认线程数 | 每 rank 4 线程 |
| --- | ---: | ---: |
| Popen→Ready | 14.468 s | **11.840 s** |
| rank0 权重就绪，自 worker 起 | 13.064 s | **10.393 s** |
| rank0 权重流水总时长 | 7.031 s | **4.569 s** |
| rank0 host 拷贝累计 | 3.976 s | **1.393 s** |
| 首次单请求 32 token | 0.647 s | 0.663 s |
| 四请求 32 token 吞吐 | 310.44 | 317.08 token/s |
| Ready 显存 | 17,653 MiB/卡 | 17,653 MiB/卡 |

启动缩短 **2.628 s（18.2%）**。两组首次和四请求输出逐 token 一致；四 rank 各七图、LOAD 零 capture，Python 编译和 `git diff --check` 通过。最终两组关键源码 SHA 和 dirty diff 相同，唯一切换的是 worker 线程参数；候选保留为显式环境入口，不改归档或新增权重文件。

定位运行显示原路径每 rank 约 4.0–4.3 s host 拷贝、0.6–0.8 s 切片、9–23 次 major fault。直接从 pageable 映射页 H2D 虽然省掉 host 拷贝，却把提交侧拖到约 4.8–5.1 s，Popen→Ready 14.458→15.031 s，已撤回；NUMA0 绑定 14.681 s，也无收益。`OMP_NUM_THREADS=1` 仅到 14.204 s；四线程使 host 拷贝显著缩短，故改为 worker 内 `torch.set_num_threads`，不强制设置整个服务的 OMP 环境。诊断开关 `EMBER_WEIGHT_PROFILE=1` 留在权重管线，默认不采集。

适用范围：单模型、单配置、单次成对 LOAD，计时边界是直接引擎 Ready，不等同 HTTP `/health`；首次请求和吞吐小幅差异不能认定为稳态收益。当前仅通过显式开关启用，尚未在其他 GPU/TP 配置上默认化。CPU pytest 在所用 Python 环境中未安装，因此本轮以完整 GPU 输出及语法/差异检查验收。GPU0–3 进程已清空，既有预约保持。
