# H20：FlashInfer V2 tactics 原生收益筛选

## 问题与停止条件

[Foundry Issue #52](https://github.com/foundry-org/foundry/issues/52)指出 SGLang 单 rank 迁入 V2 managed store 后，Foundry 读取的 V1 JSON 不再生成；问题单没有重测当前吞吐。先检查当前可用 H20 算子的原生调优收益，有明确收益才继续 Foundry SAVE/LOAD 适配，不复用 GB200 MoE 的历史 12%–17%。

## 实验配置

- 单 H20 GPU 4，Torch 2.14.1+cu130、FlashInfer 0.7.4；没有运行 Foundry，也没有运行模型服务。
- 真实 `flashinfer.bmm_fp8`、cuBLAS 后端，`B=1, N=K=4096, M=16/64/256`。输入为固定种子的随机 ±1/16，FP8 e4m3fn 输入，BF16 输出。
- 各形状全部输出与 FP32 矩阵乘法后转换的 BF16 参考**逐元素相等**，共 65,536 / 262,144 / 1,048,576 个元素。原始 JSON 保存完整校验状态和参考数据 SHA256，不保存百万个重复数值。
- `MeasurementPolicy(execution_mode="cuda_graph", cold_l2=False, graph_timing="amortized")`；只调三个精确 bucket。首次调优约 4.66 s，包含首次辅助模块 JIT。
- baseline 在调优前、独立空目录、`cache_scope="context"` 中捕获；51 次查询全是默认 fallback。调优后 strict replay 的 51 次查询全命中。另一个全新进程仅 replay，不再调优。
- 每张图包含同一 GEMM 的 16 次调用，以降低 Host 提交间隙的占比；每次测 200 次 graph replay，CUDA events 的时长除以 3,200 得到每算子时间。每形状按 default/tuned/tuned/default 重复三轮，每种六个样本；均在 h20 计时，完成后传回文件。
- 反复使用同一输入，是 **hot-cache 算子筛选**，不模拟逐层权重流、模型吞吐、单请求延迟或多租户性能。

## 结果

表中比值为默认时间 / 调优时间；大于 1 才代表调优更快。

| M | 调优进程默认 / 调优（µs） | 比值 | 新进程默认 / replay（µs） | 比值 |
| --- | --- | --- | --- | --- |
| 16 | 5.4176 / 5.3625 | 1.0103× | 5.2353 / 5.2321 | 1.0006× |
| 64 | 10.7377 / 10.7561 | 0.9983× | 10.5785 / 10.5775 | 1.0001× |
| 256 | 35.2084 / 35.0377 | 1.0049× | 35.0233 / 34.8694 | 1.0044× |

新进程第一次查找来自 managed store，其余来自内存；全程 51 hits / 0 misses。baseline 为 0 hits / 51 misses。缓存文件在两个进程结束后的 SHA256 完全一致，可核对没有重新发布 winner。命中报告说明 Python 层选择，**不保证后端没有内部 fallback**；本轮没有采集实际 kernel trace，不能用这些小差异宣称确定的算法加速。

## 决策

当前三种 cuBLAS GEMM 没有足以支撑适配工作的稳定显著原生收益，因此**停止这组形状的 Foundry tactics 适配**，不增加通用 export/install 格式。已有 V2 同机跨进程 replay 正常，也不等于已实现跨节点归档安装；这里没有修改 Foundry 的 V1 bootstrap。

这不否定 Issue #52 在其他模型、后端、硬件或冷缓存条件下的损失。未来只有明确目标负载和原生收益证据时再开启该路线。下一候选检查未捕获 forward 的编译开关，不扩大矩阵寻找好看的百分比。

## 复现与来源

- 脚本：[`flashinfer_tactics_screen.py`](../../experiments/flashinfer_tactics_screen.py)。先运行 `--phase tune` 写独立 cache，再用相同 `--cache`、新的 `--output` 运行 `--phase replay`；二者均要求有效 `--claim-id` 和对应 `--gpu`。
- 完整样本、coverage 和源码指纹：[结果目录](../../experiments/results/h20-2026-11-29-flashinfer-tactics)。原始日志和 managed store 保存在 h20 / 本地 `experiments/runs/flashinfer-tactics-screen-2026-11-29a`。
- GPU 4 分配 `c_22298dd67ddb4bda87da2cd56cfb7b4d`，北京时间 **18:05:23–18:05:59**；两个进程结束且 GPU 监测为空后释放。每进程上限 360 s，本轮均一次通过。
