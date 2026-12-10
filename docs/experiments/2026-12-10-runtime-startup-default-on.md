# 启动优化默认开启与独立关闭验收

Qwen3-32B BF16 TP4/B64/context4096、GPU0–3。此前[六轮四组LOAD](2026-12-10-runtime-startup-switch-stability.md)已显示meta预热和精确CuTe绑定各自在6/6轮缩短Ready，且请求期无稳定回退。本轮把`EMBER_MODEL_META_PREWARM`、`EMBER_EXACT_CUTE_NORM`改为默认`1`，显式`0`关闭。meta预热依赖的`EMBER_EARLY_CUDA_INIT`亦默认`1`、可显式`0`关闭；关闭提前CUDA时meta预热没有可重叠窗口。精确CuTe默认只选择已验证的Qwen3-32B BF16/TP4/H20静态签名及原CuTe后端，其他配置沿用原norm绑定。

未设置上述三个变量时重新SAVE，生成`norm_dispatch` v2归档；LOAD恢复此归档。分别设置`EMBER_MODEL_META_PREWARM=0`仍使用v2归档、设置`EMBER_EXACT_CUTE_NORM=0`使用原v1归档；两项都关亦使用v1归档。其余InitPlan、tokenizer/worker重叠、早期H2D、权重期8/服务期4线程固定。h20同机单调时钟记录HTTP Popen→`/health` Ready、首次32-token请求与四请求吞吐，每组一次；正式LOAD均验证输出、四rank零capture及Ready/请求后显存。

| 设置 | Ready s | 首次请求 s | 四请求 token/s | 归档 |
| --- | ---: | ---: | ---: | --- |
| 默认全开，无三个启动变量 | **8.121** | 1.755 | 424.52 | 新v2 |
| 仅meta关闭 | 9.326 | 1.705 | 417.13 | 新v2 |
| 仅精确CuTe关闭 | 8.721 | 1.718 | 415.82 | 原v1 |
| 两项关闭 | 9.934 | 1.792 | 422.37 | 原v1 |

无变量SAVE用时18.439s；LOAD rank0记录meta预热0.972s、提前CUDA等待0.536s、原CuTe函数绑定0.984s、权重就绪6.509s。新归档合同为v2及`direct-installed-cute-functions-v1`，四rankLOAD均零capture；仅meta关闭的四rank均无预热阶段，仅CuTe关闭仍保有meta预热。四组请求文本相同，Ready每卡17,653MiB、请求后17,707MiB一致。36项相关CPU检查、语法与`git diff --check`通过。原始命令、环境、源码身份、SAVE/LOAD、阶段与清理在h20 `experiments/runs/runtime-fixed-startup-default-20261210/`及`experiments/runs/runtime-fixed-startup-single-off-20261210/`；脚本为`experiments/runtime_fixed_startup_http.py`与`experiments/runtime_fixed_startup_switch_off.py`。GPU进程已清空，既有预约保留。

适用范围：默认路径的收益趋势由前述六轮对照支持，本轮是代码默认值变更后每组一次的正确性与配置验收，不把表中单轮请求期差异当稳态结论。精确CuTe改变`norm_dispatch`合同；v2归档须保持该路径，旧v1归档需设置`EMBER_EXACT_CUTE_NORM=0`或重新SAVE。当前只对已验证签名自动选精确CuTe；其他设备、模型和FlashInfer安装仍走原路径。提前CUDA默认开启影响所有TP worker，可用`EMBER_EARLY_CUDA_INIT=0`关闭，此时meta预热虽默认开启但不运行。
