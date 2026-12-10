# 原 CuTe norm 函数精确绑定

Qwen3-32B BF16 TP4/B64/context4096、GPU0–3；保留 InitPlan、tokenizer/worker 重叠、提前权重 H2D、权重期8/服务期4线程、提前 CUDA context 与 meta 预热。假设：`PreparedNorm` 导入 FlashInfer 根包与 norm 包的广入口耗时约1.6s，直接绑定安装包中相同的 `rmsnorm_cute` 和 `fused_add_rmsnorm_cute` 原函数，可减少 LOAD 关键路径。h20 同机单调时钟计 HTTP Popen→`/health` Ready、首次32-token请求和四请求吞吐；每组一次。

`EMBER_EXACT_CUTE_NORM=1` 在 H20 上用轻量 namespace 加载原 kernel 源模块，不执行 FlashInfer 根包、norm 包及 kernels 包的广入口；其他已使用子模块照常导入。`PreparedNorm.run/add` 仍调用安装包的原 CuTe 函数和相同参数。SAVE 将原 norm 入口及两个 kernel 源文件 SHA256、CuTe/PDL/设备能力与绑定方式写入既有 `norm_dispatch` v2 合同；LOAD 必须匹配新归档。CUDA Graph 二进制沿用原持久化路径，不另存 norm 权重或二进制。旧合同 v1 和未设置开关的路径不变。

| LOAD 对照 | 原路径 | 精确 CuTe 绑定 |
| --- | ---: | ---: |
| 同一旧归档 HTTP Ready | 8.729 s | 8.021 s |
| 新 SAVE 归档 HTTP Ready | 8.831 s | **8.226 s** |
| 新归档首次32-token请求 | 1.729 s | 1.799 s |
| 新归档四请求吞吐 | 420.00 | 414.16 token/s |
| Ready／请求后显存 | 17,653／17,707 | 相同 MiB/卡 |

新合同 SAVE 用时18.239s；rank0 `PreparedNorm` 1.629→0.983s、权重就绪7.083→6.579s。新 SAVE 四rank各捕获29图；新 LOAD 四rank均零capture，首次及四请求文本与原路径相同。单卡 BF16 宽128/5120的 RMSNorm、fused add 输出及残差原始字节 SHA256 均与原 FlashInfer 入口一致。32项相关 CPU 检查通过。原始身份、阶段、命令、日志与结果在 h20 `experiments/runs/runtime-exact-cute-http-20261210-v2/` 和 `experiments/runs/runtime-exact-cute-save-http-20261210/`；复现入口为 `experiments/runtime_exact_cute_http.py`、`experiments/runtime_exact_cute_save_http.py`、`experiments/runtime_exact_cute_numeric.py`。保留显式 opt-in，未设为默认。

后续与 meta 预热的[六轮交叉对照](2026-12-10-runtime-startup-switch-stability.md)确认：该开关在meta关闭/开启时Ready均6/6轮更快；首次请求与四请求吞吐没有稳定回退。

适用范围：此处为该 H20 模型配置及每组单轮；新归档对照同时改变归档身份，旧归档对照用于隔离导入效果。首次请求单轮增加0.071s、四请求吞吐下降1.4%，六轮中未持续出现，仍不代表任意负载等价；轻量 namespace 跳过第三方包入口，其他执行签名尚未验收。该方案不主张省去 CUDA Graph 二进制或改变 norm 算术，原后端以外的设备/环境不启用。
