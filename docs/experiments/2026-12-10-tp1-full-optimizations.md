# TP1 累计 prefill 优化后的 LOAD（2026-12-10）

Qwen3-32B BF16、h20 GPU0、TP1、max_batch4、context4096、1025 KV blocks、FlashInfer。沿用现代 worker Runtime、非融合 InitPlan、tokenizer/worker、提前 CUDA、meta 预热、精确 CuTe norm、权重 CPU/H2D 流水及线程配置；新增单 rank 的 operator resources、prefill/decode 并发、worker 准备、整段及页尾 prefill 持久化图、QKV 融合、末层 KV 裁剪、跨请求合批、首 token relay、mixed forward，并设置 `EMBER_PREFILL_INIT_PLAN=1` 将 prefill 初始化前移至 SAVE。权重打包明确关闭。TP4 对称通信、decode reduce-norm、共享 BLAS workspace 等不适用于此 TP1 配置。

| TP1 LOAD | Popen→HTTP Ready | Ready 显存 | 归档磁盘 |
|---|---:|---:|---:|
| 原配置，同份生产源码 | 9.521 s | 67,787 MiB | 27 MiB |
| 累计 prefill 优化 | **8.422 s** | 68,365 MiB | 71 MiB |

同源码单轮对照少 **1.099 s（11.5%）**，Ready 显存多578 MiB，归档多44 MiB。之前原配置的一次 LOAD 为9.429s；本轮新 SAVE 至 Ready 为15.735s，未混入 LOAD。新配置将 LOAD 的 prefill warmup forward 从1次降至0次，图恢复窗口由约0.042s增至0.250s，worker `graphs_ready` 由约7.945s降至6.764s。图恢复增加的工作仍被前移初始化带来的省时覆盖；不能将端到端差值归给单一开关。

新归档 `complete.json` 明确包含 `prefill_decode_overlap`、`worker_prepare_overlap`、`prefill_graphs`、`prefill_tail_graphs`、`prefill_qkv_fusion`、`prefill_kv_only`、`coalesce_prefill` 和 `operator_resources`。两组16-token文本一致；新配置另做四并发32-token请求，四条与既有 TP4 参考逐字相同，实际规划 batch4 共31次；LOAD CUDA capture 为0。12项相关 CPU 测试通过。新归档 SHA256 `ab2b5d3b016ea93801cfa4cdb5dbb7142e0e65a6da2d71558c3ddae352cacd39`。

生产改动：`TPConfig`/CLI 允许 TP1 使用这组现有 prefill 机制；单 rank 无跨卡 gather buffer 时，prefill 图资源登记跳过该可选 buffer。实验入口为 [`runtime_tp1_full_optimizations.py`](../../experiments/runtime_tp1_full_optimizations.py)，复用原计时与四请求验证脚本。h20 原始证据在 `experiments/runs/runtime-tp1-full-20261210-retry2/`：两组命令、摘要、profile、日志、源码身份与新归档；第一次参数错误和第二次缺少 gather buffer 的失败日志分别保留在同名前缀及 `-retry1` 目录。生产源自 `b95805039828cc7091abbbb8705f81e63eac64b3` 上未提交增量，具体 diff 与关键源码哈希在 `identity_before.json` 和 `identity_after.json`。GPU0 作业进程已清空，预约保留。

适用范围：单模型、单配置、每组一次；本轮未重新测稳态吞吐。新增能力保持显式开关，需要新 SAVE，旧单卡归档不能承载新图。此处“全部”指当前 TP1 可组合的已保留 prefill/启动机制，权重打包及 TP4 专属或与本配置互斥的机制除外。
