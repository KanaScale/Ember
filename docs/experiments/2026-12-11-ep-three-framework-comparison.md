# EP4 三框架启动、吞吐与显存对照（2026-12-11）

Qwen3-30B-A3B 官方 BF16 权重，h20 H20 GPU4–7，四卡纯 EP4，context4096，最多四条并发。Ember 为 TP1×EP4、FlashInfer 0.7.4，使用已有 fused EP SAVE 归档的 LOAD，开启 tokenizer/early CUDA/meta 预热、权重 CPU/H2D 流水、EP InitPlan、`--overlap-weight-loading`、`--ep-fused-moe` 和 `EMBER_EP_EAGER_PREFILL=1`；权重打包关闭。SGLang 1.0.0 为 TP4×EP4×attention DP4，vLLM 0.35.0 为 TP1×DP4×EP4，均使用独立上游安装。SGLang 环境为 Torch 2.14.1 / FlashInfer 0.7.4 / Transformers 5.19.0；vLLM 环境为 Torch 2.14.0 / FlashInfer 0.7.6.post1 / Transformers 5.22.2。SGLang `--mem-fraction-static 0.4 --max-total-tokens 16384`；vLLM `--gpu-memory-utilization 0.4 --enable-ep-weight-filter`；Ember 1025 个 16-token KV 块。

服务器本机 `perf_counter_ns` 从进程 Popen 计至 HTTP `/health` 返回200；服务 Ready 后先提交一条16-token请求，再同时提交四条不同提示，各生成128 token。聚合吞吐为512个实际输出 token 除以首个请求发送至末个响应完成的墙钟。NVML 在首次请求和四请求期间每50ms采样；下表显存为四卡中的最高值，单位 MiB。

| 组别 | Popen→Ready | 首次16 token | 四请求墙钟 | 聚合输出吞吐 | Ready 显存/卡最大 | 请求峰值/卡最大 |
|---|---:|---:|---:|---:|---:|---:|
| Ember LOAD | 8.526 s | 0.322 s | 1.941 s | 263.731 token/s | 19,819 | 20,335 |
| SGLang 首轮 | 228.101 s | 0.099 s | 1.195 s | 428.612 token/s | 20,392 | 20,906 |
| SGLang 缓存就绪 | 228.309 s | 0.098 s | 0.824 s | 621.068 token/s | 20,392 | 20,906 |
| vLLM 首轮 | 461.446 s | 0.162 s | 0.963 s | 531.662 token/s | 39,659 | 40,173 |
| vLLM 缓存就绪 | 65.423 s | 0.164 s | 0.960 s | 533.132 token/s | 39,655 | 40,169 |

五组均完成首次16 token 和四请求共512 token；Ember LOAD 各 rank `capture_calls=0`。缓存就绪口径下，Ember Ready 分别为 vLLM 的 1/7.67、SGLang 的 1/26.78；请求期吞吐分别为 vLLM 的49.5%、SGLang 的42.5%。SGLang 两次 Ready 稳定，prefill/decode CUDA Graph capture 日志约74/41秒；其吞吐两次差异较大。vLLM 首轮拉取 FlashInfer 文件、编译 `moe_utils` 并 autotune，缓存就绪 Ready 从461.446降至65.423秒。Ember 启动优势明确，当前纯 EP4 长输出吞吐仍低于两套框架。

原始证据位于数据盘 `/data/nvme2/kanascale/Ember/experiments/runs/ep-three-framework-20261211/`：各组 `command.json`、`run.log`、`summary.json`，Ember `profile.json`，公共 `fixture.json`、`identity_before.json`、`identity_after.json`。首轮实验前后身份文件 SHA256 相同，commit `b95805039828cc7091abbbb8705f81e63eac64b3`；缓存就绪复测只为实验脚本添加单组入口，服务命令不变。四卡完成后无进程；14:00–17:00（北京时间）GPU4–7 reserve `r_697bf31f9c644058a7b7947c531306c4` 按用户要求保留。

适用范围：单模型、单机、四条短提示各128 token，每组一次；SGLang 因首轮吞吐差异、vLLM 因首次 JIT 和下载各补一次相同配置。吞吐数字含 HTTP/调度开销，SGLang 428.6–621.1 token/s 的差异未归因，不能据此断言稳定吞吐排名。vLLM 的显存包括其 0.4 GPU 内存预算下预留的 KV，三框架物理 KV 容量与 attention 分发方式不完全相同，显存差不能全部归因于权重或 Runtime；此前 Ember 对 HF 的逐 token 等价尚未通过，见 [EP 数值验收](2026-12-11-ep-three-gaps.md)。
