# vLLM + Foundry 双层 fork 实测

**Qwen3-32B TP4 用 23.069 秒就绪，30.468 秒返回首 token。** 同一 Foundry 归档下，EngineCore 与 4 个 Worker 都切换为 fork 后，Ready 提前 15.292 秒，首 token 提前 13.722 秒。与原生 vLLM + fork 相比，首 token 提前 2.517 秒。

[对比图](../../experiments/results/vllm-foundry-fork-20261224/comparison.png) · [分段计时](../../experiments/results/vllm-foundry-fork-20261224/timings.json) · [离线复核](../../experiments/results/vllm-foundry-fork-20261224/audit.py) · [实验适配](../../experiments/results/vllm-foundry-fork-20261224/sitecustomize.py)

| 指标 | Foundry + spawn | Foundry + fork | 原生 vLLM + fork |
|---|---:|---:|---:|
| 引擎 Ready | 38.361 s | 23.069 s | 32.956 s |
| 首 token | 44.190 s | 30.468 s | 32.985 s |
| 首条 32 token 完成 | 44.462 s | 30.740 s | 33.236 s |
| 发出首请求至首 token | 5827.3 ms | 7395.7 ms | 26.5 ms |
| C64 稳态输出 token/s | 1719.9 | 1717.0 | 1779.3 |
| 有效并发 | 64.00 | 64.00 | 64.00 |
| 长请求期峰值 MiB/卡 | 32123.7 | 32123.7 | 31953.7 |

## 时间花在哪里

- **进程创建和导入。** 从派发 EngineCore 到进入构造函数，5.976 → 0.137 秒。从派发首个 Worker 到全部进入构造函数，6.541 → 0.043 秒。两层进程启动合计 12.529 → 0.190 秒，解释 Ready 差值的 80.7%。统计 EngineCore 与四个 Worker，torch 和 vLLM 根模块各自的重复执行次数从 5 降至 0。
- **进入 Worker 后。** 到设备初始化开始的时间从 1.486 降至 0.004 秒。Worker 构造完成到开始按配置初始化的间隔从 1.297 降至 0.007 秒，其中 spawn 的 EngineCore 花了 1.215 秒安装 Foundry 钩子。设备初始化开始至 Worker 构造完成均约 11.04 秒。
- **首请求。** 原生组在 Ready 前直接加载四份 AOT 编译产物。两组 Foundry 都在首请求期间才加载它们，同时记录到 Triton 的 `_compute_slot_mapping_kernel` JIT。Foundry + fork 组的 torch.compile 计时为 7.07 秒。与原生 fork 相比，Ready 提前 9.887 秒，有 7.369 秒被 Ready 后的等待抵消。

## 复现与核验

2026-12-24 在 h20 GPU 4–7、CPU 90–179 顺序执行 Foundry fork、Foundry spawn、原生 fork。每组预热后新建进程正式计时一次。BF16、上下文 4096、每批最多 2048 token、并发上限 64、FlashAttention、约 32 GiB/卡。17 个权重分片均驻留，复用 Python 字节码与 AOT 缓存。服务器单调时钟从创建主进程前开始计时，分别记录 AsyncLLM 构造返回、首 token 和首条完成。5 条短请求后执行 128 条各 1024 token 长请求，稳态取中间 65,536 个 token。

Foundry 使用 vLLM `eed7819a2580`、既有 `decorators.py` 补丁、Foundry `pr_exact_20261118` 和 PyTorch 2.11.0+cu130。复用 [12 月 18 日两阶段 SAVE](2026-12-18-cross-engine.md) 的 `vftp/archive`，保留 `FOUNDRY_LOAD_ALLOW_COMPILE=1`。两组的主进程预加载 CUDA hook，CuTe 架构探测改走 NVML，安装钩子时重新设置图预热次数为 0。前两次 fork 预热依次暴露父进程提前初始化 CUDA 和多一次预热导致回放地址偏移 2 MiB 的问题。适配仅用于实验。两组均跳过 KV profiling，逐 rank 恢复 7 个 Decode 图规格（1、2、4、8、16、32、64），未记录到新图捕获。

两组 fork 的 133 条回答逐 token、逐文本一致。Foundry spawn 与 fork 在 131,232 个输出 token 中只有首条的第 16 个不同，分别为 `graph` 和 `Graph`。fork 命中了原生参考，未通过历史 Foundry 首条的严格匹配，保留该记录。各组前后代码与归档核对通过，GPU 4–7 清理后无进程，保留原预约。

本次为热缓存新进程的独立引擎测试，未计 SAVE 和 HTTP。原生 vLLM 0.35.0 与 Foundry 专用分支的模型执行器、图配置和显存比例（0.315 和 0.305）有差异，KV 容量分别为 208,896 和 195,152 token。两者的差值只适合比较整套配置。每组一次，日志未见抢占提示，未单独采集抢占计数。
