# EP C4：Ember 与 SGLang + Foundry（2026-12-12）

Qwen3-30B-A3B BF16，h20 H20 GPU4–7，EP4、attention DP4、最多4条常驻请求，context4096。Ember 为 TP1×EP4，使用当前完整累计优化和 `ep-vocab-shard-20261211/archive-vocab-shard-v2`；SGLang + Foundry 为 TP4/EP4/attention DP4，使用 DeepEP low-latency、DeepGEMM、FA3 和 Foundry 图恢复。两组顺序 LOAD；进程启动至 `/health` Ready 在服务器用单调时钟计时。首次16-token请求后，两组都以四并发、每条16 token 预热各 rank，再测 C4：四个不同提示各输出128 token，以首提交至末完成墙钟计算512 token总吞吐。Foundry SAVE另计，不混入 LOAD。

| LOAD 组 | Popen→Ready | C4 墙钟 | C4 输出吞吐 | Ready 显存合计 |
| --- | ---: | ---: | ---: | ---: |
| Ember | **10.528 s** | **0.746 s** | **686.195 token/s** | 75,108 MiB |
| SGLang + Foundry | 37.372 s | 1.034 s | 495.045 token/s | 98,776 MiB |

在这组配置下，Ember Ready 少26.844 s（71.8%），C4吞吐高38.6%。Ember四 rank LOAD 均零 capture；Foundry四 rank 各恢复1个 batch=1 decode图，请求日志确认 `cuda graph: True`。两组 C4 各完成512 token。Foundry SAVE Ready 42.591 s，归档108,368,785字节；Ember使用既有 SAVE 归档。

首轮只做单条16-token预热，Ember Ready10.430 s、C4为661.715 token/s；Foundry Ready35.173 s、C4仅212.224 token/s。日志确认图已恢复并执行，四请求首次访问其余 rank 的成本显著；因此上表采用两组相同的四请求预热条件。首轮与正式复测原始文件分别在服务器数据盘 `experiments/runs/ep-c4-foundry-20261212/` 和 `experiments/runs/ep-c4-foundry-warm-20261212/`，包含命令、环境、请求、日志、图归档及前后身份。复现入口为 [`runtime_ep_foundry_c4_warm.py`](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_foundry_c4_warm.py)；脚本 SHA256 `6bac82d00fa4d9dcd741832a2fdb516cac7d4bfa90ca8168f82e52cd2a29fcb7`。

Ember实际开启 tokenizer overlap、early CUDA init、meta prewarm、InitPlan、权重传输 overlap、fused MoE、attention DP、device relay、小专家、执行融合、输入 staging、计划复用、词表分片及5ms接纳窗口；打包权重关闭。Ember归档 `complete.json` SHA256 `0efc4bdac1826630fffcece5b7dedafea9d2812023599d4ee4f76cd86257b52e`。Foundry 使用官方上游 SGLang Python 源码 `3e966530a8fdbe60585f36e6898be27d94546b28`，独立环境中 `sglang 1.0.0` 原生模块与 `foundry-core 0.1.0`；预热进程先行、再独立 SAVE/LOAD。服务器 Ember HEAD `b95805039828cc7091abbbb8705f81e63eac64b3`、未提交 diff SHA256 `cc0f3f66603de77b9ac3d9a36a0530579c66ae67eff4f6fb053941e34e4fb2a7`，测量前后身份相同。GPU4–7实验进程已清空；本轮未创建 claim，原预约 `r_4b1928cd531944619aa1a0c6b557e51b` 保留。

适用范围：每组一次正式预热测量，单模型、单硬件及上述服务参数；两组并行拓扑、专家通信和算子后端不同，不能将差值单独归因于 Foundry 或图恢复。SGLang 组为上游 Python 源码与稳定版原生模块组合，非完整同提交构建。两组 API 输出格式不同，本轮核对了请求完成和 token 数，未做跨框架逐 token 等价审计；吞吐包含请求和服务调度时间，不是纯 GPU kernel 吞吐。
