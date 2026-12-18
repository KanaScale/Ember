# EP attention DP 十六常驻请求验收（2026-12-12）

Qwen3-30B-A3B BF16，h20 H20 GPU0–3，TP1×EP4，16 个不同提示各输出 128 token。假设：把 `--max-batch 16` 作为服务常驻请求上限，每 rank 固定 4 行注意力/KV，专家层汇集 16 行，可消除原四槽配置在 C16 的排队瓶颈。沿用此前完整累计优化（fused prefill、attention DP、设备 relay、精确路由、执行融合、输入打包、页表计划复用、词表分片、启动/H2D 流水、5ms 接纳）；新容量需要重新 SAVE。服务器同机以单调时钟测 Popen→Ready 和首请求提交至末请求完成的输出吞吐。

| Ember LOAD 配置 | 常驻上限 | Ready | C1 | C4 | C16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原合格配置 | 4 | 10.731 s | 181.352 | 648.046 | 676.323 |
| 新配置 | 16 | 10.326 s | 169.074 | 530.335 | **967.080** |

吞吐单位为输出 token/s。C16 相比四槽配置提升 **43.0%**；同日十六槽 SGLang 1.0.0 为 1873.875，vLLM 0.35.0 每 DP 副本四槽、总量约十六槽为 1085.047。新配置的 C4 下降 18.2%：此前原生小专家 kernel 只处理全局 4 行，新 16 行形状使用 CuTe fused MoE，仍有多行专家 kernel 的优化空间。

实现取消 `--ep-attention-dp` 的四请求限制。`ep_local_batch` 按每 rank 所需行数向上取 2 的幂，coordinator 给请求稳定分配 rank/行并以独立哑行填空；worker 按本地行数准备图、gather 容量与设备 token 槽。原生小专家仅在全局 4 行时使用，其他形状转到现有 CuTe fused MoE。首次新容量试跑虽得 C16=1142.584，却因小专家错误处理 16 行而输出分叉，**不计入有效性能结果**；修正后重新 SAVE/LOAD 得到上表数据。

新 SAVE Ready 12.635 s、每 rank capture 3 个图；LOAD 四 rank capture 均为 0。C1/C4/C16 共 21 条请求与原合格 Ember 结果逐 token 一致，均输出 128 token；请求审计见数据盘 `experiments/runs/ep-max-requests16-v3-20261212/output-audit.json`。新归档为同目录 `archive-ep16`，`complete.json` SHA256 `3dac8620b96837a240ca90b2ce7ef94faf152b4d3c39701be9803f4ac6baf1d8`。原始请求、命令、环境、同机计时和前后源码身份见该目录；服务器 HEAD `b95805039828cc7091abbbb8705f81e63eac64b3`，未提交 diff SHA256 `f5563723a582324a4782f4f9d116e148dc24f8a299ba0a605d762e11f29dcd5b`。验收入口：[脚本](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_max_requests16_acceptance.py)。相关 CPU 检查 39 项及 6 个子测试通过，GPU0–3 claim 已释放。

边界：每档在同一 LOAD 服务内顺序测一次，容量变化同时改变图形状和专家算子，不能把全部增幅单独归因于排队；SGLang/vLLM 数值来自同日独立实验进程。当前验证覆盖此模型、硬件和 16 常驻配置，不代表任意 `max_batch` 的吞吐或数值资格。
