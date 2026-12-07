# 紧凑权重布局：同配置 LOAD 对照

结论：实际显存减少 **224 MiB/卡，四卡合计896 MiB**；本轮吞吐68.601→69.794 token/s（+1.74%），没有下降。保留当前实现和显式入口，生产代码未改。

## 配置与结果

假设：schema消除的独立权重分配空隙可以转化为LOAD服务的实际显存节省。Qwen3-32B、BF16、TP4、C64、context4096、chunk128、64×2048→32；两组均开启operator resources和shared BLAS workspace，仅切换`weight_packing`，各一次LOAD。固定240组物理KV（7680 MiB/卡），同一请求预热后清空前缀/KV再计时，图诊断统一放在计时后。

| 指标 | 关闭 | 开启 | 变化 |
|---|---:|---:|---:|
| Ready NVML / 卡 | 16667 MiB | 16443 MiB | **−224 MiB** |
| 请求后 NVML / 卡 | 24315 MiB | 24091 MiB | **−224 MiB** |
| 请求后 Torch reserved / 卡 | 16054 MiB | 15830 MiB | −224 MiB |
| 吞吐 | 68.601 token/s | 69.794 token/s | +1.74% |
| 进程启动至 Ready | 20.402 s | 20.303 s | −0.099 s |
| 请求总耗时 | 29.854 s | 29.343 s | −0.510 s |
| prefill RPC 累计 | 24.910 s | 24.712 s | −0.198 s |
| decode RPC 累计 | 1.928 s | 1.921 s | −0.007 s |

时间由h20服务器`time.monotonic`采集。启动从子进程创建前至engine Ready；总耗时覆盖`generate_many`入口至返回，包括分词和调度；prefill/decode为同步RPC墙钟累计。

## 正确性与归因

- 新SAVE和两LOAD均通过完整64×32输出及28张图检查；两LOAD零capture。
- 两组输出、逐次RPC工作序列、131072 prefill/1984 decode token、批次分布、CPU放置、KV驻留均一致；前缀命中与抢占均为0。
- rank0全部7个bucket的kernel名称、二进制hash、launch尺寸及属性一致。权重精度和计算实现保持不变。
- 224 MiB同时反映在四张卡的Ready、请求后NVML和Torch reserved上，且与前一轮权重分配审计一致，归因于schema紧凑布局消除分配空隙。

## 证据与清理

- 生产仍为88份源码冻结`weight-layout-20261206/source-v2.tar.gz`，SHA256 `0021a743a4fae23367bc554aea2db492718da113de238965c8c4bf6605ecd968`；运行前后逐文件核验一致。Foundry v4和BLAS绑定库与[实现记录](2026-12-06-weight-layout.md)一致。
- 本地：`experiments/results/weight-layout-20261206/validation-evidence/`。核心入口为`comparison.json`、`{model,off,on}/summary.json`、`validation-preflight.json`、`validation-commands.json`及`graph-signatures.json`。
- 服务器：`/home/kanascale/Ember/experiments/runs/weight-layout-20261206/`，保留新SAVE归档及全部日志。
- GPU4–7 claim `c_f41ce586be3c46adaa423c420bf42578`，北京时间2026-12-07 00:07:32–00:10:38。作业已清理、claim已释放，最终四卡无进程；未取消reserve。

单轮结果只说明本配置趋势，不能证明通用或稳定提速；总耗时减少的0.510 s中约0.306 s来自prefill/decode RPC之外，因此不把全部吞吐提升归为权重布局的计算加速。`--weight-packing`保持默认关闭，开启需新SAVE；本次已补齐所测配置的GPU正确性和LOAD资格。
