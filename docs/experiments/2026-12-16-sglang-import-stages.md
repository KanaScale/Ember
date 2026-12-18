# SGLang + Foundry 的分进程、按算子与渐进导入

2026-12-16 · Qwen3-32B BF16 TP4 · [P0 导入计划](2026-12-16-sglang-import-plan.md) · [全量时钟表](../../experiments/results/sglang-stages-20261216/timings.csv) · [逐 rank 复算](../../experiments/results/sglang-stages-20261216/analysis.json)

**保留 P0 作为外部框架的推荐配置，P1–P3 留在实验入口。** 完整方案将 Engine 导入从 8.974 秒缩短到 6.351 秒，首条正确 32 token 却从 17.967 秒延长到 19.264 秒，复测 19.397 秒。三组单项关闭均慢于同版 P0。

## 最终版 LOAD 对照

| v6 配置 | Engine 导入 | 最晚 Worker 导入完成 | 最晚接收配置 | 最晚进入权重绑定 | Ready | 首 token | 首条 32 token | C64 输出 token/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P0 | 8.974 | 9.610 | 10.129 | 12.675 | 16.645 | 17.764 | **17.967** | 1801.54 |
| P0 + P1–P3 | 6.351 | 9.740 | 9.921 | 14.036 | 17.955 | 19.012 | 19.264 | 1799.71 |
| 关闭 P1 进程分工 | 9.137 | 9.635 | 10.352 | 12.838 | 16.791 | 17.868 | 18.121 | 1800.75 |
| 关闭 P2 算子按需导入 | 6.752 | 10.019 | 10.027 | 13.903 | 17.847 | 18.918 | 19.171 | 1800.51 |
| 关闭 P3 渐进导入 | 7.600 | 9.760 | 9.887 | 13.097 | 17.073 | 18.151 | 18.404 | 1800.88 |
| 完整方案复测 | 6.424 | 10.085 | 10.114 | 14.104 | 18.039 | 19.145 | 19.397 | 1801.19 |

时间单位为秒。Engine 导入列是耗时，其他时间为 h20 单调时钟上从创建进程前算起的时刻。各 Worker 列取四个 rank 在该事件的最晚时刻。v6 六组启动 / 请求显存峰值均为 31,916.5 / 32,196.5 MiB 每卡。完整方案两次稳态吞吐相对 P0 为 −0.10% / −0.02%。

## 时间花在哪里

1. **主进程先到，Worker 仍在导入。** [原移植路径](../../experiments/sglang_port_workers.py)在主进程导入 SGLang 前就拉起四个 Worker。完整方案使 Engine 到达派发入口从 9.215 提前到 7.677 秒，此处已导入的模块从 7,568 降到 5,407。最慢 Worker 完成导入从 9.610 变为 9.740 秒。全员接收配置只提前了 0.208 秒。
2. **额外耗时集中在权重绑定之前。** 从全员收到配置到全员进入绑定，P0 用 2.546 秒，完整方案用 4.114 / 3.989 秒。P0 的 rank 0 最早收到配置，完整方案两次均最晚，落后其余 rank 约 0.9 秒。rank 0 日志中的并行初始化耗时为 1.98 → 3.10 / 2.98 秒。关闭 P1 后 rank 0 又最早接收，初始化用 2.13 秒，首条完成仍比 P0 晚 0.154 秒。
3. **传输确实覆盖了部分导入。** 在四个 rank 分别核对权重提交、导入前后和数据就绪时刻，完整方案两次各有 133–143 毫秒的导入落在权重传输窗口内。最晚进入绑定至首条完成，P0 用 5.292 秒，完整方案用 5.228 / 5.294 秒。这一段的变化不足以抵消前面的延迟。

## 实现和消融

[实验入口](../../experiments/sglang_import_stages.py)离线生成独立导入目录和哈希清单，复用 [P0 执行器](../../experiments/sglang_import_plan.py)与原 SAVE。各组共用离线 Transformers 索引、Qwen3 优先注册、并行拉起、按 rank 提前初始化 CUDA、索引与原生异步传输、延后等待。保留原生模型、调度、算子与图恢复路径。

- **P1** 用可被 spawn 解析的函数转发调度、反分词、DP 和专家备份入口。Engine 派发时不再加载调度器，反分词进程自行加载实现。
- **P2** 从 FlashInfer 和 CuTe DSL 的导出语句生成 227 / 27 项按需解析映射。延后量化目录、FP4、FP8、SM90、专家通信和图像处理相关导入。Engine 派发时已避开 GEMM 和 MoE。Worker 仍经 `LoRAOverlapLoader → LoRAManager → FusedMoE → topk` 引入 `flashinfer.fused_moe` 和 `flashinfer.gemm`，经 `all_configs → deepseekvl2` 触发视觉依赖。模型初始化后各 rank 模块总数从 7,672 降至 7,159，模型模块保持 14 个。
- **P3** 在 Engine 派发后解析分词和模板管理器。在 Worker 提交权重传输后导入实际注意力后端、采样和图初始化模块，恢复前解析四个 FlashInfer 注意力入口。恢复和请求期直接调用原算子。

先整体测试，再按实测依赖修订。v4（`d0a768e1aefd`）先完整后 P0，首条 18.176 / 17.843 秒。v5（`689157cde016`）将 BF16 校验触发的量化枚举延至使用点，反序 P0 / 完整 / 关闭 P3 为 17.950 / 18.247 / 18.327 秒。可见 GPU 的调用栈又发现 SM90 探测引入 GEMM。v6（`a2d1b09ff62f`）延后该探测并调整 CuTe 与图像相关导入。依次测完整、P0、关闭 P2、关闭 P1、关闭 P3，因并行初始化耗时增加补测一次完整方案。

## 验证与复现

- h20 GPU 4–7，CPU 90–179，同卡顺序运行，热页缓存，新进程 direct Engine LOAD，32 GiB/卡，context 4096，163,840 KV token，FlashInfer，混合批，Torch 对称内存。关闭 Prefill 图捕获、FlashInfer 自动调优与自定义 all-reduce。每组先发 1 + 4 条 32 token，再用 128 条 2048 → 1024 请求测 C64，greedy、忽略 EOS，统计中间 65,536 个输出 token。平均在途 64，日志最大同时运行 53，未见抢占或回退提示。
- 11 组共 1,463 条 token ID 和文本均匹配外部参考。每组每 rank 恢复 7 张 Decode 图，图地址游标一致。逐组核对计时前后源码、运行库、原归档、参数、显存采样与清理记录。隐藏 GPU 的三种进程导入检查、29 项量化目录的按需加载、FP8 / AWQ 类与 FlashInfer 解码入口解析、三项移植单测通过。
- Ember `7d4aca8` 加实验脚本，P0 执行器 `3ba717abfee3`，沿用 [SGLang 3e966530](https://github.com/sgl-project/sglang/commit/3e966530) 的 Foundry 适配环境。Python 3.12.16、Torch 2.14.1、Transformers 5.19.0、FlashInfer 0.7.6.post1、Foundry 0.1.0。原归档 `p02-20261212/archive-c2` 清单 `51183a412009`，权重索引清单 `eb71a008f4e4`，P0 计划 `dc5411870bb6`。运行库 libcuda_hook / libfoundry_ops / libember_transfer 的 SHA-256 前缀分别为 `d32b0e376b46`、`d3966e585485`、`c3eb1ffcf46b`。
- h20 原始记录在 `experiments/runs/sglang-import-20261216/full-v{4,5,6}`。各组目录 `gpu/<组名>` 保留时钟、rank 事件、模块快照、命令、分配、版本、diff、日志、显存采样和输出。v5、v6 的 `probe/` 保存实际 GPU 可见时的依赖栈。v5 的 `source-delta.patch` 与 v4 的 `from-v5.patch` 分别记录回溯上一版的差异。沿用预约 `r_e1499ccac3ee4bc88e3345e4b9225fc4`，北京时间 20:00–22:00。结束后调度器显示四卡无进程，显存均为 0 MiB，保留原预约。
- 在 h20 根目录沿用 [P0 环境](2026-12-16-sglang-import-plan.md)和已有计划。[复算入口](../../experiments/sglang_import_stages_report.py)接收版本目录和组名。[全量汇总脚本](../../experiments/results/sglang-stages-20261216/summarize.py)接收未占用的结果目录，复核三版全部数据。

```bash
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# 复算现有数据
CUDA_VISIBLE_DEVICES="" "$BENCH_PY" -B -m experiments.sglang_import_stages_report full-v6 full p0 no_ops no_roles no_phases full_r
# 仅在首次生成且五个目标目录不存在时构建
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$SG:$PWD" TORCHDYNAMO_DISABLE=1 taskset -c 90-179 "$SG_PY" -B -m experiments.sglang_import_stages build p0 full no_ops no_roles no_phases
# 复用已有计划测试新组时，使用覆盖 4–7 的有效分配和新组名
CUDA_VISIBLE_DEVICES=4,5,6,7 taskset -c 90-179 "$BENCH_PY" -B -m experiments.sglang_import_stages run "$LEASE" full "$NEW_TAG"
```

结论限于固定版本的一组 Qwen3-32B BF16 TP4 热缓存 LOAD，每组一次，异常组补测。P3 按提交与恢复事件分段，未按 DMA 字节进度动态调度。各项存在交互，接收次序与建组耗时的相关性不足以证明具体同步原因，重叠时长也不能直接折算成净收益。微小吞吐差异不足以判定稳定回退或提升。未验证其他模型、量化执行、DP、EP 或多模态请求。实验未改动已安装依赖、Ember 生产路径或原 SAVE。
