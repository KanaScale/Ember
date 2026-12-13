# 固定通用并行后，Ember 首个正确请求提前 2.288 秒完成

**三组都通过 Foundry 恢复图，都提前传输真实权重。** 在 SAVE 记录初始化分配并于 LOAD 重放、再把权重等待推迟到图交接后，HTTP Ready 从 11.684 降至 7.993 秒（−31.6%）。首个 32 token 请求从进程拉起算，11.958 → 9.670 秒（−19.1%）。其中 **1.797 秒来自 InitPlan，0.491 秒来自延后等待**，均按首轮相邻两组之差计算。

![三组 LOAD 的启动、首段内容及首请求完成时间](../figures/2026-12-12-load-init-pair.svg)

## 如何隔离协同设计的收益

[上轮阶段串行对照](2026-12-12-load-stage-pair.md)同时改变了分词器、CUDA 初始化和权重传输的等待顺序。本轮固定前两项并行和权重传输起点。假设重放初始化分配事件、允许权重到齐前准备 prefill 和图，可以分别让首个正确结果提前。

2026-12-12，h20 H20 4–7，Qwen3-32B BF16 TP4，B64、context 4096，LOAD 预算 32008 MiB/卡，实际均为 449 组物理 KV。17 个分片的页缓存全热。各进程从最终权重存储分配后立即以两个 64 MiB pinned 槽、独立 stream 启动 H2D。固定 tokenizer／worker 与 CUDA／导入并行、meta 预热、精确 CuTe、权重期 8 线程与服务期 4 线程。保留共享工作区、权重布局、弹性 KV、reduce-norm、prefill 融合与合批、mixed 2048、首 token relay、4 ms 接纳。沿用启动实验验收路径，实验性混合分桶、私有 FA3 和 cohort 属于另一套归档。

| 组 | LOAD 初始化 | 确认权重传输完成的位置 | 归档 |
| --- | --- | --- | --- |
| A | 常规模型预热，Foundry 在预热时构建图 | pregraph barrier 后、创建 prefill 资源前 | 本次新 SAVE，`421a7486a941` |
| B | InitPlan 重放分配事件，重绑当前进程的 planner | 与 A 相同 | 已验收归档 `9287c69cce40` |
| C | 与 B 相同 | 图交接后、执行前 | 与 B 完全相同 |

[实验补丁](../../experiments/load_init_ablation/stages.patch)让 A 也使用提前 H2D 与同一 Foundry 并行策略，在 B 单独提前等待。直接关闭 `EMBER_WEIGHT_TRANSFER_OVERLAP` 会改变传输起点。两套归档的 configuration 仅差 `restore_protocol`，四 rank 的资源规划、执行资源摘要均相同。每 rank 均传输 717 块、16,382,076,928 字节，恢复 7 张 decode 与 22 张 prefill 图。

## 计时和首请求代价

在 h20 以单调时钟连续测量。每次新进程启动后轮询 HTTP 健康检查，首次成功即发相同的 greedy 流式请求，忽略 EOS，输出 32 token，再发四条并发短请求。先做 A 的独立 SAVE 并验证，再按 B、C、A 测 LOAD。因首轮 B/C 在控制点前已有 153 ms 时差，反序 C、B 各复测一次。

| 测量 | Popen → Ready | → 首段非空内容 | → 首请求完成 | 仅首请求 | 后续 C4 token/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 11.684 s | 11.719 s | 11.958 s | 0.274 s | 439.01 |
| B | 8.540 s | 9.917 s | 10.162 s | 1.622 s | 426.75 |
| C | 7.993 s | 9.427 s | 9.670 s | 1.677 s | 423.18 |
| 反序 C | 7.869 s | 9.246 s | 9.494 s | 1.624 s | 418.57 |
| 反序 B | 8.429 s | 9.851 s | 10.093 s | 1.664 s | 429.96 |

**A → B。** A 各 rank 的图预热耗时 3.150–3.302 秒，另有约 0.280 秒启动 prefill。B/C 的 LOAD 均跳过模型预热前向。B 提前 3.145 秒 Ready，首请求自身多花 1.348 秒，其中 1.343 秒发生在请求发出到首段内容之间，最终净省 1.797 秒。优先追踪首次 prefill 的延迟初始化。

**B → C。** 两轮 Ready 提前 0.547 / 0.560 秒，首请求完成提前 0.491 / 0.600 秒。取四 rank 中最晚的 pregraph barrier 返回为分界，按 B 减 C 分解墙钟。

| 顺序 | Popen → 分界 | 分界 → Ready | Ready 净节省 | C 中传输与提交图恢复前准备重叠 | C 中传输与图提交至交接重叠 |
| --- | ---: | ---: | ---: | ---: | --- |
| B 再 C | +153 ms | +394 ms | +547 ms | 各 rank 415–809 ms | 仅 rank 2，168 ms |
| C 再 B | −333 ms | +893 ms | +560 ms | 各 rank 692–811 ms | 四 rank 均 0 ms |

反序 C 最晚传输完成为 7.597 秒，最早图提交为 7.631 秒。两轮共同发生的是权重传输尾段与 prefill 资源创建、执行绑定和初始化准备重叠。论文应将 B/C 收益归于放宽权重等待约束，单独报告图提交至交接的重叠窗口。

## 验证与复现

五次 LOAD 共 25 条请求全文均与历史参考一致，四 rank 零 capture、零抢占。最满卡 Ready 最近采样 A/B/C 为 18169.69 / 18167.69 / 18167.69 MiB，首请求峰值分别为 18171.69 / 18169.69 / 18169.69 MiB。A 的 SAVE 至引擎 Ready 为 15.478 秒，另计。42 项 CPU 检查通过。所有进程已退出，本次 claim 已释放，原预约保留。实验插桩撤回后四个源文件哈希与完整 git diff 均恢复至实验前状态。

- [采集脚本](../../experiments/load_init_ablation/run.py) · [离线复算](../../experiments/load_init_ablation/audit.py) · [逐 rank 数值](../../experiments/results/load-init-pair-20261212/analysis.json)
- h20 目录 `experiments/runs/load-init-pair-20261212` 和同名 `-reverse`。版本 `d30644f` 加原工作区变更与实验补丁，Runtime v4、BLAS native-v2。各组启动前后源码、依赖、LOAD 归档哈希一致。全量记录含命令、开关、未提交 diff 和新归档，精简证据位于两端 `experiments/results/` 同名目录。
- 在 h20 同一合格环境应用补丁并取得 4–7 有效 claim 后，以 `PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=4,5,6,7` 执行 `python -B experiments/load_init_ablation/run.py <新目录> <claim>`，新目录放在 `experiments/runs/`，结束后撤回补丁。离线用 `python -B experiments/load_init_ablation/audit.py experiments/results/load-init-pair-20261212 --reverse experiments/results/load-init-pair-20261212-reverse`。

单模型热文件缓存，A 一次，B/C 两次；按未舍入值相减，A/C 只用首轮。传输窗口结束取最后一次 CUDA event 同步返回，重叠依主机时间计算，不等于设备一直忙。A 的提交到交接包含模型预热；B/C 隔离的是等待位置，不能把全部收益归给图构建与 DMA 同时执行。短 C4 仅作回退观测，首轮 C 较 A 低 3.6%，稳态吞吐和首请求变慢的具体来源待验。本实验不测持久化本身相对在线捕获的收益，不能与上轮串行消融加总。
