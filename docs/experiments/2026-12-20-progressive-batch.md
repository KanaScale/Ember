# 长提示与启动批次的渐进式权重加载

**新进程启动后半段有收益，创建进程到首 token 的净收益尚不稳定。** 两次完整对照中，预填充通信就绪到两条请求都收到首 token 分别缩短 257 和 222 ms。从创建进程前算起，第一次晚 266 ms，反序早 246 ms。保持显式启用。

## 新进程 LOAD

h20 H20 4–7，CPU 90–179，Qwen3-32B BF16 TP4，32,008 MiB/卡规划预算，热页缓存。两侧在创建引擎时同时提交 2,880 和 1,088 token 提示，各生成 32 token。下表从服务器创建新进程前开始计时，首 token 和完成均取两条请求的较晚时刻。两条请求的首 token 回调相差不到 3 微秒。

| 执行顺序 | Ready s | 整批首 token s | 整批完成 s | 稳态输出 token/s | KV 组/卡 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 第一轮，开启 | 5.630 | 5.637 | 5.901 | 1899.4 | 448 |
| 第一轮，关闭 | 4.796 | 5.372 | 5.624 | 1894.8 | 450 |
| 反序，关闭 | 4.906 | 5.481 | 5.735 | 1898.0 | 450 |
| 反序，开启 | 5.229 | 5.235 | 5.485 | 1896.2 | 448 |

每组 133 条 token ID 和文本均一致。四个 rank 零 LOAD 捕获。补齐 5 条预热后跑相同 128 条长请求，中间 65,536 输出 token 的有效并发均为 64，零抢占。稳态变化 +0.24% / −0.09%。请求期每卡峰值均 32,563.69 MiB。开启组启动峰值高 330 / 310 MiB，预算快照的非 KV 占用多 64 MiB/卡，可分给 KV 的物理容量少 1,024 token。

## 收益归因

| 阶段，关闭 → 开启 | 第一轮 ms | 反序 ms |
| --- | ---: | ---: |
| 进程创建 → 最晚预填充通信准备 | 4089 → 4612 | 4283 → 4258 |
| 预填充通信准备 → 整批首 token | 1282 → 1025 | 1198 → 976 |
| 其中 Ready → 整批首 token | 576 → 8 | 575 → 6 |
| 图恢复提交 → 交接 | 202 → 406 | 217 → 407 |

首轮在启动批次开始计算前已有 523 ms 差距，反序时这段只差 25 ms。两次后段都更快，但 Ready 发布均更晚。真实预填充与图准备并行后，部分计算仍延长了图交接窗口。只看 Ready 后用时会高估收益。

反序开启组在 4.292 s 提交首组计算，各卡比自己的全量权重 DMA 结束早 66–139 ms，最晚 DMA 完成于 4.431 s。第一轮有三张卡在本地 DMA 完成前提交。这里用主机提交点和 DMA 排空点判断先后，CUDA 事件另外记录组内执行区间。

**等待时点消融。** 保留辅助线程、层组、页分配和图构建时机，只把每个层组的依赖改为第 951 条写入记录。5 条输出一致。第一组计算在 4.476 s 提交，最晚 DMA 于 4.475 s 完成。通信就绪到整批首 token 为 1,290 ms，分层两轮为 1,025 / 976 ms，常规 LOAD 为 1,282 / 1,198 ms。结果支持提前使用已到达的权重。

**首版和修正。** 首次检查暴露仅写 KV 时末层提前返回，计时迭代器漏记结束事件，已改到计算返回处记录。首版遇到共享页复制时只预先处理 2,048 token，整批首 token 5.775 → 5.372 s，预填充通信准备已提前 423 ms，后段反而多 21 ms。最终版接通写时复制、两轮交接和私有流同步。完整对照的顺序与数据见上表。

## 使用与实现

沿用[单请求实验的归档、构建及组表](2026-12-20-progressive-weight.md#使用与实现)。在原累计 LOAD 配置下设置 `EMBER_PROGRESSIVE_PLAN`，取消该变量可做同负载基线。单条入口继续接受 `initial_request`。批量使用 [DistributedEngine](../../ember/engine/coordinator.py) 或 [ResidentRuntime.load](../../ember/engine/resident.py) 的 `initial_requests`，返回的 Future 顺序与输入一致。

```python
from ember.engine.coordinator import DistributedEngine, InitialRequest

engine = DistributedEngine(config, initial_requests=[
    InitialRequest(prompt_a, max_new_tokens=32, sink=sink_a),
    InitialRequest(prompt_b, max_new_tokens=32, sink=sink_b),
])
try:
    results = [future.result() for future in engine.initial_futures]
finally:
    engine.close()
```

1. [启动预填充](../../ember/execution/progressive.py)使用原调度器、SAVE 的 KV 布局与容量预规划前两次迭代，遇采样即止。实际负载先写 2,048 token 的 KV，再将第一条余下 832 token 与第二条的 1,079 token 合批。第二条复用 9 token 前缀，执行一次页复制。预先映射 8 组，后续仍由原驻留跟踪器管理。
2. [Worker](../../ember/distributed/worker_runtime.py) 在私有流用 8、56、64 层边界执行首块，同时绑定预填充图。辅助线程复用私有 BLAS 工作区，主通信域独立复位。第二块在 Foundry 后台构建期间执行。保留各采样行，清理临时分配后复核实际预算。
3. [正常服务](../../ember/distributed/dispatch.py)在全组 Ready 后核对每轮请求、写槽、块表及复制计划，跳过已完成的计算与复制，沿用输出投影、设备接力和原调度器发布结果。超出启动窗口的请求和剩余分块由常规路径处理。

## 证据与复现

`progressive-weight` 分支，`941c46e` 加工作区改动。h20 `/home/kanascale/Ember/experiments/runs/progressive-20261220/`。沿用 Foundry v4、`service-20261217/archive-p17a`、原生传输、执行镜像、双 InitPlan、AOT、共享 BLAS、融合与混合图、设备接力和弹性 KV。每组命令及配置、前后哈希、代码差异、计时、逐 token 回调、显存和清理记录保存在对应目录。正式各组前后指纹一致。136 项 CPU 测试和 11 个子测试通过。

实验脚本 `experiments/progressive_weight.py` 从 `batch.json` 读取启动文本。按单请求报告的命令运行，使用新的 `cold-off-batch-*` 或 `cold-on-batch-*` 名称。含 `probe` 的组仅验前 5 条，含 `wait` 的开启组使用 `plan-full`。首 5 条参考来自 `cold-off-batch-probe`，其余请求对照原 TP4 长请求参考。

| 已释放 claim，GPU 4–7 | 2026-12-20 UTC 实际使用时间 | 目录 |
| --- | --- | --- |
| `c_9c2e1fbdb4394ef2b5166791f456dba6` | 05:27:25–05:27:58 | cold-off-batch-probe、cold-on-batch-probe（计时失败） |
| `c_25e61223420b48129312d89c176f5ba3` | 05:28:21–05:31:26 | cold-on-batch-probe2-probe、cold-off-batch、cold-on-batch |
| `c_68df78891454400e922a7ba488e27637` | 05:32:38–05:35:45 | cold-on-batch-v2-probe、cold-on-batch-v2、cold-off-batch-v2 |
| `c_daa471d27e114a2d99f3b237b3eb2392` | 05:36:30–05:39:31 | cold-on-batch-wait-probe、cold-off-batch-reverse、cold-on-batch-reverse |

**范围。** 每组一次，因启动差异反序复核。等待时点消融为独立短诊断，未计稳态。预填充通信准备之前的时间差原因未定，分段差值不等同于端到端收益。GPU 仅验上述新进程双请求 TP4。单请求旧结果、常驻多请求、其他并行布局、HTTP 提前接入和容量压力均未在本版复验。
