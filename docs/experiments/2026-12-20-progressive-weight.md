# 渐进式权重加载与首请求

**保留图重载时，触发 LOAD 到首 token 从 1.480 s 缩至 1.339 s，提前 141 ms（9.5%）。** 首条 32 token 提前 154 ms。新进程两次比较都未获得端到端收益。保留显式入口，优先用于已有执行镜像、请求触发重载的场景。

## 完整 LOAD 对照

h20 H20 4–7，CPU 90–179，Qwen3-32B BF16 TP4，热页缓存，32008 MiB/卡规划预算。两侧在触发 LOAD 时交付同一条 53 token 文本，均在 Ready 前完成分词。新进程从创建进程前计时，重载从调用 `ResidentRuntime.load` 前计时。

| 对照 | Ready s | 首 token s | 32 token s | 稳态输出 token/s |
| --- | ---: | ---: | ---: | ---: |
| 保留图重载，关闭 | 1.390 | 1.480 | 1.744 | 1896.0 |
| 保留图重载，开启 | 1.333 | 1.339 | 1.590 | 1895.9 |
| 新进程，首版关闭 | 4.636 | 4.692 | 4.942 | 1903.9 |
| 新进程，首版提前执行 | 5.079 | 5.084 | 5.333 | 1861.7 |
| 新进程，调整至图构建期间 | 4.938 | 4.943 | 5.192 | 1900.9 |
| 新进程，反序关闭 | 4.832 | 4.888 | 5.138 | 1895.5 |

六组各 133 条输出的 token ID 与文本全部匹配，各 rank 零 LOAD 捕获、零预热前向。有效并发 64，零抢占，450 组 KV，请求峰值均 32563.69 MiB/卡。预热 5 条 32 token 请求后运行 128 条长请求，取中间 65536 个输出 token。保留图重载的前置准备另耗时 5.120 / 4.581 s。

## 哪些等待缩短了

**保留图重载。** 私有预填充流在 0.624、1.150、1.289 s 分别提交第 1–8、9–56、57–64 层。最晚完成最终归一化和单行保存为 1.292 s，各卡 DMA 在 1.296–1.309 s 结束。四卡均先算完主干。Ready 后只余输出投影、接力与交付，等待从 90.3 降至 6.1 ms。其余 57.1 ms 来自 Ready 提前，同轮最晚 DMA 也提前 58.5 ms。前置准备为通用 Worker 启动、首次完整 LOAD 后直接卸载保留图，没有先跑请求。

**新进程。** 首版把真实预填充插在私有通信就绪和预填充图绑定之间。到最晚通信准备时已慢 386 ms，首 token 总差距 392 ms。前 8 层窗口约 196 ms，包含首次算子初始化和主机提交空隙。两组图重放次数、预填充 token 数和混合批次数相同，首版单次稳态 −2.21%。调整版把同一段计算移到 Foundry 后台构建期间，沿用原 InitPlan 清零和图交接。最晚 DMA 在 4.489 s 结束，4.653 s 才开始预填充，4.842 s 完成。此轮只利用了图构建窗口。

反序对照下，调整版首 token 晚 54.4 ms，稳态 +0.29%。提交图恢复前已晚 73.4 ms。从提交到首 token 由 321.7 降到 302.8 ms，节省 18.9 ms。图交接窗口从 197.6 增到 239.2 ms，抵消部分请求期收益。先保留显式选项，新进程常规部署沿用原启动路径。

## 使用与实现

[离线规划](../../ember/weights/progressive.py)在 SAVE 完成后用已校验的镜像操作数与实际传输记录生成独立组表。可在 SAVE 时指定 `EMBER_PROGRESSIVE_PLAN`，也可以对旧归档执行以下命令。目标文件需为新路径。示例沿用现有完整 LOAD 配置、原生传输库及有效 GPU 分配。

```bash
python -B -m ember.weights.progressive "$ARCHIVE" "$PLAN"
export EMBER_PROGRESSIVE_PLAN="$PLAN"
```

```python
from ember.engine.coordinator import InitialRequest

engine = runtime.load(config, initial_request=InitialRequest(prompt, max_new_tokens=32))
result = engine.initial_future.result()
```

- [协调器](../../ember/engine/coordinator.py)支持新进程及 [ResidentRuntime](../../ember/engine/resident.py)。可选 `sink` 接收累计 token ID。未提供请求时走原启动路径。对照组保留 `initial_request`，取消组表环境变量。
- [原生加载器](../../runtime/weight_transfer/bootstrap.inc)在 [写入流](../../runtime/weight_transfer/transfer.cpp) 记录事件后发布，预填充流等对应事件。此归档的 8、56、64 层对应传输描述符 124、833、945，实际为第 35、210、239 次 H2D，保留全部 245 次传输。
- [分段执行](../../ember/execution/progressive.py)复用 [Stack](../../ember/execution/image_ops.py) 的计算次序。在空 KV 的第 0 组中预览首次连续分配，保留 padding 页。全组 Ready 后比对请求、写槽和页表，使用保留的末行隐藏状态投影，再经原 token 接力继续解码。单条提示超出单 chunk 或首组容量时回原路径。当前接口适用于带私有预填充、弹性 KV、原生传输与完整执行镜像的稠密 BF16 LOAD。
- 新进程在启用图构建期间预热时复用该窗口。保留图激活在映射权重、工作区和首组 KV 后立即按层推进。实现相对[原设计](../strategy/2026-12-20-progressive-weight.md)使用经镜像和传输摘要绑定的独立组表与首页预览，省去额外启动握手。

## 证据

h20 `/home/kanascale/Ember`，`progressive-weight`，`941c46e` 加未提交改动。两轮均用 `service-20261217/archive-p17a`、Foundry v4、8 读取线程、双 64 MiB 槽、TP 通信打包、共享 BLAS、双 InitPlan、执行镜像、AOT、权重和分词器重叠、预填充及混合图、ReduceNorm、设备 token 接力与动态 KV。新构建库 SHA256 前缀 `c991a40305c5`，组表 `a189ac9bebcf`。CPU 61 项与 6 个子测试通过。

实验脚本 `experiments/progressive_weight.py` 和 CPU 测试 `tests/test_progressive_weight.py` 按项目约定保存在两端工作区。原始记录在 h20 `experiments/runs/progressive-20261220/`。各目录的 `command.json`、`before.json`、`after.json`、`changes.patch`、`engine.json`、`events.json`、`summary.json` 和 `cleanup.json` 分别保留命令、身份、变更、分卡计时、输出、汇总与清理。各组前后指纹一致。构建和运行示例见下，使用实验环境的解释器，变量 `LEASE` 为覆盖 4–7 的有效分配，`NAME` 为未用过的 `resume-on-*` 或 `resume-off-*` 目录名。

```bash
g++ -O3 -std=c++17 -shared -fPIC -fopenmp -DEMBER_NATIVE_LOAD -I/usr/local/cuda/include \
  runtime/weight_transfer/transfer.cpp -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 \
  -lcudart -lcuda -o "$NEW_LIBRARY"
CUDA_VISIBLE_DEVICES=4,5,6,7 taskset -c 90-179 python -B -m experiments.progressive_weight "$LEASE" "$NAME"
```

| 已释放 claim（GPU 4–7） | 实际使用区间，2026-12-20 UTC | 目录 |
| --- | --- | --- |
| `c_f61b7a6a3ba44a0290496a9d0e259607` | 05:01:21–05:02:05 | resume-on-probe、cold-on-probe |
| `c_1a3bae568fe24906b76a3b800587283e` | 05:02:26–05:08:04 | cold-off、cold-on、resume-off、resume-on |
| `c_f2745e5c8e974cddab08bcd02dbcd1c2` | 05:09:29–05:12:28 | cold-on-prime-probe、cold-on-prime、cold-off-reverse |

**范围。** 每组一次。重载首条包含该代首次真实请求的初始化成本，未预先跑过业务请求，141 ms 含传输波动，不能全部归因于分层。重载为首版实测，后续改动集中于新进程插入点、预算检查及 SAVE 入口。反序同时调整了执行时机，无法独立解释首轮吞吐波动。尚未验证其他拓扑、长提示分段、HTTP 提前接单、逐层中间张量一致性和故障注入。实测使用旧 SAVE 离线生成组表，新 SAVE 自动生成入口待 GPU 验证。
