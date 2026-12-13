# CUDA 初始化期间提前构建 TP 模型

**保留显式 LOAD 开关 `EMBER_EARLY_MODEL_META=1`，复用原 SAVE。** 两次同归档对照中，最晚开始读权重的 rank 分别提前 117 和 104 ms。平均 HTTP Ready 6.841 → 6.713 秒，首个正确 32 token 请求平均完成时间 7.298 → 7.169 秒。C64 稳态平均 1678.10 → 1680.66 token/s，未观察到持续回退。

## 同归档对照

| 实际顺序 | 最晚开始读权重 | 最晚图提交 | HTTP Ready | 首段内容 | 首请求完成 | 稳态 token/s | 整批 token/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ① 提前构建 | 3.239 s | 6.391 s | 6.628 s | 6.827 s | 7.068 s | 1680.46 | 1714.25 |
| ② 基线 | 3.356 s | 6.638 s | 6.901 s | 7.123 s | 7.366 s | 1680.95 | 1706.18 |
| ③ 反序基线 | 3.338 s | 6.533 s | 6.781 s | 6.989 s | 7.231 s | 1675.25 | 1698.93 |
| ④ 反序提前构建 | 3.233 s | 6.547 s | 6.798 s | 7.027 s | 7.270 s | 1680.87 | 1697.86 |

- 真实模型结构构建耗时 140–163 ms，四 rank 都在 CUDA 初始化完成前做完。首轮权重到齐提前 258 ms，Ready 提前 273 ms。反序时权重到齐仅提前 53 ms，后续通信等待增加，Ready 晚 16 ms，首请求完成晚 39 ms。
- 首轮稳态低 0.03%，因此反序核查，稳态高 0.34%。整批分别变化 +0.47% 和 −0.06%。四次窗口平均在途 63.98，均完成 64 条请求、零抢占，最满卡请求峰值均为 32543.69 MiB。
- 135 项 CPU 测试通过。四次 LOAD 每次 133 条输出逐 token 一致，128 条长请求均匹配历史参考全文。每 rank 恢复 7 张 decode 和 22 张 prefill 图，零 LOAD 捕获、零模型预热前向。

## 路径与证据

[TP worker](../../ember/distributed/worker.py) 在原有 meta 预热后，根据 rank 和 world size 声明 [TPCollective](../../ember/distributed/collective.py)，用 [模型适配器](../../ember/models/adapter.py) 构建真实的分片模型。CUDA 就绪后校验 Gloo 拓扑、创建流，[参数分配](../../ember/models/dense_tp.py)沿用这个模型，RoPE、通信、图恢复和全组 Ready 的先后次序不变。

h20 H20 4–7，Qwen3-32B BF16 TP4，B64，context 4096，17 个权重分片已驻留页缓存，LOAD 预算 32008 MiB/卡、449 个物理 KV 组。沿用[原生传输累计配置与 C64 窗口](2026-12-12-steady-transfer.md)，保留双 InitPlan、提前 CUDA、tokenizer 重叠、meta 预热、CuTe 与 FlashInfer AOT、合并 TP 缓冲区、存储就绪即读、原生双缓冲 H2D、并行 prefill 和 mixed 2048。h20 工作区 `d30644f` 加未提交差异 `c4413d77f24f`，每组前后核对 416 项哈希。Runtime v4 `61afdcf610d3`、BLAS native-v2 `eff055342e65`、传输库 `eb0838c876b0`、归档 `49a1ce44fcc1`。

[采集](../../experiments/load_init_ablation/run.py)沿用上轮 `early --steady --pack-tp-buffers --native-transfer` 及对应的 `--archive-aot` 和 `--transfer-library`。仅候选增加 `--early-model-meta`。启动从 h20 的 Popen 计至 HTTP 健康检查成功、首段非空 SSE、首请求完成。预热 1+4 条后，AIPerf 0.14.0 在同机发送 128 条 2048 入、1024 出的请求。稳态按服务端第 32768 至 98304 个输出 token 的单调时钟差复算，整批按原始 SSE 计算。

见[汇总](../../experiments/results/early-meta-20261212/analysis.json)和[原始证据](../../experiments/results/early-meta-20261212/evidence.zip)。解压后，在项目根目录执行 `PYTHONPATH=$PWD python -B experiments/load_init_ablation/steady.py <解压目录>/meta-base <解压目录>/meta`，两个目录名同时追加 `-r` 可复算反序组。

## 已撤回的通信绑定

先把 decode 和独立 prefill 的对称内存绑定移入后台。旧归档两次在 InitPlan 分配偏移校验处停止。新 SAVE 中，TP 缓冲区落在 `0x7f…` 地址，LOAD 无法重现。Runtime v4 的 `hook.cpp` 用线程局部状态管理地址区。改由原线程分配、后台准备 norm 后，四 rank 各 20 个通信地址均落回 `0x40…`，新 SAVE 用时 15.139 秒，LOAD 通过输出校验。

| 对照顺序 | 常规 → 提前绑定 Ready | 常规 → 提前绑定稳态 token/s |
| --- | ---: | ---: |
| 先常规 | 7.057 → 7.010 s | 1686.74 → 1672.70 |
| 先提前绑定 | 7.283 → 7.843 s | 1674.86 → 1672.83 |

两次配对都使用原生传输及各自匹配的归档，差异摘要为 `f1dab1208566`，新归档 `54ace145ac99`。提前绑定消掉了大部分对称内存等待，但 norm 与 ReduceNorm 阶段变长。反序时一个 rank 的 norm 阶段达到 2.516 秒。启动收益无法复现，稳态分别下降 0.83% 和 0.12%，已撤回实现和开关。见[通信对照](../../experiments/results/early-bind-20261212/analysis.json)和[原始证据](../../experiments/results/early-bind-20261212/evidence.zip)。

<details>
<summary>GPU 分配记录</summary>

h20 GPU 4–7，2026-12-12 上海时间，记录从取得 claim 到实际释放的区间。

| 工作 | claim | 区间 |
| --- | --- | --- |
| 旧归档整套提前绑定 | `c_01901305b1404a00b5dea32444908f03` | 18:42:50–18:45:44 |
| 旧归档只提前映射 | `c_4db8de1e15624b0d83ce8b2b54acc762` | 18:47:47–18:48:33 |
| 后台绑定新归档 | `c_bd83d6599a0b40b3b1eba0bbb98ecf86` | 18:51:54–18:52:55 |
| 主线程绑定新归档 | `c_f9119746bbec4418841edd4ab4dbf1cb` | 18:56:02–18:57:40 |
| 通信绑定稳态对照 | `c_0147d0c3f0f845ca8b6b70ec272b24d9` | 19:00:07–19:07:28 |
| 提前构建模型稳态对照 | `c_7673cdd57c2643c1a24a084eb91aa03c` | 19:12:10–19:19:20 |

</details>

仅限上述单模型热缓存配置，每组一次，出现下降才反序。两次的平均数用于描述观测，端到端缩短幅度仍受传输和通信波动影响。另一套混合分桶、私有 FA3、cohort 调度和独立 rank 权重归档未启用。GPU 4–7 已清空，只释放本任务 claim，未取消预约。
