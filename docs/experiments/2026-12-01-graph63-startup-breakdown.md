# Graph 63 启动阶段耗时定位

日期：2026-12-01。状态：h20 GPU 4–7 的一次计时实验完成；以下结果只对应固定 graph 63、batch 1 配置。

## 实测结果

本次从服务器进程启动到 `/health` ready 为 **132.061 s**，此前同机完整 capture SAVE 对照为 **36.023 s**，差额 **96.038 s**。四 rank 的 probe 起点都在启动后 29.785–29.787 s；从最早 probe 开始到最晚完成为 **99.580 s**，其后到 ready 为 **2.695 s**。各 rank probe 自身为 99.519–99.580 s，说明它们基本并行，不能把四 rank 时间相加。候选与基线的权重加载日志同为 5.11 s；本次 `scheduler_e2e=111.94 s`，基线为 15.13 s。基线实际 batch 1 完整 capture 是 3.22–3.23 s，因此启动差额主要落在当前图 probe，不是权重加载，也没有四 rank 串行建图的证据。

| 每 rank 相邻标记的服务器墙钟区间 | 四 rank 范围 |
| --- | ---: |
| VMM、首次 plan、attention 包准备 | 1.331–1.490 s |
| operator、norm、attention、tail 注册和预编译 | 10.847–11.004 s |
| 当前图 section 生产入口 | 15.455–16.107 s |
| 显式 section `to_binary_for_cpu_test()` | 7.807–8.116 s |
| `ops.build_current_v2_graph()` 整个调用 | 46.930–47.575 s |
| 输出哨兵、一次原生 replay 和同步 | 7.839–9.020 s |
| eager 全模型输出对照 | 0.124–0.125 s |
| serving bridge 发布 | 7.829–7.889 s |

**源码归因，尚未内部逐段计时：**`ValidatedCurrentV2Sections.require_live()` 会检查资源、push/attention/捕获参数和每个当前函数。`native_payload()` 经 `native_function_records()`、`native_hashes()`、`to_binary_for_cpu_test()` 及尾部直接调用，合计触发四次完整检查；C++ `build_current_v2_graph()` 在原生 build 前后又各调用一次，共六次。一次显式序列化/检查窗口约 8 s，bridge 发布时的完整检查窗口约 7.8 s，六次重复检查与 47 s 整体构建调用量级相符。这是有源码和外部计时支持的**主要嫌疑**，但 47 s 内尚无分开测量的纯 C++/CUDA 建图时长；不能将其全部归为 CUDA Graph 构建。一次哨兵 replay 的 7.8–9.0 s 也包含 `native.replay()` 的完整检查；实际 eager 对照只有约 0.125 s，排除其为主要缺口。

四 rank 均报告 1,095 节点、1,094 kernel，完整 decode capture 计数为 0；输出槽 replay 前全 NaN、后全 finite，和本 rank eager logits 的最大绝对误差为 0。四 rank 均有真实请求首次 replay；三次相同 32-token 请求的 token ID 与基线一致，同机固定负载中位吞吐 116.681 token/s，与此前 116.349 token/s 的快路径结果接近。正确性检查通过不扩大到其他输入、batch 或通用 owner 生命周期。

原始 本次汇总（本地材料，未纳入 Git：`experiments/results/h20-2026-12-01-graph63-startup-breakdown/startup-breakdown-20261201-1703/summary.json`）、四 rank 文件及服务器日志（本地材料，未纳入 Git：`experiments/results/h20-2026-12-01-graph63-startup-breakdown/startup-breakdown-20261201-1703`）和前次基线（本地材料，未纳入 Git：`experiments/results/h20-2026-12-01-graph63-serving-window/baseline/summary.json`）均保留。本次 probe/runner SHA256 分别为 `95190a88d6aee5b995635ef21e95a3ad7558ca8b2a4c37e47fa6fbba40018063`、`6d882e22dd66974f71b4845e327a98f6488cbde6d51dd4f1aefcf8324b526e42`；Foundry `ops.so` SHA256 为 `ad71dcf0815436e4ea2181135b1f1c3939173eb50b77f4770095eecf8d368148`，SGLang commit 为 `b8eab207d843333be3a5a6739678dd59fe47e89a`。对照使用旧 `ops.so` SHA256 `f0f25954c50ad3588d2f765b80c815a50739df3734fedaa6dea0e95ebae2760f`，且只配置 batch 1；这不是仅改变建图方式的严格单变量 A/B，不能把全部 96.038 s 差额解释为当前建图代码本身。计时只新增 `time.monotonic_ns()` 标记，未加 CUDA 同步点。GPU claim `c_0a76e6a1e2da46938f8772d487384191` 在 17:07 北京时间已释放且四卡无本任务进程；用户的预约未释放。

**复评与下一步：**当前最直接的改动是把构建入口的重复全图检查合并到一个可审计的有效性快照，并保留构建/发布边界的一次必要检查；先做 CPU 生命周期测试，再重跑同一模型正确性与启动墙钟。若需要精确拆分剩余 native 时间，再在 C++ 入口加内部阶段计时。不能未经验证就把重复检查全部去掉，或把预估节省算作实际收益。

## 假设与边界

假设：此前当前图启动 131.05 秒与 batch 1 完整 capture 启动 36.02 秒的差额，主要出现在 Graph 63 的 Framework 资源准备、逐节点绑定/校验、native 图构建及诊断输出对照，而非共同的模型权重加载。一次运行内只新增服务器单调时钟标记，不改变模型、二进制、图内容、GPU 同步点或请求配置。若最大阶段仍不能解释大部分差额，结论为阶段粒度不足，不猜测具体瓶颈。

沿用 [前次实验](2026-12-01-graph63-serving-window.md)的 Qwen3-32B BF16 TP4、SGLang commit `b8eab207d843333be3a5a6739678dd59fe47e89a`、graph 63 batch 1、快路径 Foundry `ops.so` SHA256 `ad71dcf0815436e4ea2181135b1f1c3939173eb50b77f4770095eecf8d368148` 和相同模型请求脚本。对照是已保存的完整 capture SAVE 原始日志，不是 LOAD；其实际 batch 1 capture 为 3.23 秒。新增标记版本和服务器 staged 文件 hash 在运行前记录。

## 计时与停止条件

服务器 runner 记录进程启动前和 `/health` ready 后的 `time.monotonic_ns()`。四个 rank 各记录 probe 开始，以及 VMM/首次 plan/attention 包、operator、norm、attention、tail、v2 section、native build、哨兵 replay、eager 输出对照和 bridge 发布后的单调时间。按每 rank 相邻标记算墙钟持续时间，再按四 rank 各阶段最晚完成点构造并行关键路径；不把 rank 耗时求和。标记是主机执行边界，没有新增 CUDA synchronize，异步 GPU 工作可能在后继阶段体现。

要求四 rank `status=validated-current-full-graph-output`、哨兵前 NaN/后 finite、eager 差值为 0、decode 完整 capture 计数 0、四 rank 实际请求 replay、32 token 完整输出且与旧基线序列一致。任一要求失败则停止阶段归因，只保留失败日志；若输出正确，报告最大耗时阶段及未覆盖的差额。已有单 prompt 吞吐结果不因此自动升级为通用收益。
