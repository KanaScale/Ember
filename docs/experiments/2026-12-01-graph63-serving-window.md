# Graph 63 输出哨兵、请求接入与同机对照

日期：2026-12-01。状态：固定 graph 63 的输出哨兵、真实 batch 1 请求和同机对照已在 h20 完成。下方保留实验前的计划与停止条件；结果只适用于文中固定配置。

## 实测结果与判断

原始回执在 本地实验目录（本地材料，未纳入 Git：`experiments/results/h20-2026-12-01-graph63-serving-window`）；汇总 JSON（本地材料，未纳入 Git：`experiments/results/h20-2026-12-01-graph63-serving-window/comparison.json`）由三组服务器同机结果生成。Qwen3-32B BF16、TP4、graph 63、batch 1、固定 greedy prompt 和 32 token、预热一次后重复三次；计时由 h20 同机脚本的单调时钟和 SSE 请求边界取得。

| 实现 | 三次输出 token/s | 中位数 | 启动至 `/health` ready |
| --- | ---: | ---: | ---: |
| 每次 replay 全量检查 1,095 节点的当前图 | 0.128、0.130、0.130 | 0.1297 | 179.49 s |
| 同版本 Foundry 的 batch 1 完整 capture | 102.569、102.354、102.347 | 102.354 | 36.02 s |
| 一次全量校验、逐 replay 轻量 owner 门禁的当前图 | 116.237、116.349、116.447 | 116.349 | 131.05 s |

四 rank 的 native 图输出槽在受控 replay 前全部为 NaN、之后全 finite，均与各自 eager logits 最大绝对误差 0；完整 decode capture 计数均为 0。四 rank 均记录真实服务请求首次 native replay。三组每次请求均产生完整 32 token，候选与完整 capture 基线的 token ID 序列完全一致。快路径在这个单并发固定负载的稳态服务边界比基线高 **13.67%**；三次各自波动很小，但这不是跨负载排名、纯 GPU kernel 延迟或全模型通用收益。**不能把这 13.67% 归因于跨 rank 模板重建：**基线使用标准 SGLang capture/replay 与旧 `ops.so`，候选使用自定义 serving bridge/native replay 与新 `ops.so`；两条路径的执行开销、同步/事件和实际图内容未做同条件隔离。原始请求中位 TTFT 约 58.99→48.45 ms，后续 token 平均 SSE 间隔约 8.18→7.31 ms；这只定位差异同时存在于首 token 与后续服务边界，尚未量出纯 GPU kernel 差异。快路径启动比 batch 1 capture 基线慢 95.03 秒，**没有净启动收益**；候选配置 64 个 decode bucket 但只构建 graph 63，基线只 capture batch 1，启动覆盖范围也不相同。

慢路径瓶颈有源码依据：原生 `CurrentNativeGraph::replay()` 在每个 token 调用 `sections_owner.require_live()`，逐图扫描节点、函数及资源，造成约 0.13 token/s。隔离新二进制在发布 serving bridge 时完成一次全量校验，之后 `replay_fast()` 先调用 Framework 提供的 guard，再核当前函数 lease 并提交图。guard 检查注册的 bridge、首次 plan owner、当前 push communicator/peer 存储和 logits 输出地址；push epoch 的值由内核每次 replay 推进，只有其存储身份保持不变。此快路径仍限于无结构性 mutation 的 disposable worker，尚无通用写入门禁和完整 serving owner pin，不能作为通用生产 Runtime 声明。

运行身份：SGLang commit `b8eab207d843333be3a5a6739678dd59fe47e89a`；原基线 `ops.so` SHA256 `f0f25954c50ad3588d2f765b80c815a50739df3734fedaa6dea0e95ebae2760f`；快路径新 `ops.so` SHA256 `ad71dcf0815436e4ea2181135b1f1c3939173eb50b77f4770095eecf8d368148`，hook 仍为 `5e7af2e883c4ba936debce07c6fbd8383f4c98d710a320e24ac0fde917272c00`。服务器隔离目录保留新旧源码和二进制。新 `current_v2_binding.inc`、`binding.cpp`、serving bridge、push owner、首次 plan owner 的服务器 SHA256 依次为 `0fb543848b26eac1eedf65b9dce89743c9cbb1301ac27f1de370c254df400e67`、`b781cad647d3aa2373925bab6af85eb5447e45966fbdd99c5e0e6272752d7cc9`、`311d3216a481494ba5996aae13811ebcda6907cc7474318cbca65f73eaaf2068`、`e9507b3433806c7c13cebf4c65ebee8528eee749186942cf6234c40e3ae58cb7`、`2120348e80cf671ad2c5037a9b52569f4543c3d422ac65ab2b30ef373261bca9`。

失败及修正按顺序保存：首次真实请求在启动期 owner 图槽检查失败；显式注册唯一 bridge 后越过该处，又发现 push epoch 值会在 replay 后变化，修正为校验存储身份；随后真实请求三次完整输出但全量校验极慢。完整 capture 基线的两次准备失败分别是隔离包遮住 Foundry hook 模块、诊断探针缺 opt-in，修正为正常完整 capture 后通过。这些失败不计入成功结果。h20 GPU 4–7 的预约 `r_8adfeed02a804a51a13eb11fd538465b`（16:00–16:04）、claims `c_a74124097e154286b1f15fb3c1a8d6e8`（16:08）、`c_cf9ab3ca9a514e6fb69ee9484e3b35b8`（16:09–16:12）、`c_3d1243d4819d46c1a11ff46c35d78e6f`（16:15–16:35）均在失败或慢路径完成后释放/取消；最终连续基线与快路径 claim `c_6596cecd5fc44acd8233331f16a85721` 于 16:40–16:47 使用后释放。未使用的 17:00–19:00 北京时间预约 `r_97116574d43444158aaa06cac79b0462` 已取消，16:47 监控四卡无本任务进程。

下一阶段应优先量出并降低当前图 131 秒启动成本，并为一般 serving 实现真正的结构性 mutation/权重换代门禁；随后再决定是否推广到其他 graph。目标 rank 完整归档的系统调用读取追踪、更多输入和 batch、动态权重与通用 owner 生命周期仍未验收。

## 固定身份和窗口

沿用 [已通过的当前图构建](2026-12-01-graph63-current-native.md)：Qwen3-32B BF16 TP4、SGLang `b8eab207d843333be3a5a6739678dd59fe47e89a`、graph 63 batch 1。此前暂停时的预约 `r_9bb9ee19c6d041afa23bfc95e3bff857` 已取消，后台等待 PID `1994187` 已终止，**未用该旧预约运行 GPU**。本次重新预约、claim 后运行；慢路径、快路径和基线各自核对源码与二进制 hash，未覆盖旧成功结果。

## 顺序实验与停止条件

1. **输出写入哨兵**：在 native build 后将 `[1,151936]` logits 输出槽全部写成 NaN 并同步，单次 replay 后要求全部 finite，且四 rank 与各自 eager logits 在原容差内一致；完整 decode capture 计数 0。唯一新增变量是 replay 前的输出哨兵。若任一 rank 不通过，停止后续 serving/性能试验，记录原始 JSON/log。
2. **受限请求接入**：只在无结构性 mutation 的 disposable worker 内，将图 63 作为 batch 1 decode 的可用图发布。每步调用 SGLang 原 `load_batch` 更新输入和 FlashInfer 元数据，再在当前 stream 提交 Foundry native replay，并发布同流读完成事件；其他 batch 仍走 eager。四 rank 必须各记录首次实际请求 replay，且同机请求产生完整 32 token。此入口不宣称通用 serving owner pin。若图没有实际进入请求路径，或输出/资源检查失败，停止性能结论。
3. **同机稳态对照**：同一服务器脚本 `sglang_samehost_throughput.py`（SHA256 `7450e7e7897238787a3713b89798bf81be5e9796caa9d4f6a937b1685d7431a4`），固定 prompt、greedy、ignore EOS、32 token、并发 1、预热一次、重复 3 次；同机 monotonic 时钟采集 SSE 到达与总时长，要求候选与完整 capture 基线输出 token 序列一致。基线同 SGLang commit/Foundry overlay，仅 batch 1 完整 capture。对比中候选配置仍预备 64 bucket 但只构建图 63，基线只 capture batch 1；启动时间不是同覆盖范围的净收益，稳态只代表该 batch 1 工作负载。若没有收益，记录并停止扩图，回到 co-design 的收益路径选择。

原生 GPU 时间未在此实验单独量测；稳态报告的是同机服务请求边界，启动报告从启动进程到 `/health` ready。不得把请求 SSE 间隔误写成纯 GPU TPOT，也不得把 TP rank 时间求和。正常动态权重更新、memory saver、多个 bucket、graph 25 pull 和通用变更锁均不在本次验收范围。

后续[同二进制、同服务入口补充实验](2026-12-01-graph63-sharedpath-throughput.md)进一步定位了上述 13.67%：普通完整 capture 使用 Torch symmetric memory 并在图内产生 258 个 memcpy；使用相同 Custom AllReduce push 捕获同结构图后，与模板重建图的固定负载吞吐和 CUDA event replay 基本持平。故本页早期的吞吐差异应归于通信路径选择，不能归于模板重建。
