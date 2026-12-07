# 核心算子调用方资源接入 schema：第一阶段

2026-12-06，在保留 ADR-059 的主线上实现。用户暂停继续调优 prefill 通信免复制，转向让算子接受 Ember 资源规划；原计算实现和既有累计优化保留。

## 实现

入口为 `TPConfig.operator_resources=True` / `--operator-resources`。扩展原 `ActivationArena`、生命周期规划器、`StepResources` 和执行资源合同，准备时分配并绑定，运行时取实际形状对应的视图。

| 调用方资源 | Ember 的职责 | 原计算实现 |
| --- | --- | --- |
| QKV、gate/up 输出 | 规划生命周期并传入 `out` | Torch mm/addmm |
| SiLU 输出 | 复用原 arena，传入 `out` | 原 FlashInfer SiLU |
| 首层 input norm、各层 Q/K norm 输出 | 新增 schema 资源并绑定输出地址 | 原 PreparedNorm 选定的 RMSNorm 后端及 PDL |
| prefill/decode attention 输出 | 同一 arena 按实际 query 形状传入 `out` | 原 FlashInfer paged attention wrapper |
| attention 浮点 workspace | 复用原 workspace plan，记录算子参数对应关系 | 原 wrapper 构造及执行 |
| 页表与 prefill 元数据 | 复用原图输入和 StepResources，记录参数与资源字段对应关系 | 原 plan/执行接口 |

QKV 的 V 切片存活到 KV 写入；Q/K norm 输出存活到 RoPE；attention 输出存活到行投影；gate/up 与 SiLU 输出在消费结束后复用。统一图租约阻止图仍持有地址时释放。`operator_resources` 合同版本1及 arena 版本2进入原 execution digest；开启后需新 SAVE，关闭时原配置身份保持兼容。

## 验证

假设：只改变公开 `out` 的存储归属，原算子应保持完整模型结果与 SAVE/LOAD 一致。配置：Qwen3-32B、BF16、TP4、C64、context4096、chunk128，LOAD 固定240个物理 KV 组；GPU4–7。本轮做一次 SAVE/LOAD 正确性检查。

- 首版58项相关 CPU 检查通过；补充元数据绑定后21项复验通过。覆盖存活区间冲突、不同批次、NaN 污染、输出地址、参数不变及图租约。
- 每 rank 的385个逻辑输出由原规划器分配至3个物理槽，共7,471,104 B（7.125 MiB），跨层、prefill 和 decode 串行复用。
- 新 SAVE/LOAD 各28图通过，跨模式图输出一致；LOAD 的64条2048→32完整生成结果与既有 fixture 一致。输出存储先污染为 NaN，执行前后绑定地址相同，LOAD 零 capture。
- GPU 作业已清理，本任务 claim 已释放，未取消 reserve。

## 证据

- 冻结源码：`experiments/results/operator-resources-20261206/source-v2.tar.gz`，SHA256 `2924c149a12904490de7709f39c558cfc8c813896c9884be6fe584176b6c8d8b`。
- 服务器：`/home/kanascale/Ember/experiments/runs/operator-resources-20261206`。`source` 为生产快照，`probe-source` 仅添加实验诊断 RPC；注入及哈希见 `probe-overlay.json`。
- 原 Runtime v4 未改；版本与 fixture 哈希见 `identity.json`，CPU 记录见 `cpu-tests.log` / `cpu-tests-v2.log`。
- 本地证据：`experiments/results/operator-resources-20261206/evidence/`，核心结果 `validation.json`，完整检查 `model/save/summary.json` 与 `model/load/summary.json`；86份生产源码与冻结包逐字节一致。

后续按用户要求完成[开关LOAD对照](2026-12-06-operator-resource-load.md)：同配置每组一次，开启后实际少4 MiB/卡，吞吐+0.36%、启动少0.194s；生产代码保持本阶段版本。

本阶段默认关闭，只在显式开启时使用，当前入口要求 BF16、FlashInfer、非 decode_fusion fastpath。7.125 MiB 是规划的输出存储容量，不是实测节省；后续单轮小幅趋势不等于稳定提速。未开放 `out` 的 RoPE、后端内部存储和局部 logits 沿用原所有者；未启用的 LSE 不额外分配。其他模型和配置尚未取得本阶段 GPU 资格，图恢复加速研究继续暂停。
