# KV 有效内容覆盖取代整组清零

在用户指定的预算接纳回退版本上，仅修改三份生产源码，去掉动态KV物理组的重复初始化。新SAVE/LOAD、NaN污染及跨版本完整输出通过；单轮冷批吞吐未下降，实际显存与执行量相同。保留这项热路径精简。

## 实现

- `KVResidencyPlan`合同版本4：有效内容由模型KV写入或COW有效前缀复制产生，attention仅读取页表和末页长度指定的有效区域；group0保留零初始化及图padding职责。
- `KVVirtualMemory.update`只清零group0；动态组提交不清零。显式`zero()`继续服务诊断；固定VA、32 MiB粒度、映射/回收、引用及原调度全部保留。
- `DecodeExecutionPlan`将弹性KV的恢复内容声明为`discard`，其有效内容依照上述合同生产。合同digest变化，新版使用新SAVE归档。

## 单轮验证

假设：有效KV读取前已有生产者完整覆盖，动态提交时的清零可删除。Qwen3-32B BF16、TP4、GPU4–7、C64、context4096、2048→32、chunk128、24576 MiB设备预算、Runtime v4；旧版LOAD一次、新版NaN污染SAVE一次、新版正常LOAD一次。模型墙钟与进程启动均在h20用单调时钟采集。

| 指标 | 旧版LOAD | 新版LOAD |
| --- | ---: | ---: |
| 冷批输出吞吐（token/s） | 63.537 | 63.775（+0.37%） |
| 再次访问输出吞吐（token/s） | 191.178 | 198.174（+3.66%） |
| 初始化至再次访问累计清零（MiB/卡） | 7840，245次 | 32，1次 |
| 请求后NVML（MiB/卡） | 24565–24567 | 相同 |
| 物理KV（MiB/卡） | 7680 | 相同 |
| 进程启动（s） | 18.598 | 18.515 |
| 冷批/再次访问prefill token | 131072 / 18096 | 相同 |
| 冷批/再次访问prefill RPC | 765 / 173 | 相同 |

两组物理预算均240组，再次访问命中112976 token，抢占均0；全部64×32输出及回收后再生成一致，LOAD各rank零capture。新版SAVE将245个非padding物理组填为BF16 NaN，仍通过完整输出对照。服务器86项资源/KV/调度CPU测试通过；本地29项相关CPU检查通过。

本轮确认减少7808 MiB/卡初始化写入和244次清零调用。再次访问没有新增commit或清零，故其3.66%吞吐变化不归因本优化；不追加重复测量挑选更好结果。

## Runtime 显存账目

两组准备期账目完全相同：schema声明15807.732 MiB/卡，Torch allocated15955.555 MiB、reserved16130 MiB，设备实占约16914.875 MiB。已保存退出前allocator segment/state快照；schema、Torch及外部VMM计数口径不同，暂未建立这约1107 MiB差额的逐项物理所有权证明。本轮未修改Runtime分配器或释放其内部存储。

## 证据

- 基线：`memory-budget-20261206/source-v3.tar.gz`，SHA256 `b5bc6e35b9cfb8c4ef92990ac171cc9ea9fbf8ffd11a21825c6cd70aa6fe910b`。
- 本版：`experiments/results/kv-initialization-20261206/source-v1.tar.gz`，SHA256 `224f3747587833ded36a211507a8e5599487510685a6b7adc3e727617968004b`；生产差异仅`kv_residency.py`、`kv_vmm.py`、`execution_plan.py`。
- 本地：同目录`evidence/comparison.json`、三组`summary.json`、`*-audit/`、`identity.json`、`cpu.log`及作业清理记录；脚本为`experiments/run_kv_initialization_validation.py`和`kv_initialization_instrument.py`，污染/计数/显存审计仅实验加载。
- 服务器：`/home/kanascale/Ember/experiments/runs/kv-initialization-20261206`；保留独立冻结实验源码，不覆盖服务器其他未提交成果。
- GPU4–7 claim `c_dbf5eb44c95a4db8ad5a9952c6015359`实际使用北京时间2026-12-06 18:04–18:08，已释放；GPU进程清空，20:00–22:00预约`r_bd417c97e04d493f94ccb03a94f3e938`保留。

适用说明：本次是固定配置单轮结果，确认删除多余工作与未观察到吞吐回退，不宣称稳定吞吐提速或新增显存容量收益。NaN实验覆盖已运行的FlashInfer路径，不自动扩展到其他后端；新增后端须满足有效区间读取合同。Runtime显存差额不能直接作为可回收量，部分计数范围重叠；新合同需新SAVE，旧归档不能直接用于新版。
