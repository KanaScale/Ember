# 恢复截图对应的预算接纳版本

按用户要求恢复“物理预算驱动容量/接纳＋首版按物理组回收”版本。81份生产源码、全部190份冻结快照文件逐字节一致；后续跨组依赖回收和混合decode生产接入已撤回。服务器105项CPU检查、原冻结版与回退版各一次Qwen3-32B LOAD通过。

## 恢复范围

- 目标：`memory-budget-20261206/source-v3.tar.gz`，SHA256 `b5bc6e35b9cfb8c4ef92990ac171cc9ea9fbf8ffd11a21825c6cd70aa6fe910b`，对应[截图中的实验](2026-12-06-memory-budget.md)。
- 恢复`ember/prefix_cache.py`、`ember/scheduler.py`、`ember/tp_engine.py`和`tests/test_tp_engine.py`；其余生产源码已与目标一致。
- 保留预算接纳、首版组回收、在途去重、紧凑分配、弹性KV和更早优化。ADR-050/051退役，相关测试与脚本迁入`experiments/retired/resource-policy-20261206/`，历史结果和冻结源码保留。
- 回退前备份：`experiments/results/rollback-budget-20261206/before-rollback.tar.gz`。未执行git reset/clean，未覆盖其他工作区成果。

## 单轮吞吐核验

假设：恢复源码后，应与原冻结版保持相同输出、执行量和资源占用。Qwen3-32B、TP4、GPU4–7、C64、context4096、2048→32、chunk128、24576 MiB设备预算；两组使用同一原合格归档、Runtime v4、解释器和同机计时，各一次LOAD。先单请求预热并清缓存，再冷批与再次访问，随后定量回收和再次生成。

| 指标 | 原冻结版，本轮 | 回退版，本轮 |
| --- | ---: | ---: |
| 冷批吞吐（输出token/s） | 62.987 | 62.508（−0.76%） |
| 再次访问吞吐（输出token/s） | 192.779 | 193.214（+0.23%） |
| 冷批 / 再次访问实际prefill token | 131072 / 18096 | 相同 |
| 冷批 / 再次访问prefill RPC | 765 / 173 | 相同 |
| 再次访问prefix命中token | 112976 | 相同 |
| 两阶段抢占次数 | 0 / 0 | 相同 |
| 请求后物理KV（MiB/卡） | 7680 | 相同 |
| 请求后NVML（MiB/卡） | 24565–24567 | 相同 |

两组完整64×32输出、冷/再次访问输出及回收后再生成与原参考一致，LOAD各rank零capture，物理预算均为240组。源码身份和执行量已恢复，单次吞吐差异在0.8%以内；回退版本次两项吞吐也高于截图历史值61.052/187.180 token/s。

任务GPU进程已清理；保留GPU4–7北京时间15:00–18:00预约`r_2c415f22f2864f04a971c48645681ccc`及20:00–22:00后续预约，未创建claim。

## 证据

- 本地：`experiments/results/rollback-budget-20261206/`，`restored-identity.json`及`evidence/comparison.json`、`identity.json`、`cpu.log`、`commands.json`、两组`summary.json`与worker日志。
- 服务器：`/home/kanascale/Ember/experiments/runs/rollback-budget-20261206/`，`run_validation.py`保存完整启动、分配检查及作业清理逻辑；两组均只读原合格模型归档。
- 本地无Torch的相关子集48项中47通过、1项跳过；包含Torch的完整105项在服务器通过。退役测试以`.py.txt`保存，避免被当前默认测试发现误导入。

适用说明：恢复相同源码与原执行量不保证每次计时数值完全相同，单轮不作通用性能排名或稳定提速结论。本机最初尝试完整测试时因未安装Torch出现导入错误，已改在原服务器环境完成全部检查；预算模式及首版回收的原适用范围保持不变。
