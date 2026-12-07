# 词表并行 greedy：已接入，单次 LOAD 验证通过

在保留的图池共享及KV/前缀主线上累计接入词表并行greedy。各rank计算局部最大值，只汇集候选分数与token ID，再选择全局结果；生成路径不再汇集完整词表logits。按用户要求，只记录一次LOAD性能运行，SAVE仅准备归档与检查正确性。

## 实现

后续已完成[统一预热与诊断顺序的前后LOAD对照](2026-12-06-vocab-greedy-matched.md)：各一次，吞吐65.680→63.107 token/s（−3.92%），请求后实际少98 MiB/卡；分阶段结果及归因边界见新记录。下方保留首次单次运行原始数据。

- `greedy_output`定义输出合同：int64 token ID、FP32候选、有效词表范围、最小全局ID优先的并列规则及串行内容生命周期。BF16分数转FP32保持数值，FP32传输当前词表ID精确；尾部padding和空rank排除。
- `VocabHead.greedy`沿用原局部GEMM，使用现有原生TP通信汇集每行四个FP32值。Qwen3 C64/TP4候选通信buffer为4096 B；权重精度、模型主干、KV和调度保持原路径。
- decode图与正常prefill返回token ID；worker直接消费。完整logits通过显式诊断路径使用CPU/Gloo汇集，保留数值诊断能力。原图输出借用、资源租约和SAVE/LOAD路径继续复用。
- schema合同进入执行资源digest；fastpath归档身份更新为`dense-decoder-v3-vocab-greedy`，需要新SAVE。该算法为词表并行top1，schema负责输出语义、通信存储及持久化一致性。

## 单次数据

配置：Qwen3-32B BF16、TP4、GPU4–7、C64、context4096、2048输入→32输出、chunk128；固定240物理KV组/7680 MiB。单次LOAD启动后完成一批64请求，无再次访问或性能对照组。完整logits诊断放在计时和NVML采样之后。

| 指标 | 本次 LOAD |
| --- | ---: |
| 输出吞吐 | 60.753 token/s |
| 64请求总耗时 | 33.710 s |
| 请求后NVML | 24353 MiB/卡 |
| 进程启动至Ready | 18.775 s |
| 引擎构造至Ready | 18.718 s |
| 前缀命中 / 抢占 / 接纳等待 | 0 / 0 / 626 |
| LOAD capture次数 | 四rank均0 |

56项CPU检查通过，覆盖BF16/FP32、并列最大值、NaN、无穷值、padding、空分片、大token ID，以及真实TP2/TP4 CPU模型。新SAVE/LOAD各28个图输出与完整logits argmax逐位相等；64×32生成token与已有正确性样本完全一致。旧样本仅用于输出校验，没有读取其性能数据作对照。

## 证据

- 冻结源码：`experiments/results/vocab-greedy-20261206/source-v1.tar.gz`，SHA256 `b2fa331f7c20bfa76aeae0b07e7f5fc85be4a23fa3665a8d2b972b30858b843a`。
- 本地证据：同目录`evidence/`中的`result.json`、`commands.json`、`model/save|load/summary.json`、CPU日志、归档元数据、Runtime哈希及调度状态。
- 入口：`experiments/vocab_greedy_model_check.py`、`experiments/run_vocab_greedy_validation.py`；服务器冻结目录`/home/kanascale/Ember/experiments/runs/vocab-greedy-20261206`。Runtime仍为合格v4，二进制未修改。
- 使用原GPU4–7北京时间20:00–22:00预约`r_bd417c97e04d493f94ccb03a94f3e938`；作业已清理，没有新增claim，预约保留。

适用说明：本轮证明正确性并给出单次运行数据，没有性能对照，尚不能确认提速、实际显存节省或吞吐无回退。GPU资格限上述Qwen3配置；生成路径为greedy，完整logits诊断不纳入性能指标。FP32候选ID合同要求词表不超过2**24；改变输出合同需要新SAVE。
