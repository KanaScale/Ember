# 长前缀复用后的小批decode合并

状态更新：2026-12-06按用户指定撤回生产接入，恢复[预算接纳合格版本](2026-12-06-budget-rollback.md)。以下保留历史实验数据，相关测试和脚本已迁入`experiments/retired/resource-policy-20261206/`。

在预算接纳、跨组回收与前缀复用主线上保留小批decode合并执行：独立decode RPC146→73，前缀命中与逻辑prefill量不变。115 CPU、新旧SAVE/LOAD及完整输出通过；单轮LOAD吞吐+1.69%，SAVE−0.57%。调用减少已经验证，模型收益目前只有小幅趋势。

## 实现

- 原token调度、prefix匹配与物理组回收保持一致。预算模式下，同轮已有prefill且decode请求数不超过`max(1,max_batch//4)`，将decode转换为单token chunk，共用原`PrefillExecutionPlan.batch`。
- 沿用原总token预算、通信容量、KV页表、owned stream和COW复制。一次RPC完成后，decode仍走原`Scheduler.complete`，随后完成prefill；不增加等待凑批或延后调度。
- 较大decode批及纯decode迭代继续执行原持久图。新增`mixed_decode_batches/tokens`统计；`planned_batch_sizes`记录独立decode RPC。worker的prefill token计数包含混入的decode，逻辑prefill量仍以scheduler的原prefill chunks计数。
- 生产仅改`tp_engine.py`，无新用户开关、模型kernel或归档合同；预算入口默认值不变。

## 验证配置

假设：复用长前缀后新增的小批decode可借用已经排定的prefill前向，减少独立RPC与模型权重读取，保留原前缀收益。Qwen3-32B、TP4、GPU4–7、C64、context4096、2048→32、chunk128；同240个32 MiB物理组，回收至32组后再次访问原64个prompt。

基线为上一轮已优化物理组回收的冻结版本，候选仅增加混合执行；两边均使用新组回收，保留9168个可命中token。新旧各一次SAVE/LOAD。所有计时在h20用单调时钟采集；吞吐为2048输出token/整批生成秒数，RPC计时包含IPC与worker GPU完成等待，TTFT/TPOT由coordinator记录提交/发布时间。

## 结果

单次LOAD结果：

| 指标 | 原回收优化版本 | 合并执行版本 |
| --- | ---: | ---: |
| 独立decode RPC | 146 | 73（−50%） |
| 其中≤16请求的小批RPC | 104 | 31 |
| prefill RPC | 647 | 647 |
| 合入prefill的decode批 / token | 0 / 0 | 73 / 668 |
| 前缀命中token | 9168 | 9168 |
| 逻辑prefill token | 121904 | 121904 |
| 逻辑decode token | 1984 | 1984 |
| 吞吐（输出token/s） | 66.639 | 67.766（+1.69%） |
| 整批生成（秒） | 30.733 | 30.221 |
| 平均TTFT（秒） | 24.742 | 24.352 |
| 平均TPOT（ms） | 96.362 | 95.534 |
| 物理KV峰值（MiB/卡） | 7680 | 7680 |
| 生成后NVML（MiB/卡） | 24565–24567 | 24567 |

逻辑调度仍产生146个decode批；其中73个与当轮prefill共用一次前向，因此总模型RPC793→720。剩余31个小批处于没有prefill的迭代，继续用持久图直接执行。未暂停请求等待未来批次。

LOAD独立decode RPC耗时2.054→1.171秒，prefill RPC22.729→23.088秒，合计净省0.523秒，整批省0.511秒。合并减少重复调用，但附带decode增加prefill前向的工作，故总吞吐提升远小于独立RPC数量降幅。

SAVE为66.977→66.596 token/s（−0.57%）；独立decode RPC省0.900秒，prefill RPC增加1.096秒，整批增加0.175秒。四组均保持9168命中、121904逻辑prefill、1984逻辑decode、零抢占；冷批、再次访问及回收后全部64×32生成token与上一轮参考、新旧版本和SAVE/LOAD逐token一致。LOAD各rank零capture，回收后1 GiB物理KV及再次扩容通过，NVML新增最多2 MiB/卡。

另做相邻轮合批的CPU草案：仅当本轮有final prefill时，暂缓一次小批decode。两种实现令decode RPC146→131/126，却令prefill RPC647→652；未纳入生产或扩跑GPU，原型计数保留于`join-prototype.json`、`early-join-prototype.json`。

实验结束任务GPU进程为空；GPU4–7北京时间15:00–18:00预约`r_2c415f22f2864f04a971c48645681ccc`及20:00–22:00后续预约保留，未新建claim。

## 证据

- CPU：服务器115项通过；新增4项测试覆盖混合上下文/COW/输出与完成顺序、共享前缀、较大decode批和EOS。
- 服务器：`/home/kanascale/Ember/experiments/runs/mixed-decode-20261206/`，驱动`run_prefix_refresh_validation.py --model-check mixed_decode_model_check.py`；旧源`prefix-reclaim-20261206/source`，Runtime沿用合格v4。
- 本地：`experiments/results/mixed-decode-20261206/evidence/`；`comparison.json`汇总四组，原始`summary.json`包含完整输出、逐请求延迟、RPC计时、KV及NVML，`identity.json`保存逐文件身份，`remaining-gpu-processes.json`与scheduler记录保存清理证据。
- 源码：`experiments/results/mixed-decode-20261206/source-v1.tar.gz`，SHA256 `9e5a428e24872ff135b5ca43bb34ec6c392c3e5220f95cb2848521aebd3042a5`；逐文件身份由实验驱动保存。

适用说明：每组一次SAVE/LOAD，LOAD+1.69%和SAVE−0.57%不足以宣称稳定吞吐提升或已经消除相对LRU的历史损失；本轮未重测LRU/SGLang。四分之一batch是固定阈值，混合形状仅具本次Qwen3资格，其他模型/配置及通用延迟最优性不外推；既有预算与弹性KV适用范围保持不变。
