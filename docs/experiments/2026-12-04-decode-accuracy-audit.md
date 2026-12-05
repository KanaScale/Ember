# Decode融合精度审计

## 预注册计划

用户要求解释第26个生成token分歧，确认加速不来自精度牺牲。原单prompt最终logits≤2% NRMSE及同实现graph/eager一致，不足以回答该问题。

假设：新增prepare/attention的BF16舍入边界与归约次序导致微小扰动，经模型放大在近似并列的greedy选择处改变输出；替代假设为slot、mask、RoPE、归约或恢复错误。保持权重、输入前缀、TP4及25→32配置，分别控制push、prepare、attention，记录逐步完整logits；同输入算子与FP64数学参考比较，逐层查首次差异。旧/新两条完整teacher轨迹及4条中英/数学/代码短文本使用同一个独立Transformers FP32参考，同时记录未分片BF16参考作为舍入对照。检查top1 margin、KL/目标token NLL与误差分布，不能把token分歧本身当错误，也不能只用宽泛NRMSE门槛排除错误。

GPU仅用于数值诊断，不追加吞吐测试。失败定位后有针对性修正，代码变更须重验native/SAVE/独立LOAD；旧性能数字不能自动归给新代码。同一失败无新信息两次即停该路径。保存原失败与实测快照，使用有效0–3分配，结束清理进程、保留reserve、释放本任务claim。

## 结论

本次证据支持**BF16舍入/归约次序的扰动及并列argmax**，未发现新kernel的数学、slot/mask、KV写入或恢复绑定错误。没有使用更低精度权重/激活，也没有以低精度累加换速度；push反而使用FP32累加，新Q/K与attention在同输入FP64检查中总体更接近参考。

但“正常BF16数值差异”不等于“任务质量严格无损”。新组对独立FP32的65个不同decode前缀top1一致62/65，旧组64/65，平均KL也略高。所有不同点的FP32 margin都小于0.1；这些结果既不支持存在系统性算错，也**不能支持完全无精度/质量变化**。维持候选默认关闭，不把上一轮“固定配置追平性能、单点精度预算通过”升级为“无损加速”。没有为了强行复现旧输出而改变更准确的算子，也没有放宽门槛。

## 第26个token如何发生分歧

固定相同的25token prompt及前25个生成token，预测位置49（第26个输出）时：

| 候选 | token ID | FP32参考logit | 旧Ember BF16 | 新Ember BF16 |
| --- | ---: | ---: | ---: | ---: |
| ` seems` | 4977 | 25.8813629 | 25.875 | 25.875 |
| ` is` | 374 | 25.7879524 | 25.750 | 25.875 |

FP32差0.0934105；此量级BF16相邻值间隔0.125。新组两者量化成相同的25.875，`torch.argmax`返回最先出现的最大值，即较小ID374。旧组仍区分这两个值，选择4977。选择不同词后，后续输入已不同，不能把后续自由生成逐token差异继续归为同输入数值错误。

在相同输入上只切换push或prepare就能触发这次并列；只切换attention没有改变该点argmax。整组在此点的logits NRMSE0.8712%，低于旧组0.9421%；KL0.0010785，也低于旧组0.0019839。即使整体分布更接近FP32，BF16近似并列处的离散argmax仍可能改变。

## 同输入算子与逐层定位

Q/K/attention使用位置49的真实模型数据，四rank×64层共256个样本；参考以FP64计算，并保留norm→RoPE的BF16边界及最终输出舍入。attention参考用相同Q、KV而非两条已经分叉的隐藏状态。

| 检查项 | 旧实现平均NRMSE | 新实现平均NRMSE |
| --- | ---: | ---: |
| Q norm + RoPE | 1.8494e-5 | 4.8632e-6 |
| K norm + RoPE | 3.7819e-6 | 3.5715e-7 |
| attention | 9.2449e-6 | 5.8451e-6 |
| V写入 | — | 0，精确一致 |

Q与FP64舍入参考不同的元素从310/524288减少到61/524288，K从34/65536减少到7/65536。attention不同元素数117→126，但新组平均误差及最大绝对误差均更小（maxabs0.03125→0.0078125），不只选择有利指标。

在32768元素的真实TP4归约中（随机、零值和抵消输入），新push四rank均与FP64求和后BF16舍入**逐元素相等**；旧one-shot相对同参考有7587元素不同，NRMSE0.2846%、maxabs0.0625。上游固定kernel `sgl_kernel/vec.cuh::reduce_vec`明确以FP32累加后cast，资源间接表没有改动这段数学。

相同前缀的第一层attention输入逐元素相等；从下一层输入开始出现小差异，例如rank0 layer1 maxabs0.00292969，随后逐层传播。没有发现读错初始token、KV位置或跨rank输入。算子插入检查仅发生在独立eager诊断，不进入性能路径。

## 多前缀独立参考

同一checkpoint，Transformers FP32/eager、禁用TF32、64层分布在四GPU；另直接加载未分片模型BF16参考，保留Transformers默认的FP32 RoPE频率buffer。样本为旧/新生成轨迹各32个预测位置，以及中英/数学/代码4个短文本末8个位置。去掉首个prefill结果并按完整输入前缀去重，得到65个不同decode位置；原90条未去重结果也保留，两个分叉前的共享前缀不能当独立样本。

| 实现 | 平均logits NRMSE | 平均KL（FP32→实现） | 与FP32 top1相同 |
| --- | ---: | ---: | ---: |
| 旧Ember | 1.7378% | 0.00070484 | 64/65 |
| 只改push | 1.7159% | 0.00053206 | 63/65 |
| 只改prepare | 1.6330% | 0.00061580 | 63/65 |
| 只改attention | 1.8419% | 0.00063308 | 64/65 |
| 新Ember整组 | 1.7513% | 0.00075416 | 62/65 |
| Transformers BF16（直接加载） | 2.4159% | 0.00099420 | 63/65 |

新组三个不同位置的FP32 margin分别0.0934105、0.0397949、0.0070190；旧组仅0.0397949处不同。四个控制文本中新增一个低margin差异。输入是小规模定位集，不是任务质量benchmark，不能用其NLL宣称泛化质量提升（轨迹token本身不是外部真值标签）。

审查中发现并修正了**辅助参考脚本的构造问题**：先加载FP32后整体`.to(bfloat16)`会连RoPE频率buffer一起截断。该初版辅助BF16参考不能代表标准直接加载路径，保留在`oracle/bf16.pt`及`analysis-before-direct-bf16.json`，不用于最终表格。补做独立`from_pretrained(dtype=bfloat16)`，确认参数BF16、RoPE频率FP32；最终结果在`oracle-bf16-direct/`。FP32主参考与五组Ember结果不受影响。直接BF16参考也在第26token处与FP32不同，强化这是BF16敏感决策而非Ember独有错误的证据。活动oracle脚本已改为两种dtype分别直接加载，避免再次发生此混杂。

也复核了NRMSE尾部：旧组最大15.9767%、新组9.0119%，均超过之前只针对原prompt单点设置的2%。旧组最差点的KL仅3.59e-5且FP32 top1 margin8.69，说明logits NRMSE不能独自代表分布/决策精度；之前的单点预算不可外推为所有前缀保证。本次不修改或放宽原门槛，而是公开完整分布与替代指标。

## 恢复与回归

- 从上一轮**原始归档**独立LOAD旧/新引擎；四rank分别对同一旧轨迹32个位置的全部151936维logits，与本次对应native诊断逐元素一致（maxabs0）。两组LOAD capture均`[0,0,0,0]`。排除本次分歧由Persistence/Restore引入。
- 新增严格FP64算子回归：长度1/15/16/17/63/64/255/256、非连续slot、三个batch，Q/K和attention相对FP64舍入参考NRMSE<0.1%；V写入及未触碰的KV逐元素保持。3项GPU测试通过。
- 增加push随机/抵消/零值FP64精确和检查；相同逻辑已在本次真实TP4审计中四rank通过。
- 生产kernel、模型与引擎代码**没有修改**，仅新增审计脚本和数值回归；上一轮实测源码继续保留。不追加吞吐轮次。

## 来源与资源

服务器根目录`/home/kanascale/Ember/experiments/runs/decode-accuracy-20261204`：`oracle/`含FP32/BF16完整logits与cases；`audit/`含五组逐步logits、四rank逐层/算子数据；`analysis.json`含逐位置top5/margin/KL；`restore.json`与原始日志保存独立LOAD验收。`audit-source`与`restore-source`隔离快照，后者仅替换实验diagnostic hook，不改运行时执行实现。

沿用固定Torch2.14.1+cu130、FlashInfer0.7.4、Triton3.8.0、Transformers5.19.0、SGLang kernel b8eab207、Ember Foundry8ebf121。主体诊断复用GPU0–3、14–15点reserve `r_453021ddedb84889be08be82fa435cb3`。补充直接BF16参考使用claim `c_21bf6b2812c94f63b8b8151db8bb28f2`，北京时间15:04:57申请、15:05:55自动释放；GPU清空，用户未来reserve未取消。源码/原始tensor SHA及最终scheduler回执随证据保存；不哈希完整checkpoint，不修改旧结果。

最终证据本地保存于`experiments/results/h20-2026-12-04-decode-accuracy/evidence/`：176文件（175份SHA核验全部匹配，加清单本身），压缩包2,516,161字节、SHA256 `a0d15b073c9a23cd9ab3c7c11c3bffacde12bea5316d0604faabb334a570c785`。关键位置全词表logits随包下载，其余全量tensor留服务器并记录SHA。全部活动`ember/`源码与本次GPU快照一致；15:06:55确认GPU0–3为空，无本任务claim，未来reserve保留。语法、文档链接及diff检查通过，未提交/推送。
