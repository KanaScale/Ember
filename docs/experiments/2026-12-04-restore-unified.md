# 原生恢复路径收敛与回归

## 选择与范围

用户要求整合已验证有效机制、清理失败/无收益开关并保留记录。选择InitPlan+CPU权重双缓冲+提前module/exec预热+逐图交接作为统一原生恢复策略；不把CUgraph复用的单轮、不一致恢复改善升级为默认。准备缓存、完整exec保留、CUgraph保留、first-warmup/early-weight等变体退出活动运行路径。decode优化和通信算法不属于本次清理范围。

删除7个TPConfig/CLI恢复参数及所有组合校验/worker环境选择/GraphManager调度分支；11个旧实验runner/overlay在逐文件核验后移出活动目录。清理前69份源码/测试/补丁保存在`archives/restore-policy-experiments-2026-12-04.zip`，全部历史报告、服务器与本地原始实验数据保留。生产Runtime补丁入口为`runtime/native_restore/apply.py`，其三份输出已与合格foundry-source-v4逐字节一致，无准备缓存/exec保留等失败分支。

`TPConfig.uses_init_plan`由TP4、BF16 decode_fusion、FlashInfer和SAVE/LOAD自动派生；不接受恢复策略开关。TP2、其他后端、native/eager保留各自已存在生命周期，不推广固定InitPlan。统一路径将合格Runtime环境策略固定在Framework调用边界，不能被旧shell消融值静默改变。

新归档身份`restore_protocol=tp4-init-plan-v1`明确区分旧实验布局，需要新SAVE，不回填旧归档身份。运行时仍验证实际配置和地址、重放真实初始化分配、重置通信/KV、恢复图、完成权重和prefill后才提交全组Ready。通用warmup路径保留，其交接顺序有独立测试。

## 有界验收计划

CPU先覆盖配置选择/旧参数拒绝、旧环境策略覆盖、InitPlan实际重放、未填权重不得执行、异常关闭生产线程、通用allocator顺序、协调器/HTTP/调度器。固定使用合格Runtime-v4：ops SHA61afdcf610d3ef3d44835b78c794736e8e58d5e372977f02918010a5be9a72e2、hook SHAe011175215eac81c15029dd6a6d4dbc8b613887adb2263494931b0784ee16adc；本轮不升级或重编二进制。51项CPU：50通过，1项Node.js缺失跳过。

清理后首次GPU验收唯一主要变量为移除实验配置、自动选择统一策略；不是新算法收益实验。Qwen3-32B BF16 TP4，25输入/32输出、C1，context64、num_blocks32，七bucket1/2/4/8/16/32/64，decode_fastpath+decode_fusion。一次新SAVE、一次LOAD，各诊断前首次请求、完整正确性、warmup请求；LOAD只测一次正式请求。真实模型标准：完整logits历史SHA、七bucket/eager/teacher/chunk/split/重复切图及32token一致，LOAD零capture/零decode warmup、属性setter错误0，逐bucket交接完成、早期预热完成。h20本机单调时钟计时，不将旧实验收益归给新清理版本。

正常GPU4–7申请冲突后未运行；用户随后明确授权本轮临时0–3。运行前重新查询scheduler并检查真实进程，不修改reserve，明确记录无claim；570秒停工作/600秒清理，外部任务出现立即停止，只管理本任务进程。例外仅限本轮。隔离目录`/home/kanascale/Ember/experiments/runs/restore-unified-20261204`，源码冻结346文件。若正确性失败，保留证据并停止正式测量。

## 最终验收结果

GPU一次新SAVE+一次LOAD均通过，清理后路径已完成固定配置模型验收。LOAD配置实际记录restore_protocol=tp4-init-plan-v1，四rank七bucket完整logits历史SHA、eager、teacher/chunk/split、重复切图及32token一致，零capture、零decode warmup、无LOAD属性setter失败或CUDA错误。每rank均观察到提前exec池预热完成和逐bucket交接。没有依赖旧实验开关启用功能。

| 本轮LOAD指标 | 值 |
| --- | --- |
| Popen→health启动 | 18.064508s |
| 正式native graph_build，rank0/1/2/3 | 39.966 / 85.411 / 41.956 / 79.141ms |
| 恢复窗口含交接，rank0/1/2/3 | 40.280 / 87.170 / 43.687 / 80.965ms |
| 单轮输出吞吐 | 126.467token/s |
| TTFT / TPOT | 32.478 / 7.113ms |

这是代码收敛回归，不是同期新旧A/B。最慢rank仍存在约85ms波动，不能因清理宣称恢复提速，也不能将此前CUgraph候选52ms或其他历史最佳值归给当前路径。吞吐和启动仅为本轮观测，没有额外调参或重复测量。

北京时间22:42:53–22:43:47，作业54.135秒exit0。本任务进程和GPU0–3进程均为空；reserve前后一致，没有claim可释放。保留本轮明确临时使用授权记录，不延伸为未来默认借用。

最终CPU51项：50通过、1项因Node.js缺失跳过；Runtime补丁3份输出与合格v4源文件字节一致。449个证据文件SHA核验通过，346份活动源码与GPU冻结manifest一致。`archives/restore-policy-experiments-2026-12-04.zip` SHA `76bef9961ac874062b8f569e04122395a77999d780fc391786a7efbdc11b80eb`，含清理前69份源文件；本轮移出11个旧runner/overlay，Ember主模块较清理前净减少100行。所有既有dirty成果、实验结果和历史记录保留；无提交/推送。

当前维护入口：[Runtime](../../runtime/native_restore/README.md)、[引擎使用](../native-tp-engine.md)、[验证脚本](../../experiments/native_tp_restore_check.py)。复现旧实验应使用归档或原实验冻结源码，不将旧参数移植到当前引擎。
