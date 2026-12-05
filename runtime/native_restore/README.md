# Ember 原生恢复 Runtime

活动入口为 `apply.py`，从文件SHA固定的合格attribute-copy Runtime源码生成InitPlan记录/重放及逐图完成机制。该补丁从历史流水线实验提升为维护入口；不包含准备缓存、保留exec或CUgraph的实验分支。

现成合格环境：`/home/kanascale/Ember/experiments/runs/restore-native-pipeline-20261204/runtime-v4`。构建身份在同目录上级`identity-v4.json`；ops SHA `61afdcf610d3ef3d44835b78c794736e8e58d5e372977f02918010a5be9a72e2`，hook SHA `e011175215eac81c15029dd6a6d4dbc8b613887adb2263494931b0784ee16adc`。设置PYTHONPATH选择该包，同时沿用已合格依赖环境；不要指向旧retained/source-graph实验Runtime。

重建时先复制合格输入源码，再运行`python runtime/native_restore/apply.py <private-source-copy>`，沿用固定编译/link身份，不覆盖旧库。2026-12-04已核验补丁生成的binding.cpp、CUDAGraphParallel.cpp、CUDAGraphInternal.h与合格foundry-source-v4字节完全一致；新构建仍须保存新身份并重新SAVE。

Ember在`restore_init.configure_runtime()`固定提前exec预热、关闭无收益memory节点额外预热、开启kernel属性复制和逐图完成。Foundry库保留其通用接口，但这些值不是Ember的可选恢复策略。Framework仅在TP4 BF16 fused FlashInfer SAVE/LOAD使用InitPlan；其他配置使用既有warmup路径。

历史变体及旧实验入口见[归档](../../archives/restore-policy-experiments-2026-12-04.zip)，结论和验收见[统一恢复记录](../../docs/experiments/2026-12-04-restore-unified.md)。旧实验必须使用其冻结源码/Runtime，不能将旧参数传入当前引擎。
