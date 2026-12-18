# 四 rank 当前参数：Framework → Runtime CPU 接缝

日期：2026-11-30。范围：本地 CPU 合成图；GPU 实验继续暂停。本记录检验**已准备的本地 tensor 能否被 Runtime 按 rank 绑定并持有**，不检验真实 SGLang 的资源初始化或 graph 63 全模型执行。

## 可证伪问题与方法

假设：同一代表图结构和声明式 kernel ABI，给四个 rank 各自的 `BindingScope`、当前 model/KV/decode/output tensor 与 owner pin 后，[Framework 资源适配器](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/graph63_framework_resources.py)和[Runtime v2 producer](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/current_v2_sections.py)可以生成四份不同的本地参数；资源换代时已生成产物失效。反例是四 rank 参数被复制成同一地址、Runtime 只持有裸指针、或者 owner 失效后仍能序列化。

本轮仅给要求外部 pin 的 [Graph63FrameworkResources](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/graph63_framework_resources.py) 增加 `require_live(scope)`，使其受守护的 catalog 和 tensor lease 可作为下游 section 的 owner；通用 `CurrentTensorResources` 不因此冒充完整 owner。新增[四 rank 集成测试](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/tests/test_graph63_framework_resources.py)：同一合成 kernel+event 代表结构，三个有明确 ABI 的字段分别绑定当前 `decode.input_ids`、当前 embedding 权重和当前 logits output；每 rank 使用自己的 binary variant、资源 catalog、函数 lease、event/generator/allocator 合成回执。测试将四份 v2 section 往返解析，并替换 rank 1 权重、撤销 rank 2 pin 后重查。

## 结果与边界

- `python -m unittest tests.test_graph63_framework_resources tests.test_current_tensor_resources tests.test_current_v2_sections -q`：23 项通过。四份参数的地址分别等于各 rank 当前 tensor 地址、彼此不同；公共结构 hash 一致，v2 sections 各自 round-trip。权重换代或 pin 撤销后对应产物的 `require_live()` 拒绝，其余 rank 仍有效。
- 这证明 **Framework 已准备 tensor → Runtime 绑定、校验并持有** 的接口可以组合。测试使用合成图、假 tensor/函数/allocator/owner；没有证明真实 Framework 会在免完整 capture 的时点准备资源，也没有认证 CUDA handle、device 完成、实际模型输出或启动收益。
- 真实 graph 63 仍缺逐节点当前 ABI/参数、FlashInfer 首次 plan 与 float workspace 首用零化、真实 owner manager、当前 module/function registrar、push peer/epoch、VMM/generator/event 和 native 单图入口。旧[覆盖矩阵](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-graph63-coverage/coverage.md)显示 1,095 节点均无目标 rank 完整当前绑定；本合成图不能减少那个分母。

下一处高风险门槛是**真实 Framework 来源**：固定 fork 的 FlashInfer workspace 由 `torch.empty` 创建并可能共享；本地首次 plan 候选在没有真实 owner manager/零化回执时于播种前拒绝。[首次 plan 审查](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-first-plan-cpu-provider/reviewer-report.md)与[owner/零化来源审计](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/docs/team/tasks/2026-11-30-s1-first-plan-owner-zero-contract/framework-report.md)已定位这一阻塞。继续写合成参数测试不会回答它；后续须在固定 fork 的真实资源初始化边界证明可显式准备、保持到 Runtime 消费，且不靠目标 rank 的旧归档或完整 capture。

## 后续实现：rank 本地准备入口

按用户要求开始接真实调用边界：[prepare_graph63_rank](https://github.com/KanaScale/Ember/blob/b103bcb94242372b4dddaf41d20b0d69f1ed199b/ember/research/graph63_rank_preparation.py)现在一次接收当前 Framework runner/decode owner/pin、代表公共结构和当前 Runtime providers，物化 tensor 目录，生成固定 logits output，调用严格 v2 producer，并返回同时持有目录与 sections 的对象。任何节点、输出 schema 或 owner 缺失时不发布结果，并关闭本入口已取得的 tensor lease。四 rank 合成测试已改走该入口，另增加不完整当前节点拒绝用例；`python -m unittest tests.test_graph63_framework_resources tests.test_current_tensor_resources tests.test_current_v2_sections -q` 共 24 项通过。该入口未调用目标 rank 归档或 capture。真实 Framework owner manager、首次 attention plan/零化、1,095 节点当前函数与参数、129 次 push 当前注册以及 native 图构建仍缺；所以状态是**CPU 实现并验证入口，真实模型未验证**。
