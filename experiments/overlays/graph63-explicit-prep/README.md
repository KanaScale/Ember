# Graph 63 显式准备候选补丁

目标：固定 SGLang fork `b8eab207d843333be3a5a6739678dd59fe47e89a` 加现有 static opt-in 工作区改动。此目录不是已验收服务器部署或 GPU 结果。原始来源快照保存在 `experiments/results/h20-2026-11-30-s1-first-plan-cpu-provider/source/`，未修改。

补丁顺序：先应用历史 `first-plan-candidate.patch`，再应用本目录 `workspace.patch`、`first-plan-receipt.patch`、`first-plan-entry.patch`；`push-finalize.patch` 独立修改 symmetric workspace。当前这些改动已应用于本地 `experiments/runs/sglang-foundry-dep-b8eab` 工作副本。该副本在本轮前已有 static opt-in 的三个 dirty 文件；不能将本轮整体 diff 归为本轮新增。

`ModelRunner.prepare_graph63_first_plan(binding_scope=..., no_active_work=...)` 是显式调用口，不在普通启动中自动调用。调用环境必须使 `ember` 包可导入，并在 `no_active_work` 使用同一 Framework 控制域排除请求和结构性写入。现有 fork 的所有权重更新、memory saver、checkpoint callback 和 group teardown 门禁**尚未**逐一接上；当前方法只用于隔离的首次 plan 诊断，不构成可服务的 graph owner 或 Ready。

`workspace.patch` 在 opt-in 下为 FlashInfer 分配独占且同步零化的 workspace；`push-finalize.patch` 在 workspace/epoch 零化和 TP barrier 后记录当前对象回执。它们的设备行为、额外显存、实际 plan 和 peer 映射尚未 GPU 验证。默认非 opt-in 路径保持原有共享 workspace 逻辑。
