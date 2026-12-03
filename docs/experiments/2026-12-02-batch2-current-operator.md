# Batch 2 四 rank 当前算子参数实验

日期：2026-12-02。状态：GPU 四 rank 算子级验收通过。此实验仅检验算子级参数生成，不构建完整 native Graph，也不验证模型输出或性能收益。

## 11:35 实际运行与结果

h20 GPU 0–3 在调度器监控新鲜且无进程时取得 claim `c_c24ae2e5535640d4831040cf3b8d3dd3`，北京时间 11:34:21–11:37:24。使用下面固定身份和独立输出目录 `results/run-20261202-1135` 启动 SGLang。四个 rank 均报告 `current-operator-parameters-validated`、`current_nodes=769`、`native_functions=769`、`full_model_capture_calls=0`，公共结构 SHA256 均为 `e72e7b46797a544563f7e88436f988a61017dcb817b34f99585877053d64e8e7`。摘要（本地材料，未纳入 Git：`experiments/results/h20-2026-12-02-graph62-current-operator/run-20261202-1135/summary.json`）的最终状态为 `four-rank-current-operator-parameters-validated`；四 rank 原始回执与服务器日志（本地材料，未纳入 Git：`experiments/results/h20-2026-12-02-graph62-current-operator/run-20261202-1135`）已复制到本地，摘要 SHA256 `a7ff3261427e931b149e422399e468a2da1eaf78a0888524094f5c404ab6ce77`。

服务器单调时钟从子服务启动到健康就绪为 147.066 秒，只作本次诊断。runner 随后停止服务（`server_exit_code=-9` 是进程组清理结果）、等待 GPU 清空并释放 claim；11:37:39 调度器回查确认本任务无活跃分配且 GPU 0–3 进程均为空。原定 17:00 重跑同项的 cron 条目已移除，未使用预约 `r_9596612361774074afa17e89d4d4dc89` 已取消。

本次确认了四 rank 的**算子级**当前参数/函数覆盖，并未生成完整 batch 2 native 图。`target_rank_archive_read=false` 是 probe 的调用路径声明，未做系统调用级文件读取追踪；`full_model_graph_built=false`、`model_output_validated=false` 由 runner 明确记录。下一步补 batch 2 的 shape 专属 attention、64 个 direct-copy、tail、通信 ABI 和 output/event 后，才能构建完整图并验模型输出。

## 假设与边界

固定 Qwen3-32B BF16、TP4、SGLang commit `b8eab207d843333be3a5a6739678dd59fe47e89a`、已核定 Foundry binary、batch 2 的代表图与无地址调用配方。唯一主要变量是将 Graph 63 已用的当前算子 lowering 应用于 batch 2（index 62）。四个 rank 各从自己的当前权重、当前图 VMM 与函数注册生成 769 个算子节点参数和函数；完整模型 capture 调用计数须为零。

通过标准：四 rank 均报告 `current_nodes=769`、`native_functions=769`、`full_model_capture_calls=0`；保留各 rank 原始输出、服务器日志、来源哈希及调度器释放回执。任何一个 rank 的调用归属、ABI、当前地址或函数不符即判失败，不把部分覆盖称作全图构建。`full_model_graph_built=false` 与 `model_output_validated=false` 必须保留在摘要中。服务器单调时钟的启动时间只作诊断，不与其他路径比较吞吐或冷启动。

## 身份与资源

- 服务器：`h20`，工作区 `/home/kanascale/Ember`，独立目录 `experiments/runs/graph62-current-operator-20261201-2044`。
- SGLang `model_runner.py` SHA256 `bcfa5d068eca382c512b5509c5d80aa812029e4814f4675005f4abfe07f1c449`；decode runner SHA256 `627829047fb62295235ca643d95bd11d72b39544e8740b566eab7368aee4b683`。
- Foundry `ops.so` SHA256 `f0f25954c50ad3588d2f765b80c815a50739df3734fedaa6dea0e95ebae2760f`；batch 2 代表图 SHA256 `4b9ada287475f0e3d7ff0963a2443615c2989f4d5abb1f2a64f3fb8e60985e0c`。
- 算子调用配方 SHA256 `fda8207610110a3b149bbaa87efcd2e08da61b2461837baf75457be232987083`；补充语义配方 SHA256 `a48a13d755a05813c3727df0de097d11ea46de76746c059c2f5fded6cc8aa4f8`；共享 VMM 布局 SHA256 `4643f5709237d30503fbe951173d5c3f51aefcbee9cfde3ef85a1432ac0170b9`。
- 隔离 runner SHA256 `4e0366a70d935aaf1e45a025381ecdf94552f97dbc25391e066b2a9d762b62b8`；启动脚本 SHA256 `dbd5edfa92fbe6f37177fff02c8ade6034a56228bb9601885d984682d4b9fca6`，本地副本在 `experiments/results/h20-2026-12-02-graph62-current-operator/launch.sh`。
- 预约 `r_9596612361774074afa17e89d4d4dc89`，物理 GPU 4–7，北京时间 2026-12-02 17:00–18:00。启动时再次核实预约处于当前窗口，且 GPU 监控新鲜并无进程。

## 执行与停止

原计划使用服务器 `cron` 在 17:00 运行一次性 `launch.sh`，但 11:35 已用当前空闲的 GPU 0–3 完成同一 probe，故移除 cron 条目并取消 17:00 预约。脚本与原计划保留作历史记录，**不再等待或执行该预约**。实际 claim 运行的 runner 最长等待服务健康 420 秒；若输出目录已存在、来源哈希变化、端口占用、调度器授权不成立或剩余预约不足，停止且不启动模型。运行结束停本任务服务、等待 GPU 清空并释放 claim。

通过后下一步才补 batch 2 的 attention、tail、output 与完整 native 图，用受控模型输出验收；本次算子级结果不能替代该门槛。
