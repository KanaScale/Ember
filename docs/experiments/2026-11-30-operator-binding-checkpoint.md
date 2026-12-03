# 算子调用级资源绑定：暂停接续记录

更新时间：2026-11-30 00:35，北京时间。用户要求暂停，等待下一次明确继续；不自动启动实验。

## 已验证进展

- 分支仍为 `feature/cross-rank-graph-template`。本轮改动保留在工作区，尚未提交；不要加入私有的 `docs/reports/`。
- 从真实 Qwen3-32B BF16 TP4 的 ATen / SGLang 调用接口导出资源描述，覆盖 GEMM、clone 拷贝、QK norm、RoPE、KV 写入和激活函数六类算子。
- 以 rank 0 的调用描述为公共配方。四个 rank 的配方与节点对应关系一致；当前 rank 按命名权重和固定 VMM arena 偏移解析资源，检查 owner、generation、dtype、strided extent 和实际映射范围。
- 候选归档在启动前清空上述算子的旧 kernel 参数。LOAD 通过库调用生成新参数，直接替换 `.erb` 的参数区，不展开完整旧 `.cugraph`。
- 新 Runtime 的 `.ert` 格式 2 支持显式 rank-local memset 字段。原因是 batch 8 的 cuBLAS 工作区地址在重新生成时会变化，不能留在只读公共节点表中。仅按需复制节点表，未重建完整归档；Python / C++ 解析一致、重复节点拒绝的 CPU 检查已通过。
- 六类算子、全部 64 种形状的独立 LOAD 已通过：每 rank 重建 47,168 个节点；308 个请求、18,100 个输出 token、26 个 EOS 完成，完整输出及实际执行形状与既有合格参考一致。
- **尚未消除非代表 rank 对完整 capture 产物的全部依赖。** 未覆盖算子的参数、部分 rank 专属内核和辅助元数据仍来自原归档，不得称为整模型免 capture。

## 成本与未验证改动

已验收版本每 rank 的六类算子绑定耗时：15.104、15.213、15.294、15.212 秒。当前没有净启动或吞吐收益证据，不将该时间与四 rank 工作量相加，也不以 Foundry SAVE / LOAD 的固有差额作为 Ember 新收益。

发现绑定器在每次调用前后遍历整个增长中的 CUDA Graph。工作区已改为：捕获结束后一次获取节点和依赖，要求唯一拓扑顺序，再按配方节点数分组，并继续验证每个节点的函数名、geometry、cluster 和参数格式。存在分支导致顺序不唯一时明确拒绝，不能按未保证的枚举顺序猜测。

这个一次遍历版本已完成 CPU 编译，**尚未运行 GPU 验收或计时**。用户叫停前的预约连接失败，随后确认未生成新预约。当前代码与已验收的 15 秒版本不同，后续必须区分版本，不得把旧结果归给新代码。

## 下一步顺序

1. 用户恢复后，先按 GPU scheduler 查询和预约，再验证一次遍历版本；所有计时继续在 h20 同机完成。
2. 若完整输出通过，再比较绑定阶段与端到端成本；不对不正确版本做性能扫描。
3. 未覆盖部分包括 RMSNorm / fused-add RMSNorm、FlashInfer attention / merge、AllReduce、embedding、all-gather、softcap 及事件元数据。
4. 已核实 `flashinfer.norm._rmsnorm_impl(out,input,weight,eps,enable_pdl)` 和 `fused_add_rmsnorm(input,residual,weight,...)` 有显式输出/就地参数，可沿同一调用资源接口扩展。当前尚未实现其追踪与绑定。
5. FlashInfer decode 的 `_cached_module.paged_run(*run_args)` 提供 workspace、plan info、Q/K/V、输出和元数据张量等参数，是注意力参数的候选来源；尚未实现，须验证资源生命周期和计划约束，不能直接假定旧 plan info 普遍可迁移。
6. 源码/归档审计显示 embedding 与 all-gather 在四个 rank 使用四种不同编译二进制，其余抽查的未覆盖内核二进制相同。不能简单复制 rank 0 的 kernel identity。考虑让 Runtime 接收当前进程编译出的函数资源，但这仍只是待实现设计，不是已交付能力。
7. AllReduce 已有明确 push/pull ABI 和当前 communicator 资源接口，后续可从代表配方的输入/输出/表行与当前 rank 的 workspace 构建参数；目前仍沿用已合格的捕获后注册恢复路径。
8. 最终门槛保持：至少一个非代表 rank 无完整模型 capture、也不读取其完整节点归档，生成完整绑定并通过实际模型验证；再评价并行墙钟收益。不要仅扩大局部参数覆盖后宣称完成。

## 本地证据与主要入口

- 完整验收结果仍在服务器 `experiments/runs/tp4-operator-lower-2026-11-30b/summary.json`，内含运行时实现 SHA256、四 rank 绑定统计与完整正确性记录。已通过远程读取确认 `all_passed=true`。
- 停止时 SCP 连接连续被远端关闭，结果文件未成功取回；下次恢复后先取回 summary、claim-release 和 Runtime 的 operator-provenance.json。未为了下载继续占用 GPU 或启动实验。本记录中的数字来自已成功读取的服务器结果。
- 语义数据与绑定：`ember/gemm_calls.py`、`ember/gemm_binding.py`。
- SAVE 追踪：`experiments/trace_model_gemm_calls.py`、`run_gemm_call_export.py`。
- 候选构建 / LOAD：`prepare_gemm_binding_model.py`、`bind_model_gemm_calls.py`、`run_gemm_binding_model.py`。
- CPU 适配器：`gemm_resource_view.cpp`、`build_gemm_resource_view.py`。
- Runtime 构建与检查：`build_operator_runtime.py`、`direct_template_reader.inc`、`operator_binding_cpu_check.cpp`。
- 最近相关 CPU 单测 16 项通过；后续一次遍历改动为 C++ / GPU 路径，尚需模型验收。

## 服务器接续位置

服务器仓库 `/home/kanascale/Ember`；Python `/home/kanascale/ember-baselines/envs/sglang-foundry-push-probe/bin/python`。

已验收的完整六类调用导出：

`experiments/runs/tp4-operator-calls-2026-11-30c/save/archive`

已验收 LOAD 与结果：

`experiments/runs/tp4-operator-lower-2026-11-30b`，对应候选 `tp4-operator-binding-2026-11-30c` 和 overlay `sglang-operator-binding-20261130c`。

为一次遍历版本预备、尚未运行的候选：

`experiments/runs/tp4-operator-binding-2026-11-30d`；overlay `/home/kanascale/ember-baselines/overlays/sglang-operator-binding-20261130d`。

新版 Runtime：

`/home/kanascale/ember-baselines/builds/foundry-operator-runtime-20261130b`，ops SHA256 `49df293aad18ba68e16fc9094babf0e8b221e8e38b76f43d8d335cdda0443310`。

已验收适配器：`/home/kanascale/ember-baselines/builds/gemm-resource-view-20261130-copy`。

一次遍历适配器：`/home/kanascale/ember-baselines/builds/gemm-resource-view-20261130-linear`。下次运行 `run_gemm_binding_model` 时必须显式传入 `--adapter` 选择该目录，并使用新的结果目录。

原直接加载基线 `/home/kanascale/ember-baselines/overlays/sglang-direct-template` 和 `experiments/runs/tp4-direct-template-2026-11-29a` 保持不变。不要 reset/pull 覆盖服务器此次同步的工作文件。

中间失败保留：首次 graph 句柄读取时机；extra-buffer 参数索引解释；汇总脚本错误假定 batch 1 / 39 节点数相同（模型实际通过，另存 post-run validated summary）；全形状暴露 cuBLAS memset；动态 memset 目标不等导致拒绝。上述问题均已有明确原因，不应在下次重复试探。

## 停止状态

2026-11-30 00:34:59 北京时间调度器确认：GPU 0–3 无进程，所有本次预约均已释放，无待运行 GPU 作业。最近完成的预约 `c_ee4ef9f273334555bf2a77a92b183d1f` 实际使用 00:26:45–00:28:08（原截止 01:00），已提前释放。之后未成功获得新预约。

此次只保存工作和证据，不合并 main，不自动安排明天的任务。
