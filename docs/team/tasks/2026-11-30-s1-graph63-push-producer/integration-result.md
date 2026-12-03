# graph 63 push 参数与 output spec：主 Agent 验收

- 日期：2026-11-30；接受受限 CPU 接线，不宣称可执行 graph 63。[Integration 报告](foundry-integration-report.md)、[Runtime 报告](runtime-report.md)、[独立审查](reviewer-report.md)。
- 已实现：`PushGroupReady.current_scope/current_packed` 在 building/Ready 阶段每次重查四 rank、129 配方、当前 pack/owner/workspace/epoch 与 graph receipt，错误整组 abort。`CurrentPushNode` 在 `CurrentV2SingleGraph` 里必须与独立 node↔call spec、scope、固定 `PUSH_SYMBOL`/80B ABI/结构 SHA 一致，然后只从 gate 取当次 bytes 写入 v2 per-param section；普通 kernel 使用 push 符号或任意 peer 字段拒绝。`required_output_view` 独立必填并与 CurrentOutput 全字段及 live catalog 对齐。
- 审查修复：Reviewer 用 generic kernel + push symbol 复现绕 gate，现由 Runtime 拒绝；Reviewer 和主 Agent 分别运行 `python -m unittest tests.test_current_v2_sections tests.test_push_group_ready tests.test_collective_binding -q`，39 项通过。
- 限制：真实 graph 63 的 129 个节点到当前 call 语义映射未生产；若调用方把 output.view 自身再作为 required spec，会形成同源自证，真实接线必须取 Framework `Graph63FrameworkResources.output_view(scope)`。其余 966 节点、真实 peer workspace 观测、attention/activation/VMM/generator、native module/graph 及受控输出仍缺。CPU fake 回执和 `cuda` 标签不能证明设备 Ready。
- 成本线索：主 Agent 在本地 Windows fake fixture 对 rank0 129 次 `current_packed` 单次 `perf_counter` 测得 2413.48 ms；每次完整 4×129 重查，真实 tensor catalog 可能更贵。这不是 h20 同机或模型计时。保留 guard，待真实 owner pin/epoch 可阻止换代后设计批量检验，并在 GPU 模型路径量测并行墙钟。
- 下一步：正常 startup 的静态资源实验入口与 GPU smoke；当前语义 lowering、真实 owner pin/native strict entry 仍必须单独完成。没有 GPU 预约/作业，保留 dirty/untracked，不提交/发布。
