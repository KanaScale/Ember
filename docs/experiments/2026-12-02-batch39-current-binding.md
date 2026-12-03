# Batch 39 当前参数与 pull 通信绑定

日期：2026-12-02。阶段：四 rank 当前算子/plan 已通过，pull 当前注册与参数待 GPU 验收。

16:06 成功回执（本地材料，未纳入 Git：`experiments/results/h20-2026-12-02-graph25-current-operator/run-20261202-1606-operator-plan/summary.json`）：GPU 0–3 claim `c_d2d623c3c3e0460ab0c392894e0ae315`，四 rank 各 705 个当前参数/函数、shape39 单 wrapper plan `[78,39,1136,16,0,320,640,1152,960,1120,0,1277952,1312,1,1]`，完整模型 capture 0。43.179 秒仅为诊断启动。作业已清理、claim 已释放。

## 当前 pull 注册实验

新增变量为 129 个当前 rank 的 pull 调用：代表调用归属与输入/输出相等的观测生成 129 个无地址 VMM offset；当前 rank 借用对应 activation，在局部通信 capture 中取得当前 kernel/104B 参数，退出 capture 后由 Framework 现有 `_register_graph_inputs` 执行当前 VMM peer 映射。只捕获通信调用序列，不捕获完整模型。Runtime 注册并持有当前 capture、communicator、workspace 和 peer table；每个包核对本 rank output、rank、nvec 和当前 table row。通过标准为四 rank 各 129 当前函数/参数、129 已完成注册行、local row 与当前 input 地址一致，完整模型 capture 0。此实验尚不 replay 全模型，不算输出或性能验收。沿用同版本和清理/超时标准。

## 首个实验

固定 Qwen3-32B BF16 TP4、SGLang `b8eab207d843333be3a5a6739678dd59fe47e89a`、原合格 Foundry `f0f25954c50ad3588d2f765b80c815a50739df3734fedaa6dea0e95ebae2760f`。Graph 25 / batch 39 共有 1,095 节点，结构 SHA256 `f2a7e74a61b1dd61c612b1c0ec046f54e18da78726784eae781def65cf15dbc2`；705 节点由当前算子调用生成，其余 390 节点来源已对应，其中 129 个为 104B two-shot pull。代表源在 `h20-2026-12-01-all-graph-call-trace-complete`，未读取目标 rank 归档。

假设：在现有静态 Framework owner 下，可直接按 batch 39 配方生成四 rank 当前 705 个算子参数/函数及 shape39 FlashInfer plan，不触发完整模型 capture。主要变量是 batch 39 的当前调用形状；本次只验算子和 plan，不能据此声称完整图或模型输出。通过标准为四 rank 节点/函数数 705、结构一致、单 wrapper 15-word 当前 plan、完整 decode capture 计数 0。计时为服务器单调时钟诊断启动，无性能对照。420 秒就绪边界，任何节点 ABI、几何或 plan 不符则保存首个错误，按新证据处理；无新证据不重复运行。成功后继续实际 pull peer 输入注册、当前参数及全图绑定。

实验前查询并成功取得四卡分配；完成/失败清理本任务进程并释放本次分配，保留用户原有后续预约。

## 当前 pull 注册结果及全图实验

`run-20261202-1609-pull` 四 rank 均取得 129 个当前 pull 函数/104B 参数和 129 行 peer 输入注册，本 rank 行地址与当前 activation 一致；完整模型 capture 计数为 0。claim 已释放。该结果尚未执行模型图。

下一次实验假设：共享 Graph25 结构与当前 705 算子、129 norm、128 attention/merge、3 tail、129 pull 足以生成四 rank 全模型图，受控 batch39 logits 与 eager 一致。唯一主要变量是启用全图构建/replay；沿用同 SGLang b8eab207、Foundry f0f25954 合格二进制与同一代表模板。attention 384B 参数由当前 wrapper.run 局部 lowering 生成，未用旧归档参数包。输入 token1、position0、seq_len1；输出先填 NaN，要求全有限且 allclose(atol=.05,rtol=.005)，完整模型 capture=0。420s 启动超时、异常或输出不符立即停止并清理。计时由服务器 monotonic 记录，仅诊断，不作性能结论；所有源码/资产哈希随运行 summary 保存。

## 全图结果（16:21 北京时间）

首轮 `run-20261202-1617-full` 在 Runtime 旧 pull 禁用门禁停止，未执行图。新增 `CurrentRegisteredPullNode` 将当前注册 owner、template、104B 参数绑定；保留普通未注册 pull 的拒绝路径。14 项 section CPU 测试通过。

`run-20261202-1619-full` **四 rank 全图通过**：每 rank 1,095 节点、1,094 当前函数，NaN 哨兵被覆盖，输出 `[39,151936]` 与同 rank eager 逐元素相等（最大/平均绝对误差均 0），完整模型 capture 计数 0。129 个 pull 注册由当前 Framework 生成。73.118s 为诊断启动墙钟，未做同边界性能比较，不算收益。两轮 claim 均释放。原始 summary、rank 回执及日志在 `experiments/results/h20-2026-12-02-graph25-current-full/`。当前仅受控单次输出，尚无 batch64、多图同时持有、正常服务或全64图收益结论。
