# Batch 8 当前算子和 FlashInfer plan 实验

日期：2026-12-02。最新阶段：四 rank batch 8 native 图与受控模型输出已通过。

## 16:02 输出验收通过

成功回执（本地材料，未纳入 Git：`experiments/results/h20-2026-12-02-graph56-current-full/run-20261202-1600-current-memset/summary.json`）：GPU 0–3，Qwen3-32B BF16 TP4，四 rank 各自构建 1,223 节点、1,158 当前 kernel 函数；64 个 memset 使用各自当前 cuBLAS counter。replay 完整覆盖 NaN logits 哨兵，`[8,151936]` 与本 rank eager 逐元素一致，最大/平均绝对误差均为 0，完整 decode capture 调用 0。HTTP health 曾短暂 503，随后正常就绪；runner 自行完成并释放新预约，未手动杀死（后续 cleanup 请求到达时进程已退出）。155.134 秒包含诊断及服务就绪等待，非性能对照；未验正常 serving 请求或多输入。取回的 summary/四 rank 回执/当前 memset 和完整日志为本次证据，用户未来预约保留。

## 16:00 当前计数器地址复验计划

用户恢复实验后，15:58 当前卡空闲但至整点不足启动与清理时间；GPU 4–6 的 16–17 点已有其他用户预约，故成功预约 GPU 0–3，`r_ba24593f0244469894a4797d7e1e4cb4`，北京时间 16:00–17:00。本次假设：把 64 个 memset 改为当前 cuBLAS counter 后，native replay 能完成且四 rank `[8,151936]` logits 与 eager 对照通过。沿用 `804bff74…9a2f8` native 二进制、原 TP4 模型和 plan，主要代码变量为当前 memset 绑定；物理卡组同时变化，故只作正确性验收，不据此单独归因性能。部署四个关键文件 SHA 已与本地核对一致。420 秒启动边界，保留阶段日志/90 秒堆栈，结束或失败清理任务进程和本次新预约；用户原有 17 点之后预约保留。

15:29:46 收尾：所有本任务进程及四次 claim 已清理。调度器全部 GPU 可申请列表为空，新 claim 被其他用户分配阻止，未运行地址修正版本；未来预约保留。原始日志、summary 和当前 memset 参数见 全图实验目录（本地材料，未纳入 Git：`experiments/results/h20-2026-12-02-graph56-current-full`）。`1519-full` 420 秒超时；`1526-diagnostic` 四 rank 都打印 native build complete / native replay begin，90 秒堆栈停在 replay 后 `torch.cuda.synchronize()`，取得定位信息后主动 SIGTERM runner 触发清理。此结果证实旧绑定的 counter 地址错误，但该错误是否完全解释挂起仍须修正版本的 GPU 对照。下一运行入口保持 batch 8，使用 `graph56-memset-native-20261202/overlay`，仅改变为当前局部 capture 的 memset 地址。

## 15 时恢复：native memset 支持

`run-20261202-1519-full` 在 420 秒内未就绪，清理后增加阶段日志、90 秒 faulthandler 和当前 memset 参数记录。`run-20261202-1526-diagnostic` 已证明四 rank native build 完成，停在 replay 后的 `torch.cuda.synchronize()`。发现当前 cuBLAS split-K counter 地址（rank 0 示例 `140262894469120`）不是旧代表 VMM 基址加 `61968744448`；旧 offset provider 清错了地址。现在改用本 rank 局部算子调用的 memset 参数，并持有该 capture、Framework cuBLAS workspace 生命周期；代表源只校对节点与几何。新增不同地址的 CPU 回归测试，相关 17 项通过。下一实验只切换该当前 memset 绑定，继续验完整 replay/eager logits，失败时保留堆栈并停止无新信息重试。

`run-20261202-1512-full` 完成全图 sections 后，因旧检查把 64 个 memset 计入 kernel 函数数而失败；已改成按 kernel 节点类型计数。`run-20261202-1514-full` 随后在 native host preflight 被 `unsupported v2 node kind` 拒绝，未执行完整图。两次 claim 均已由 runner 清理释放。

新增 C++ memset 参数检查，包含元素宽度、目标地址、pitch/span 和溢出约束，12 项 host preflight CPU 测试通过。用原有对象重链接先精确复现合格 `f0f25954…2760f` 二进制，再仅替换 preflight 对象生成 `804bff74b7f66c7f650fbea24009864744c62f0f6aebeb3563e39b0b5e69a2f8`。源 SHA256 `adabc028a81b08117c83a976dbd9ba4efb6676d2107031ef3b37e5efe5be884b`，构建来源在隔离目录 `graph56-memset-native-20261202/build-receipt.json`。后续运行的唯一新增变量为该 memset native 支持；沿用上述全图/输出验收和清理标准，尚不作性能比较。

## 14:12 结果

首次 claim `c_f465ca3705894ca4ba0f7bd0013cd1e0` 的日志（本地材料，未纳入 Git：`experiments/results/h20-2026-12-02-graph56-current-operator/run-20261202-1410`）在局部算子归类处失败：64 个 memset 属于 `aten.mm` 内部的 split-K 节点，原候选误把它们当成 `copy_`。按代表图的每次调用节点序列 CPU 核对，833 个节点实际为 769 kernel + 64 memset；保持同次局部调用顺序，只把 memset 从当前函数注册中分离。

修正后 claim `c_c4c329c58cb24396b279bdda3c633e20` 的成功摘要（本地材料，未纳入 Git：`experiments/results/h20-2026-12-02-graph56-current-operator/run-20261202-1412/summary.json`）和四 rank 日志已取回：各 rank 注册 769 个当前 kernel 参数/函数，shape8 单 wrapper 的 plan 均为 `78,8,1008,16,0,320,640,1024,960,996,0,1277952,1072,1,1`，完整模型 capture 调用 0，结构哈希符合代表 Graph 56。诊断启动墙钟 41.023 秒，无同边界性能对照。两次作业均已停止、四卡清空并释放 claim；本结果**尚未**把 64 个 memset、attention、tail、push 和 output 接成完整 native 图，也没有模型输出。

## Graph 56 全图实验计划

14:18 北京时间，候选代码已接入形状 8 的 attention 384B host packer（隔离二进制 SHA256 `0850003bc0e963fa95ca051c347948f4cd3f96c2cdaf714d8f09ea404f1bc74b`）、代表偏移、129 个 norm、128 个 attention/merge、3 个 tail、129 个 push、64 个 `prepare_graph8_memsets()` 当前节点、output/event 和 native build/replay/eager 对照入口。`attention-offsets-56.json` / `norm-offsets-56.json` / `tail-offsets-56.json` 的 SHA256 分别为 `aba19153b4800f2ed4b0dc0affdd90624938663a9594167159bba627cda088a0`、`f86c67b0a91b63e3f602b4359075dcf0d18597c66f6a76bebdce6271faef6844`、`9e47bccd0fb6185a1d612495ddfefbfd5bdb9abcb58d4923e2066991d2c90eb5`。本地语法检查、64 层 offset 读取与服务器合格环境 CPU 导入通过；19 项相关 `unittest`（memset、v2 sections、算子 lowering、attention packet）通过。**全图候选尚未运行 GPU，不能算实现通过或模型正确**。部署目录 `/home/kanascale/Ember/experiments/runs/graph56-shape8-plan-20261202`，已保留前两次算子/plan 回执。14:21 复查调度器，GPU 0–7 均有其他作业进程；本任务无活跃 claim，用户 17:00–20:00 与次日的预约保留。按用户“没有可用 GPU 再停”指令暂停实验。

固定上述版本、TP4、代表 Graph 56 结构、已通过的 769 当前 kernel 与 shape8 plan。新增变量是将当前 rank 的 64 个 split-K memset、129 个 norm、128 个 attention/merge、3 个 tail、129 个 81,920B push、一个当前事件和 `[8,151936]` output 合成为 1,223 节点 native 图。代表图仅供节点归属与地址偏移，目标 rank 的函数、attention plan/KV、通信和资源地址来自本进程；参数包 host 生成器用合格 FlashInfer 0.7.4 头文件编译。全图之前先核当前 rank 64 个 384B attention 参数包与局部调用的语义字段，允许固定 C++ padding，禁止忽略有效字段差异。

通过标准：四 rank 各建 1,223 节点、1,158 kernel 的 native 图，NaN logits 哨兵 replay 后全 finite，`[8,151936]` 与同 rank 当前 eager 全模型 `allclose(atol=0.05,rtol=0.005)`，完整 decode capture 调用 0；保存 max/mean error 和所有 source/hash。若运行失败按首个字段定位，不从代表归档填旧参数。服务器单调时钟记录启动诊断，不与不同边界基线比较。实验前查询并成功领取 GPU claim，失败或完成后停止本任务进程、确认四卡空闲并释放本次 claim；用户预约不动。

固定 Qwen3-32B BF16 TP4、SGLang `b8eab207d843333be3a5a6739678dd59fe47e89a`、Foundry v2 `ops.so` SHA256 `f0f25954c50ad3588d2f765b80c815a50739df3734fedaa6dea0e95ebae2760f`、代表 Graph 56 结构及共享 VMM 布局。相对已通过的 Graph 62，唯一主要变量是形状切到 batch 8；代表图有 1,223 节点，其中 769 个调用生成的 kernel 和 64 个独立 memset。此次只验证四 rank 的 769 个当前 kernel 参数/函数及显式 shape8 FlashInfer plan，memset 仍按已保存的 CPU offset 契约，不生产全图。

正确性标准：四 rank 各有 769 当前 kernel 参数和函数，结构 SHA256 `e99807d0f6281bc01338f292f2035a3f5c04d11664b9a652cd63a90239850176`，shape8 单 wrapper/15-word plan，完整模型 decode capture 调用 0。任一 call ABI、几何、owner、plan 不符即记录节点和日志并停止此项，不复制代表参数。服务器同机单调时钟仅记录诊断启动，不能当性能对照。实验前须成功取得 scheduler GPU 4–7 claim；结束、失败或超时均停止本任务进程、确认 GPU 空闲并释放本次 claim，用户未来预约保留。结果通过后再接 64 个当前 memset、attention 参数包和完整图输出。
