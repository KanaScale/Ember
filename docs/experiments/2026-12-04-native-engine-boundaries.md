# 原生引擎三项基础边界

## 有界计划与可证伪假设

本次变量是 Framework 的初始化合同、执行资源分层和动态调度；不修改数学 kernel、通信算法、Foundry Runtime，也不新增实验策略开关。不是单项性能因果实验，不据此归因启动加速。

1. InitContract 由后端声明资源依赖、策略和 revision。绑定当前进程的 prepare/reset，Runtime 仍记录/重放真实分配事件。LOAD 拒绝不匹配合同，不回退 capture。
2. ModelAdapter 负责模型结构/TP 权重分片；Decode/PrefillExecutionPlan 负责输入、attention workspace 和 forward；GraphManager 负责 capture、archive、restore、replay 及输出生命周期。
3. 固定物理 KV，按需增长逻辑页。token 预算内优先 decode，再轮转多个 prefill chunk。容量不足时回收未选中请求的 KV，保留生成序列并重算历史；已派发计划的页不会被回收。

正确性假设：同一输入/采样策略下，新增动态页分配和重算不改变 token 序列；SAVE/LOAD 完整 logits 与合格参考一致，LOAD capture=0、decode warmup=0；页容量受控且有限请求最终排空。

验证：先 CPU slot-sensitive oracle（960 个随机请求，含生成后重算、页复用、token 预算），再 h20 Qwen3-32B BF16 TP4 新 SAVE/LOAD 七 bucket；另做显存压力下多请求对逐请求参考的验收。固定性能配置仍为输入25、输出32、并发1、一轮，所有计时在服务器单调时钟采集。失败即停止性能结论，保存证据。

运行身份：沿用合格 runtime-v4，源码单独冻结在现有 `/home/kanascale/Ember/experiments/runs/engine-boundaries-20261204` 下，不覆盖服务器其他改动；新合同 `backend-init-plan-v2` 需要新 SAVE。实际哈希与结果在验收后补充。

范围：本次不实现 prefix cache/COW、批量融合 prefill kernel、异步跨迭代执行、第二个真实模型；多个 chunk 共享调度预算但在 GPU 上仍顺序执行。

## 实现与验收结果

已实现且固定模型验收通过，不新增实验开关。入口：`ember/init_contract.py`、`execution_backend.py`、`model_adapter.py`、`execution_plan.py`、`graph_manager.py`、`scheduler.py`、`kv_cache.py`。原有提前 module/exec 预热、双缓冲权重生产、逐图交接、全组 Ready 保持；LOAD 仍不执行 decode warmup、不 capture。

- 最终服务器 CPU 60 项：59 通过，1 项 Node.js 缺失跳过。含 960 个随机请求的 slot-sensitive KV oracle、第二套后端合同 record/replay、错误合同拒绝、初始化顺序/失败清理、TP 分片及请求排空。
- Qwen3-32B BF16 TP4 新 SAVE/LOAD、七 bucket：完整 logits 与历史合格参考一致；teacher/chunk/split 及反复图切换一致，32 个生成 token 精确一致。四 rank LOAD capture=0、decode warmup forward=0。
- 同一新归档的额外 LOAD：16 并发、每请求25输入/32输出；实际发生 **9 次 KV 回收重算**，16 条完整序列全部等于本轮串行参考。回收后的请求及4并发 EOS 停止通过，31 个可用页全部归还。真实 GPU 压力用例采用同一 prompt；不同随机历史的覆盖来自 CPU oracle，不能宣称已覆盖所有模型/数值路径。

固定 C1 性能仅测一轮，服务器 localhost SSE + `perf_counter`；启动边界为 Popen→health Ready：

| 指标 | 本轮 LOAD |
|---|---:|
| 启动 | 18.119753 s |
| 输出吞吐 | 125.344 token/s |
| TTFT | 33.308 ms |
| TPOT | 7.159 ms |
| rank 0/1/2/3 native 构图 | 40.025 / 40.612 / 82.881 / 52.607 ms |
| rank 0/1/2/3 restore window | 41.654 / 40.975 / 84.532 / 54.312 ms |

没有同期旧版 A/B，不将波动归因于架构拆分，不宣称新增性能收益。该结果证明本次基础边界变更在受控配置下保留原生恢复与模型正确性。

## 身份与证据

- 服务器 git 基础：`5d244af84a7161af69cad218601badfcf7c2cc32`，工作区已有 dirty；运行的是实验目录下冻结的353文件快照，不以此 commit 冒充全部源码身份。本地源码/测试与运行快照逐文件 SHA 核对一致，文档结果在实验后更新。
- Runtime 沿用 `restore-native-pipeline-20261204/runtime-v4`，没有重新编译或升级。`libcuda_hook.so` SHA256=`e011175215eac81c15029dd6a6d4dbc8b613887adb2263494931b0784ee16adc`；`libfoundry_ops.so` SHA256=`61afdcf610d3ef3d44835b78c794736e8e58d5e372977f02918010a5be9a72e2`。
- 本地证据：[evidence](../../experiments/results/h20-2026-12-04-engine-boundaries/evidence/)，44 个文件 SHA 已核验。包括 CPU 日志、源码 manifest、初始化/图归档 metadata、server/worker 日志、性能 summary、dynamic summary、scheduler 分配与释放记录。完整新归档留在服务器本轮 `job/results/archive`。
- GPU 4–7 claim=`c_fdc67b5a5d014a58a049055b2c2c81e9`，原有效窗口北京时间12月4日23:49:42–12月5日00:00。作业23:49:54–23:51:09，74.813秒，exit=0。任务与GPU进程均清空，23:51:09释放本任务 claim，reserve 未修改。

后续扩展应通过新的后端资源合同和模型适配器进入同一生命周期；先增加真实第二模型/后端验收，再声称模型通用性。动态调度的下一步是 prefix 页共享/COW 或真正 batched prefill，其收益需各自单变量实验；本次没有把这些未实现能力藏在可选开关中。
