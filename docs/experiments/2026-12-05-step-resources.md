# 累积资源优化：每步 staging 与权重加载缓冲

状态：已实现，累计76项CPU检查通过；没有GPU作业。

12月6日更新：[累计GPU验收](2026-12-06-cumulative-schema-gpu.md)的激活/step路径已通过正确性与SAVE/LOAD；每卡显存增加18 MiB，吞吐+0.282%，启动慢0.288s，无新增收益。权重host回收路径仍待GPU验收。

计划：在已有 workspace/自动KV/激活arena 上叠加每步资源复用。假设固定 host/device 输入包、CPU attention 元数据可减少每步小张量分配；权重 staging 在加载完成后归还可减少驻留 pinned host 内存。复用已有 planner/binder/graph lease，不另建引擎或优化分支。

- decode bucket 共用固定字段布局，decode/prefill 包按生命周期共槽；单次批量上传，pinned host 只在前次 H2D 完成后改写。GPU 依赖由原 worker stream 保证。
- CPU 页表元数据固定容量；原 `plan(non_blocking=False)` 边界保留，后端 int workspace 与计划状态继续独占。
- 权重双缓冲声明为启动期资源，原 producer/H2D event 顺序保留；consume/cancel/error 后销毁引用、归还槽位。
- CPU 验证：变化 bucket/混合 prefill 的输入与 KV 对照、失活行清理、跨 phase H2D 生命周期、地址/归档/去重账目、权重正常/失败/取消释放；累计回归激活arena。
- 有 GPU 后统一测累计版本：Qwen3-32B TP4，固定 KV/负载/Runtime，每组一次；先 logits、KV、污染、SAVE/LOAD，再记录显存、吞吐及启动。输入 staging 新布局与其 GPU 行为作为新增变量，保留已有优化。

## 结果与入口

- `StepResources` 将 decode/prefill 的 token、position、write slot、context length/slots、sample row、past slots 编成固定包；共享一个host槽位和一个device槽位。CPU int32页表使用第三个槽位。decode所有bucket字段基址相同，初始化时即满足warmup输入；每步清理失活行后一次上传。
- `DecodeExecutionPlan` / `PrefillExecutionPlan` 同时消费该资源对象，沿用已有stream与同步边界；跨bucket、跨phase共用一个H2D event，保护pinned源缓冲。新固定布局、字段大小及完整plan进入现有execution contract，GPU地址与graph pin复用原检查。
- 原 `TPConfig.activation_arena=True` 现在累积开启激活arena与step资源，无新增策略开关。baseline设置不改；候选新布局要求新SAVE。GPU污染诊断同时覆盖float workspace、激活、step输入及CPU元数据。
- `WeightPipeline` 的两个host槽位接入schema，保留producer/consumer与原拷贝event；正常、错误、取消后先等待DMA和生产线程，再清队列、关闭shard迭代器并释放自有storage引用。默认两槽合计128 MiB；metrics记录合同、峰值声明及关闭后live bytes=0。
- 固定B64/context64/page16、token budget192的输入存储：原7个decode bucket的device输入合计69,088 B，新共享device包34,816 B（33.47 KiB差额），同一槽位供prefill使用；host包34,816 B，CPU metadata1,800 B。数字来自显式分配布局，不包含后端私有元数据。
- 76/76 CPU：累计激活planner、真实CPU TP2、模型输出/KV、chunk与batched prefill；新增变化bucket、跨phase复用、失活行与污染、固定地址、H2D先完成再改写、metadata无临时`torch.tensor`、合同与graph lease；权重正常/取消/异常释放。当前生产源码与被测快照逐文件核对。
- 原始证据：本地 `experiments/runs/step-resources-20261205/`，h20同名 `cpu-final/`，测试设置 `CUDA_VISIBLE_DEVICES=''`。最终源码包SHA256 `d1e39e66f8d4428684d914f058375532b51ce63f109e8cde4f89905af23c69cf`；服务器主工作区未覆盖。

限制：CPU结果不赋予CUDA/SAVE/LOAD资格；张量分配减少与主机引用释放不等同于设备显存或RSS实测下降，pinned分配器可能缓存已归还内存。固定包整包上传可能增加小batch、长上下文的传输字节数，统一GPU测量须同时检查这项成本。资源复用依赖同一worker stream串行执行，不共享后端隐式计划状态，也不把staging账面节省投入KV。统一累计版本对原合格版本的对比包含激活与staging两项新增机制；若进一步隔离staging，使用上一轮冻结的activation候选保持其开启，不拼接历史最优结果。
