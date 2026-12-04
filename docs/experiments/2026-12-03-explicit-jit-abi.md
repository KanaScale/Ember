# SGLang JIT 显式 ABI 与资源槽：全图验收和 LOAD 对照

日期：2026-12-03，北京时间。实验目录：服务器 `/home/kanascale/Ember/experiments/runs/explicit-jit-abi-20261203`；本地最终证据 `experiments/results/h20-2026-12-03-explicit-jit-abi/verified-evidence.tar.gz`，SHA256 `e6c8f7e23cbde75de1f1d24ba489ce4d5bb46392ca64c90bc09e4751e580b021`，内含 282 份逐项 SHA 核对通过的结果、命令和实测源码；七份关键本地源码与归档逐字节相同。早期证据包也保留。

## 可证伪假设与唯一变量

固定 Qwen3-32B BF16 TP4、H20 GPU0–3、64 张 decode 图、SGLang `b8eab207`、Foundry `ops` SHA256 `804bff74…`、同一服务入口与 50ms health 轮询。用户有效 reserve `r_0c70802fe4674a34937157a188438088` 为北京时间 20:00–23:00；未新增 claim。候选只切换 `EMBER_QKNORM_EXPLICIT_ABI`：QKNorm 的当前函数及完整 ABI 改由 Framework 同源 JIT 描述出口生成，四个资源字段由 Runtime 当前 rank 地址绑定；其他算子及 64 图流程不变。假设是取消该类节点的局部 capture 能减少净启动；模型输出必须与参考一致。已有完整 archive 的 LOAD 是恢复速度目标，不把 SAVE 时间计入。Popen→health 由 h20 同机单调时钟测量；batch1 吞吐也在 h20 同机采集。任何函数/参数 ABI 或输出差异立即停止候选。

## 实现与正确性

- SGLang 原 `LaunchKernel` 在描述模式下保留相同 dispatch、`cudaGetKernel` 当前句柄、几何和完整参数结构，不提交 kernel；QKNorm 源码通过 `offsetof` 声明 `q/k/q_weight/k_weight` 四个资源槽，K 槽的负偏移由后端给出。Runtime 的 `StructuredLaunchDescriptor` 只覆盖这些声明字段，核对当前函数参数跨度、模板几何、函数属性及 module image，沿用现有批量 native 生产和 owner 生命周期。没有从捕获参数包扫描指针。
- 单次相同调用的函数句柄、几何和完整参数包与真实 CUDA Graph 节点逐字节一致；描述调用没有改变 Q/K 张量。最终 owner 强持有检查加入后，15 项相关 CPU 测试通过。
- 四 rank 各自建完 64 张 native 图，完整模型 capture 次数均为 0。最终 owner 版本跨 batch 复验通过六边界、308 请求、18,100 token、26 EOS；受控输出差异列表为空，四 rank 各 3,354 行 pull 注册一致。batch1 同机请求输出与参考一致。
- 首轮因基础 owner 增加位置字段导致通信 pull 子类错位，在进入 QKNorm 路径前失败；已撤回该字段并重新验收。失败记录保留。新 JIT 出口首次构建后的启动 58.647 秒，不能与已预编译的后续运行直接比较。

## 启动与吞吐

| 同机实验 | 显式 QKNorm ABI | Popen→health | batch1 token/s | 输出 |
| --- | --- | ---: | ---: | --- |
| 最终 owner 版本，统一 LOAD/current runner | 开 | 46.131 s | 125.076 | 一致 |
| 最终 owner 版本，统一 LOAD/current runner | 关 | 46.794 s | 124.468 | 一致 |
| 最终 owner 版本，同一 runner，完整 archive LOAD | 不适用 | 35.639 s | 125.145 | 一致 |

最终源码下，重建仍比 LOAD 慢 **10.492 秒**。同版本开/关这一次相差 0.664 秒，但之前两组开关对照分别为 46.897/46.493 秒和 46.413/46.639 秒，方向不一致；不能声称该切片有可重复净收益，也不将最终单次差值外推。逐 rank、64 图的算子准备累计约 3.34–3.39 秒，开关差异仅约百分之几秒，不能把四 rank 时间求和作端到端差异。

## 复评与下一步边界

这个实现建立了真实后端导出完整结构参数与资源槽、Runtime 当前绑定的可运行接缝，覆盖每 rank 64 图中的 4,096 个 QKNorm 节点；**没有实现全算子的显式 ABI**。仍留在局部 capture 中的是 PyTorch/cuBLAS `mm`、`copy_` 及其他 SGLang 算子；attention、通信等另有来源路径。当前 `mm` 占约 26,752 个 operator kernel 节点，且 `copy_` 参数结构含后端内部状态，不能把这个 QKNorm 协议直接套上去。即使消除全部约 3.4 秒的 operator 准备，当前约 11 秒 LOAD 差距仍需处理其余逐图 lowering/参数打包。按两组无稳定收益对照，停止继续逐个扩展小 JIT 算子；后续若继续追求**在线共享模板**的 LOAD 级恢复，应先有大覆盖率 `mm`/`copy_` 后端调用程序及其离线编译成本边界，再同时消除逐图其它准备。提前物化 rank 专属执行缓存已有另一份 LOAD 级恢复证据，不能算作本次在线重建收益。
