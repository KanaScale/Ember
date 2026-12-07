# schema 紧凑权重布局

结论：在既有资源优化主线上实现 `--weight-packing`。Qwen3-32B TP4 的 rank 0 单卡分配审计，权重所在物理分配段少 **226 MiB**，PyTorch 总保留显存净少 **224 MiB**；参数内容容量不变。

## 实现

- schema 为全部参数安排一个连续根存储和 256-byte 对齐的非重叠视图，保留 tied weights 的同一 Parameter 对象。消除每个大矩阵独立分配的尾部取整空间。
- 在 meta 模型阶段绑定最终视图，沿用原 checkpoint loader 直接填入。权重精度、矩阵尺寸、计算实现保持一致，执行热路径没有新增搬运或查表。
- `weight_layout` 版本 1 记录形状、dtype、偏移及完整 plan，接入原 execution digest、物理存储计账及图租约。开启需新 SAVE；关闭时保持原归档配置身份。

## 单 rank 实测

假设：64 层 QKV、gate/up、down 等大矩阵独立分配的取整空隙可由统一布局消除。变量只有 `weight_packing`；Qwen3-32B、BF16、TP4 rank 0，GPU 5，各启动一次独立进程加载权重，完成同步和 `empty_cache` 后采集同一 Torch allocator 的实际 backing。

| 指标 | 关闭 | 开启 | 减少 |
|---|---:|---:|---:|
| 参数内容 | 15623.166 MiB | 15623.166 MiB | 0 |
| 参数 storage 数 | 515 | 1 | 514 |
| 权重所在分配段数 | 259 | 1 | 258 |
| 权重所在分配段 | 15850 MiB | 15624 MiB | **226 MiB** |
| PyTorch 总 reserved | 15850 MiB | 15626 MiB | **224 MiB** |

开启后另有 2 MiB 小对象段，因此净 reserved 节省为 224 MiB。全部参数地址均保持 256-byte 对齐，每个参数的分散抽样值完全一致。

44 项相关 CPU 测试通过；最终补充存储单次计账、合同序列化后，3 项权重测试复验通过。覆盖 tied/untied、原地加载与固定地址、完整 tiny 模型 state_dict、TP2 多步 decode/分块 prefill 对非切分模型 oracle、图租约、归档及原权重流水线。

## 版本与证据

- 父版本：`blas-workspace-20261206/source-v2.tar.gz`，本轮保留此前累计优化。
- 最终 88 份生产 Python 源码：`weight-layout-20261206/source-v2.tar.gz`，SHA256 `0021a743a4fae23367bc554aea2db492718da113de238965c8c4bf6605ecd968`。GPU 审计使用 v1；v2 生产仅补 CLI 拒绝 TP1，权重布局和计算代码相同。
- 本地证据：`experiments/results/weight-layout-20261206/evidence/`；服务器：`/home/kanascale/Ember/experiments/runs/weight-layout-20261206/`。`audit-{off,on}.json` 保留实测及参数抽样，`cpu-*.log` 保留 CPU 检查。
- GPU 5 claim `c_a2b88bf18bc240fca242c16a5d4cf301`，北京时间 2026-12-06 23:43:26–23:44:11，作业清理、claim 已释放，未取消 reserve。
- 已准备 `validation-job.json`：Qwen3-32B TP4/C64、context4096、chunk128、64×2048→32、固定 240 KV 组；两组均开启 operator resources 和 shared BLAS workspace，仅切换权重布局。先新 SAVE 验证，再各一次 LOAD；沿用统一预热及诊断顺序、服务器单调时钟，Foundry v4 与原生 BLAS 库保持不变。

2026-12-07已补齐[完整TP4 SAVE/LOAD对照](2026-12-07-weight-layout-load.md)：实际NVML少224 MiB/卡、吞吐+1.74%、启动少0.099s，完整输出及28图通过，生产源码未改。

本能力默认关闭。本页单rank数据是权重加载的allocator backing；服务实际显存与性能以补充LOAD报告为准，单轮结果不外推稳定或通用性能。
