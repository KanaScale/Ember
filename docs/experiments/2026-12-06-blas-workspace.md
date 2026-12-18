# cuBLAS与attention工作区共享：实省32 MiB/卡，单轮吞吐−0.09%

在算子资源规划主线上累计实现静态工作区共享。Qwen3-32B同配置LOAD各一次：实际显存 **24347→24315 MiB/卡**，四卡少128 MiB；吞吐 **70.876→70.810 token/s（−0.09%）**，启动 **20.630→20.146s**。保留显式入口，默认关闭。

## 审计与实现

四个rank均发现两个独占32 MiB的cuBLAS物理段：默认stream在Runtime初始化时创建，执行stream在图准备阶段创建，Ready及一次请求完成后仍存在。attention浮点区为独立128 MiB。只合并执行stream的32 MiB，默认stream资源保持原样。

- `compute_workspace_plan`在原schema中声明`blas.float`与attention scratch共用`worker-compute`完成域；原128 MiB槽增加256字节对齐，cuBLAS视图保留原32 MiB容量。
- Ember原生绑定库在首次GEMM前接入Torch的handle/stream工作区缓存，持有Tensor owner；原Torch/cuBLAS计算分派、FlashInfer算法及工作区容量保持不变。热路径不新增分配、复制、同步或映射。
- 沿用原ExecutionResources、图租约与SAVE/LOAD。`blas_workspace`合同版本1记录库hash和Torch身份，需新SAVE；原Foundry v4未修改。原自动KV预算计算仍使用原attention计划，性能对照固定相同240物理KV组。
- 入口`--operator-resources --shared-blas-workspace`，构建及部署见[原生绑定说明](../../runtime/compute_workspace/README.md)。LOAD仅加载离线构建产物。

## 同配置LOAD

假设：执行stream的GEMM scratch与attention scratch交替使用，准备时绑定到同一backing可消除32 MiB独立物理段。两组同一生产源码，均开启上一阶段`operator_resources`，仅切换`shared_blas_workspace`；此前优化全部保留。

Qwen3-32B BF16、TP4/GPU4–7、C64/context4096/chunk128、64×2048→32；同240组KV/7680 MiB/卡，CPU90/112/134/156。关闭→开启各一次LOAD，统一单请求预热→trim→冷批→显存→图诊断；h20单调时钟测进程至Ready、整批及同步RPC。SAVE只做准备和正确性检查。

| 指标 | 关闭共享 | 开启共享 | 变化 |
| --- | ---: | ---: | ---: |
| 请求后NVML（MiB/卡） | 24347 | 24315 | −32 |
| Ready NVML（MiB/卡） | 16699 | 16667 | −32 |
| Torch allocated（MiB/卡） | 15960.647 | 15928.647 | −32 |
| Torch reserved（MiB/卡） | 16086 | 16054 | −32 |
| 输出吞吐（token/s） | 70.876 | 70.810 | −0.09% |
| 整批耗时（s） | 28.896 | 28.922 | +0.027 |
| Prefill RPC累计（s） | 24.368 | 24.424 | +0.055 |
| Decode RPC累计（s） | 1.889 | 1.883 | −0.006 |
| 进程至Ready（s） | 20.630 | 20.146 | −0.484 |

独占32 MiB段被真正消除，三套内存账目一致；cuBLAS的32 MiB视图位于attention的128 MiB段中，完整请求前后地址不变。完整64×32输出、28图结果、逐调用序列、KV驻留/提交/回收及CPU放置一致；均131072 prefill token/765 RPC、1984 decode token/125 RPC，命中0、抢占0、接纳等待626，LOAD零capture。

已有记录补充核对：rank0七个bucket的kernel名称、二进制hash及launch维度/属性全部相同；prefill最大41.952/41.855ms，P95为35.812/35.722ms，均无超过50ms调用。保留本轮原始−0.09%结果，不追加性能重测。

## 验证与证据

- 47项相关CPU检查通过；关闭协议修正后12项相关检查复验通过。GPU覆盖1/64/192行GEMM，反复覆盖共享scratch后输出逐位一致，显式解绑及graph reset先清缓存的关闭顺序均通过。
- 修正版新SAVE完整模型及28图检查、两组LOAD通过。首次模型计算已通过，但关闭时图reset清空cuBLAS缓存导致解绑误报；已按实际生命周期修正并重建归档。另一次早期审计RPC返回格式错误已修正，原始失败日志均保留。
- 当前87份生产Python源码与`experiments/results/blas-workspace-20261206/source-v2.tar.gz`一致，SHA256 `807ab0460a1e18e8abe6751436bd78ac1322c40743bfbe7bbbb89fe049b27e52`。相对前版新增`blas_workspace.py`并修改4份生产文件；原生绑定库SHA256 `eff055342e6560a4c728146e24fc33a9f1a4627f8ab2d17b3f395772af535687`。
- 原始证据：上述目录`evidence/`的`comparison.json`、`audit-v2/summary.json`、`model-v2/summary.json`、`off/on/summary.json`、`graph-signatures.json`、构建/CPU/GPU日志及claim清理记录。服务器`/home/kanascale/Ember/experiments/runs/blas-workspace-20261206`；两组性能使用干净`source-v2`，SAVE的只读审计覆盖层单独留存。
- 入口：[只读审计](../../experiments/audit_blas_workspace_model.py)、[GPU接口验证](../../experiments/blas_workspace_gpu_check.py)、[作业与清理](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_blas_workspace_job.py)、[结果核验](../../experiments/analyze_blas_workspace.py)。GPU4–7已清空，本任务四次claim均释放，未取消reserve；最后claim为`c_c0d852ff854f42e190938c0109e00443`，原分配北京时间2026-12-06 23:15:08至次日00:00，作业完成后提前释放。

适用说明：32 MiB是本配置Ready/请求后的实际显存收益，非瞬时峰值或多配置结论。单轮−0.09%不能认定为稳定退化，也不能写成已确保吞吐无下降；当前默认关闭，不提升为默认性能路径。相同kernel/launch仅支持计算路径未改，不排除地址布局和缓存行为影响；绑定库依赖已验Torch ABI与工作区容量，换后端/构建须重新验证及SAVE。初始化默认stream的32 MiB尚未合并，图恢复加速研究继续暂停。
