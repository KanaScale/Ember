# 共享图临时存储：保留114 MiB/卡显存收益

在KV初始化精简版本上保留共享图临时存储，Qwen3-32B TP4/C64同物理KV容量下，每卡实际显存减少114 MiB，四卡合计456 MiB；首次及复核LOAD的吞吐均高于本轮基线。新SAVE/LOAD、完整输出与逐bucket数值检查通过。进一步缩小attention浮点工作区虽然再省118 MiB/卡，但两次对照均降低冷批吞吐，已撤回。

## 实现与依据

- **共享图池与借用输出**：`GraphMemory`在schema中声明串行worker完成域、全部bucket图的地址租约，以及logits仅保留至下一次执行的内容生命周期。SAVE共用capture pool，输出视图保留graph owner但释放allocator Tensor占用，后续bucket可以复用空间；LOAD沿用原Runtime恢复这些地址。各bucket临时存储从独立持有转为共享，实测少114 MiB/卡。
- 前缀内容、调度、物理KV预算和上一轮清零精简继续保留；生产增量仅新增`graph_memory.py`及修改`graph_manager.py`。共享池与借用视图在准备阶段建立，执行沿用原模型kernel和串行worker。

前置审计：当前C64冷批/再次访问均有7679个有效页、240物理组，仅1 MiB空位，未选择KV整理。图仍存活时，Torch常规池reserved16130 MiB，Runtime存活分配范围16378 MiB、最终VA偏移16488 MiB；审计中多份图内20 MiB分配指向共享图池机会。

## 模型对照

假设：共享串行图临时区可以降低常驻显存而保持执行量。配置：Qwen3-32B BF16、TP4、GPU4–7、C64、context4096、2048→32、chunk128、Runtime v4；固定两边物理KV为240组/7680 MiB，隔离显存变化。基线包含上轮KV清零优化；baseline LOAD一次，图池版及后续定容尝试各新SAVE/LOAD一次。因中间吞吐高值，又对图池版与定容版各复核一次LOAD。服务器单调时钟计时。

| 指标 | 本轮基线 | 保留的图池共享版：首次 / 复核 |
| --- | ---: | ---: |
| 请求后NVML（MiB/卡） | 24605–24607 | 24491–24493，两次相同 |
| 冷批输出吞吐（token/s） | 62.651 | 67.642 / 64.402 |
| 再次访问吞吐（token/s） | 191.116 | 208.035 / 199.357 |
| 进程启动（s） | 18.906 | 18.248 / 18.538 |
| 清空KV后NVML（MiB/卡） | 16959 | 16845，两次相同 |
| 冷批/再次访问prefill token | 131072 / 18096 | 相同 |
| 冷批/再次访问prefill RPC | 765 / 173 | 相同 |

两组命中112976 token、抢占0/0，接纳等待次数626/56相同；所有64×32输出、定量回收后再生成及四rank七bucket的logits哈希一致，LOAD零capture。保留版本90项CPU检查通过。

## 已撤回：浮点工作区定容

固定后端源码资格和Qwen3长上下文签名，根据FA2分片/tile上界及FA3不使用浮点scratch，将128 MiB缩到10 MiB，并用额外容量基准字段累计定容与共享节省。104项CPU检查、五种4096 KV边界布局以及完整模型SAVE/LOAD通过；实际NVML再少118 MiB/卡。

首次图池版/定容版冷批67.642/63.013、再次访问208.035/195.464 token/s；针对异常复核后，冷批64.402/62.193（−3.43%）、再次访问199.357/197.387（−0.99%）。按吞吐优先原则停止此路径，恢复图池单项冻结源码；工作区与容量基准字段改动全部撤回。原型测试和probe保存在`experiments/retired/float-workspace-20261206/`，需配合冻结v2源码重现。

## 证据与身份

- 基线：`kv-initialization-20261206/source-v1.tar.gz`，SHA256 `224f3747587833ded36a211507a8e5599487510685a6b7adc3e727617968004b`。
- **当前保留版本**：`graph-memory-20261206/source-v1.tar.gz`，SHA256 `f58e683a8ced1475dd6cddf7bb743e74ea5d1158d9ff1d651ec259c2bce25896`。
- 已撤回定容版：同目录`source-v2.tar.gz`，SHA256 `2ce80215f9a6a8d73575aa37e96b0a0b342be97c98dfe7162dfa0cf2db2e1bef`。
- 本地：`experiments/results/graph-memory-20261206/evidence/`内`decision.json`、`retained-comparison.json`、`recheck.json`、各组`summary.json`、`float-bound.json`、`runtime-audit/`、CPU日志、Runtime文件哈希及claim记录。历史`comparison.json`中的`final`标签指已撤回的定容版。初轮入口`experiments/run_graph_memory_validation.py`，定容版和异常复核脚本为结果目录`run_final.py`、`run_check.py`。
- 服务器：`/home/kanascale/Ember/experiments/runs/graph-memory-20261206`；源码分别冻结于`source`、`source-v2`，服务器其他未提交成果保留。

GPU作业已清理，本轮各claim均释放；最后复核claim为`c_973aa467493e43808118d88eb72657a5`，使用GPU4–7、北京时间18:44起。20:00–22:00预约`r_bd417c97e04d493f94ccb03a94f3e938`保留。

适用说明：本轮显存下降来自同KV容量下的实际NVML差值，两次吞吐与启动时间不作稳定提速结论；生产预算模式仍可将余量投入KV。定容回退的底层原因未隔离，不以更多重测消除不利结果。新增图内存合同需新SAVE；输出借用依赖现有串行消费协议，后续并发replay或跨执行保留logits需重新规划租约。
