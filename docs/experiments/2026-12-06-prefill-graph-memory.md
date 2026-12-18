# Prefill 借用图临时存储：已验证，未保留

实现并验证了prefill借用decode图池，但最终请求后实际只少2 MiB/卡，冷批吞吐低0.92%、再次访问低3.03%。本轮生产改动全部撤回，82份生产Python源码与此前保留的`graph-memory-20261206/source-v1.tar.gz`逐字节一致；原图池共享、KV、前缀及预算接纳优化继续保留。

## 实现与针对性对比

假设：schema声明串行完成域与临时内容生命周期，prefill借用图池的空闲物理存储，可以减少另一份临时分配。配置固定Qwen3-32B BF16、TP4、GPU4–7、C64、context4096、2048→32、chunk128、Runtime v4；两边固定240个物理KV组/7680 MiB。基线一次LOAD；每次实现变更各一次新SAVE/LOAD，服务器单调时钟计量完整生成阶段及进程启动。

- **v1**：SAVE只记录图池中整段inactive存储，LOAD恢复地址后交给prefill临时池。原生缓存分配器管理张量，segment级回调借用图存储，容量不足再分配；attention计划等持久状态留在池外，采样后释放logits引用。
- **v2**：针对原常规池占用保留的问题，将warmup与capture也纳入同一池。准备期实占少42 MiB，但请求后反而多18 MiB；撤回该调整。
- **v3**：恢复v1准备路径，修正相邻虚拟地址段在绑定时未合并的问题；关闭阶段审计借用量和归还情况。实际显存与v1相同，再次访问吞吐仍低于基线，停止继续调整。

| LOAD指标 | 原主线 | v1借用 | v2含warmup共池 | v3连续段合并 |
| --- | ---: | ---: | ---: | ---: |
| 再次访问后NVML（MiB/卡） | 24493 | 24491 | 24511 | 24491 |
| 冷批吞吐（token/s） | 63.512 | 63.963 | 64.041 | 62.928 |
| 再次访问吞吐（token/s） | 201.200 | 197.254 | 194.946 | 195.113 |
| 再次访问相对变化 | — | −1.96% | −3.11% | −3.03% |
| 进程启动（s） | 18.867 | 18.906 | 18.974 | 18.775 |

各组冷批/再次访问prefill均为131072/18096 token、RPC765/173，命中112976 token，抢占0/0，接纳等待626/56。60项相关CPU检查、单卡覆盖图存储后重放、三版新SAVE/LOAD、四rank七bucket logits、全部64×32输出及回收后再生成均通过；LOAD零capture。

撤回后在与恢复源码一致的原冻结目录完成68项CPU回归；恢复后的模型路径对应本轮已通过的基线LOAD。

## 为什么没有转化为实际显存收益

v3每卡确实借用了64 MiB图存储，关闭前额外物理分配为0，关闭后借用全部归还。但原常规缓存池没有释放对应的物理存储：LOAD请求期Torch reserved原版16172 MiB，候选16234 MiB，其中64 MiB是已计入图池的借用地址；扣除这份重复账目，原池仍为16170 MiB，实际NVML也只下降2 MiB。原常规池已有可复用空间，换一个临时分配入口没有消除其物理占用。

结论：可复用生命周期与别名正确性成立，但不能把64 MiB借用量当成64 MiB显存收益。后续若重新研究，需要先证明原池中哪些物理backing能实际释放，再解决分配所有权与Runtime映射；不继续增加类似arena或只扩大借用范围。

## 证据与恢复

- 本地原始证据：`experiments/results/prefill-graph-memory-20261206/evidence/`，核心为`comparison.json`、`decision.json`、各组`summary.json`、`v3-load-audit/scratch-*.json`、CPU日志与claim释放记录。`restoration.json`记录82份生产文件完全恢复。
- 本轮冻结原型：同结果目录`source-v1/v2/v3.tar.gz`；完整SHA256见`evidence/decision.json`。最终v3为`04ef2433540605d7e4439121e121374f3d52d2b340a63e274c9a5d8966211987`。
- 当前保留源码仍为`graph-memory-20261206/source-v1.tar.gz`，SHA256 `f58e683a8ced1475dd6cddf7bb743e74ea5d1158d9ff1d651ec259c2bce25896`。运行时二进制未修改，沿用此前合格归档。
- 退役实现与入口：[原型说明](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/retired/prefill-graph-memory-20261206/README.md)；服务器实验目录`/home/kanascale/Ember/experiments/runs/prefill-graph-memory-20261206`，未覆盖服务器主工作区。
- GPU4–7已清空，三次任务claim均释放；原北京时间20:00–22:00预约`r_bd417c97e04d493f94ccb03a94f3e938`保留。

适用说明：各版本各测一次，吞吐变化不作为稳定退化幅度，底层性能原因未隔离；本轮采用吞吐优先的保留门槛，未用更多重测消除不利结果。2 MiB变化同时包含logits引用提前释放，不能全部归因共享机制；Torch reserved含借用地址的重复账目，以NVML同阶段对照判断物理收益。v1准备期LOAD与基线相同；过程中曾混用SAVE/LOAD得出少26 MiB的观察，已更正且不计作结果。
