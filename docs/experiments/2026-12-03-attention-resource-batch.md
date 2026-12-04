# Attention 共享资源批量准备

## 假设与有界计划

当前模板恢复约46秒，完整archive LOAD约35.6秒。本轮先诊断全部64图，而非重复allocator/JIT小算子试验。隔离源码来自已验收的`explicit-jit-abi-20261203`，QKNorm显式ABI关闭；本地分支`codex/explicit-launch-descriptors`、基于`773eac2`的已有dirty成果保留。

rank0全64图cProfile记录24,583,967次调用，插桩区间16.023秒；`prepare_calls`累计2.305秒，其中4,096次逐层owner检查1.240秒，`_current_tensors`8,192次。该数据含插桩开销，不能作为端到端可省时间。native构建累计0.723秒，单独优化建图本体上限很小。

唯一主要变量：Framework每张图准备一个显式attention资源批次，将同一wrapper/plan/workspace/alibi的快照与检查提升到批次一级，KV/layer/activation保持逐层绑定；Runtime持有该批次并消费各层调用。禁止从旧capture参数猜指针，不替换FlashInfer内核，不改变64图、正常服务及计时边界。不启用此前失败的capture allocator epoch或显式QKNorm路径。

CPU验收：共享字段换代、单层KV/标量/owner变化均拒绝；快照与旧逐层路径一致，持有资源至图销毁。GPU先验四rank各64图logits、六边界切换和308请求/18,100token/26EOS；之后无profile的开/关及LOAD同机Popen→health比较，吞吐与固定参考一致。两次无净收益且无新信息时停止该路径，保留证据，避免扩大无收益改动。

GPU沿用用户有效0–3预约`r_0c70802fe4674a34937157a188438088`（北京时间12月3日20:00–23:00），当前作业只在该窗口内执行；只释放本任务claim，不取消reserve。服务器独立目录`experiments/runs/batched-launch-20261203`，外部fork/二进制保持此前合格版本；初始SHA清单、诊断和后续版本分别留档。

## 相关接口依据

CUDA Graph更新只处理已知节点参数，不负责推导Framework资源语义；cuBLAS工作空间也需要显式生命周期。故本轮不将Graph Update当作参数生成问题的替代方案。参见[NVIDIA CUDA Graph说明](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)及[cuBLAS Graph支持](https://docs.nvidia.com/cuda/cublas/index.html#cuda-graphs-support)。

## 结果

已实现并保留默认关闭的`EMBER_ATTENTION_RESOURCE_BATCH=1`路径：`current_attention_resources.py`提供一个共享wrapper/plan/module/workspace/alibi快照和64个独立layer/KV快照，每个调用持有同一批次；native图的owner链继续持有批次至图销毁。准备期间沿用已有禁止结构变更的owner validation batch，离开批次后仍检查当前资源；没有移除owner换代检查、没有改变FlashInfer调用或读入目标rank旧节点档。

10项相关CPU检查通过，覆盖旧快照等价、共享workspace/单层KV替换、plan/module/layer/scalar/lease变化和阶段外重新检查。四rank各64图的native/eager logits最大绝对误差0，完整capture计数0；六边界切换与308请求/18,100token/26EOS通过，`controlled_differences=[]`。

| 无插桩测量顺序 | Popen→health / 秒 | batch1吞吐 / token·s⁻¹ | 输出 |
| --- | ---: | ---: | --- |
| 原重建 off-1 | 46.697665 | 125.078765 | 一致 |
| 共享资源批次 on-1 | 45.828840 | 125.318747 | 一致 |
| 共享资源批次 on-2 | 46.020215 | 125.296840 | 一致 |
| 原重建 off-2 | 46.779796 | 125.184306 | 一致 |
| 完整归档 LOAD | 35.754171 | 125.258180 | 一致 |

两组交错测量中位数**46.738731→45.924528秒，减少0.814203秒（1.742%）**。两次候选都快于两次关闭状态，吞吐中位125.132/125.308 token/s，视为基本持平。同期LOAD仍快10.170357秒；没有达到LOAD持平目标。仅固定配置、同一窗口各两轮，尚不能外推其他模型或跨时段稳定收益。

rank0诊断中，包含attention的“其余lowering/build”累计从5.620/5.563降至4.251/4.319秒，但operator阶段从3.352/3.356增至4.088/4.092秒。阶段间变化原因未单独归因，不能把1.3秒阶段减少全算净收益；最终以0.814秒墙钟为准，也不把四rank时间相加。下一步若继续，应减少剩余逐节点Python参数记录/生产及高覆盖率后端调用准备；不能把该共享owner优化说成已实现完整离线ABI绑定程序。

## 版本与复现

- 模型Qwen3-32B BF16 TP4、H20 GPU0–3，64 decode bucket，Custom AllReduce保持开启；相同服务入口，50ms健康轮询，计时全部在h20完成。
- SGLang commit `b8eab207d843333be3a5a6739678dd59fe47e89a`加原已验收overlay；隔离目录的两个Framework副本是上一轮冻结版本的只读引用，本轮未改外部fork。Foundry ops SHA256 `804bff74b7f66c7f650fbea24009864744c62f0f6aebeb3563e39b0b5e69a2f8`，比较入口的hooks SHA256 `b995facfbef12e82e097b9c1e1d6116555b111b601005f2dcbe73f2e4e959a83`。
- 新资源批次源码SHA256 `dc2a73e51e8e702a1c5950507813a551f57acd9b7a420de753d6b24d5508fca2`；attention接线`40a43dfe8cbba63ceb17f1ae475e6d217bbd2ec6ca10243e85319363442d9dcd`；owner消费入口`fde82bde1f344589b1a142d3efa79f7931b977c63a1fd7b85255e2085d85f346`；同源比较runner`ff6ba740b9d74117d93ec1cb401ae83be60d094fd19404c306efc08e0520d9a2`。
- `experiments/run_attention_resource_batch.py <新结果名> --explicit`启用候选，去掉`--explicit`为原重建，`--mode load`为LOAD。该入口固定本次路径/预约，重跑前须重新核对有效分配。完整验收入口与初始诊断在忽略目录保留。
- 首次上传失败导致`attention-full-validate-1`未部署候选，发现后发送SIGTERM给本任务runner，由其清理服务，不计为候选验证；有效验收为`attention-full-validate-2`。后一次仅诊断标记上传失败，未改变实际机制，本地已恢复为与已验收服务器逐字节一致版本。
- 北京时间21:59:40调度器确认GPU0–3无进程、无本任务claim；用户当前及未来reserve均保留。

原始证据与SHA256核验清单存于本地忽略目录`experiments/results/h20-2026-12-03-attention-resource-batch/`。准备期计划、失败记录、全部结果和实测源码一并保留。

最终`evidence-v2.tar.gz`的SHA256为`bcd5f8d846fdcae0f1586e0b576edfe9c2daec4b09d7ab257e4bceac7152cad5`，493文件逐项大小/SHA核验通过，5份活动执行源码与实测版本逐字节一致；本地`local-verification.json`保存核验回执。首版包误将从旧隔离目录复制的同名清单加入自身，导致清单自引用校验失败；已另存v2修正，不使用首版包作为通过核验的证据。
