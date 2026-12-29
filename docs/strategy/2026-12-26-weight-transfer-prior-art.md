# 权重传输计划已有先例吗？

**有。** 预先描述源和目标、合并小传输、将权重直接写入最终显存，都有先例。Ember 值得说明的是三者如何结合。它保留原始 checkpoint，SAVE 按每个 rank 的最终显存布局确定分片读取方式和每次 CPU 到 GPU 拷贝（H2D）的边界，LOAD 用有限的锁页缓冲区执行计划。

## 已有工作把什么提前算好了？

| 工作 | 与 Ember 重合的部分 | 决定传输边界的依据 |
|---|---|---|
| [ServerlessLLM，OSDI 2024，§4.1–4.2](https://www.usenix.org/system/files/osdi24-fu.pdf#page=6) | 按 GPU 组织权重、保存偏移、分块加载 | 论文重新组织了 checkpoint。开源实现的 [load_dict_non_blocking](https://github.com/ServerlessLLM/ServerlessLLM/blob/main/sllm_store/sllm_store/torch.py#L98-L148) 在加载时根据设备映射和张量索引[生成拷贝列表](https://github.com/ServerlessLLM/ServerlessLLM/blob/main/sllm_store/sllm_store/utils.py#L90-L118)，再[按主机内存块拆分](https://github.com/ServerlessLLM/ServerlessLLM/blob/main/sllm_store/csrc/sllm_store/model.cpp#L530-L566)。 |
| [fastsafetensors，§III-A](https://arxiv.org/html/2505.23072#S3.SS1) | 保留原始文件，一次搬运多个张量 | 利用文件内的连续区域，传至 GPU 后再创建张量对象。 |
| [InstantInfer，§4.2](https://arxiv.org/html/2607.18957#S4.SS2) | 预先计算块与张量的多对多关系 | 按磁盘文件等长切块，相关块到达 GPU 后在设备端组装张量。 |
| [FlashBoot，§3.3、§3.5](https://arxiv.org/html/2608.08482#S3.SS5) | 在连续显存中按偏移绑定权重，批量传输 | 每个 rank 预先打包权重文件，加载时从主机连续传入对应的显存区域。 |
| [Poppins，§4.1–4.2](https://arxiv.org/html/2612.15109#S4.SS1) | 持久化每个切片的源文件偏移和目标显存偏移，直接恢复到最终位置 | 将线性化权重切片后写成专用压缩格式，加载时读取分离的数据并在 GPU 上重建。 |

通用机制也有先例。[PyTorch DCP](https://github.com/pytorch/pytorch/blob/main/torch/distributed/checkpoint/planner.py#L81-L111) 的读取计划描述源、目标及切片范围。[CUDA 最佳实践 §10.1](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#data-transfer-between-host-and-device) 建议把离散数据打包后批量传输。[WeightBridge §3.2](https://arxiv.org/pdf/2609.25442#page=10) 在强化学习训练与推理进程之间复用传输计划，按接收方合并多个张量。

## Ember 如何从原始文件直接填到最终位置？

例如，文件 A 中的 40 MiB 和文件 B 中的 24 MiB 在同一 rank 的显存里首尾相接。SAVE 保留两条读取记录，标记读完第二段后提交 64 MiB。LOAD 把两段依次读进同一个锁页缓冲区，一次 H2D 就能写到最终位置。这里仍然要从两个文件读取数据。

- [SAVE](../../ember/weights/weight_transfer.py#L11) 将 TP 分片映射到权重存储的相对偏移，按目标位置排序。源和目标都连续的线性读取可合并为一条记录。其余片段只要目标连续、满足行边界和容量要求，也可共享一次 H2D。每个 rank 将记录写入 `weight-transfer.bin`。
- [LOAD](../../ember/weights/weight_index.py#L136) 可在模型对象和 GPU 存储就绪前先打开源文件，待权重存储就绪再绑定基地址。[Runtime](../../runtime/weight_transfer/transfer.cpp#L171) 交替填充两个锁页缓冲区，在计划指定的位置提交拷贝。

## 真实计划中，跨文件合并占多少？

复核 [Qwen3-32B BF16 TP4 的同归档消融](../experiments/2026-12-15-weight-transfer-plan.md)，四个 rank 的统计相同。每卡从 17 个文件读取 707 个源区间，分成 951 个片段，组成 **245 次 H2D**。其中 11 次只含一个片段，218 次合并同文件的多个片段，16 次合并两个文件的片段。每卡 16,382,076,928 字节，单次最多 64 MiB，向上取整至少需要 **245 次**。这解释了按目标布局分块能达到的效果。

复核方法为读取 h20 的 `experiments/runs/weight-transfer-20261215/archive/rank_*/weight-transfer.bin`，核对[实验回执](../../experiments/results/weight-transfer-20261215/analysis.json)中四个计划的 SHA-256。按[记录格式](../../ember/weights/weight_transfer.py#L7)解析首行之后的每 72 字节，以末字段非零为一次 H2D 的结束，统计组内记录数和不同源文件编号数。这组归档没有配对读取或补零记录。

**论文定位**　已有工作覆盖了这些单项技术。本次查阅的公开资料中，未找到同时保留原始分片文件、在 SAVE 按每个 rank 的最终目标位置固定跨文件 H2D 边界、在 LOAD 直接执行该计划的同构实现。该结果不能作为首创证明。245 次是给定字节数和单次容量下的次数下界。历史热缓存对照中，每卡 H2D 由 717 次降至 245 次，最慢 rank 的权重流水线分别缩短 197 和 86 ms，首条结果分别提前 253 ms 和推迟 24 ms。对照切换的是完整计划，无法分离跨文件合并的时间收益。
