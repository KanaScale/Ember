# 增大权重 CPU 预取槽数

在已通过 GPU 的 decode＋prefill InitPlan 上，假设两份64MiB pinned host 槽使 CPU 权重生产者在图交接前过早阻塞。只将每rank槽数2→8，其他源码、Runtime v4、revision2归档、Qwen3-32B TP4/B64/context4096与请求保持一致；GPU4–7各一次LOAD，服务器端Popen→Ready计时。原始证据在 h20 `experiments/runs/runtime-weight-slots-20261209/`，`identity.json`留存commit、dirty diff与关键SHA。

| LOAD 指标 | 2槽 | 8槽 |
| --- | ---: | ---: |
| Popen→Ready | 18.676 s | 18.612 s |
| rank0权重流水线总时长 | 6.577 s | 6.754 s |
| rank0 CPU准备 | 4.434 s | 4.431 s |
| 首次单请求 | 0.614 s | 0.642 s |
| 四请求吞吐 | 317.798 | 314.911 token/s |
| host pinned staging | 128 | 512 MiB/rank |

四rank七图、首次及正式输出逐token一致、LOAD零capture；相关23项CPU通过。Ready只少0.064 s，而每rank多384MiB pinned host内存，权重流水线本身更长0.177 s。判定无明确模型启动收益，已撤回槽数及测试增量；`ember/tp_worker.py`恢复到上一轮成功候选SHA `09ad3c659f40750615871afbec943ad0a778fb99f1babf431ddc8de9053e3089`。claim `c_7afe63a591774448af097cd3cb914bec` 已释放、GPU4–7清空，原预约未改。

适用范围：单配置单轮结果，0.064 s差异不应当作稳定收益；本实验只改变CPU预取深度，没有证明权重读取、host复制或H2D的独立瓶颈。下一步应考虑在SAVE生成rank-local打包权重产物，减少LOAD的CPU shard提取与4.43 s host准备，并以完整LOAD与请求期显存验收。
