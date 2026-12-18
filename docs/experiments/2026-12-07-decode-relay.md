# 默认流水调度与 decode 设备 token 直连

结论：按用户要求移除prefill流水开关并默认启用；在已有优化上累计接入greedy decode设备token直连与CPU一步前瞻，无新增开关。最终版本单轮LOAD吞吐 **76.223→77.328 token/s（+1.45%）**，整批 **26.868→26.485s（少0.384s）**，请求后显存与实际执行量不变。

## 实现与对照

假设：decode下一步先持有设备token引用，让CPU调度/IPC与当前GPU执行重叠；完整图、算子和KV策略沿用此前累计实现。基线为移除prefill开关后的冻结源码，候选仅累计decode路径，两个版本都默认开启已验证的prefill流水。

- `Scheduler.submit_decode`推进已提交位置并生成`DeviceToken(slot,ticket)`；后继计划可以引用它。worker回执携带前一次已完成结果，`resolve_decode`补齐CPU token并处理输出/EOS/结束。未决token禁止被抢占重算，空计划和关闭排空pending结果。
- `TokenRelay`在Ready前准备两组固定容量槽：C64时每卡1024 B设备存储，rank0另有512 B pinned回传槽。前向输出先D2D写入槽，再异步D2H供CPU输出；后继以连续段D2D复制到原图输入。CPU结果收集及穿插prefill不使引用失效，槽位轮转代次过期才使用已收集的CPU值。
- 完成event保护下一次VMM变更、attention规划、共享输入与结果回收；达到已知生成上限不提交额外step，提前EOS后丢弃已接收后继的结果。relay不被图引用或持久化，原图归档身份、Foundry v4和已有资源布局不变。

沿用上次Qwen3-32B BF16、h20 GPU4–7、TP4/C64、64条不同2048-token输入、各32输出、greedy/ignore EOS；context4096/page16/chunk128、bucket1/2/4/8/16/32/64，262144逻辑KV token，24576 MiB设备预算、240物理组/7680 MiB KV每卡。原auto KV、elastic、operator resources、shared BLAS workspace、weight packing均开启。

最终候选新SAVE一次验证后，两版本使用同一归档各一次LOAD，基线先、候选后。每组新进程、单请求2048→32预热、清缓存、完整C64批次，然后采显存和检查。服务器`time.monotonic`计时：启动Popen前→Ready；生成同步API入口→返回。SAVE进程到Ready19.756s、整作业49.929s（含输出和图验证），单独记录。

## 最终 LOAD

| 指标 | 默认prefill流水 | 累计decode直连 |
| --- | ---: | ---: |
| 输出吞吐 token/s | 76.223 | **77.328** |
| 整批生成 s | 26.868 | **26.485** |
| 进程→Ready s | 19.520 | 18.863 |
| 请求后NVML MiB/卡 | 24091 | 24091 |
| 正式decode token / RPC | 1984 / 125 | 1984 / 125 |
| 前缀命中token / 抢占 / 接纳延后 | 0 / 0 / 626 | 0 / 0 / 626 |

两边正式decode batch大小分布完全一致。含预热每rank781个prefill batch、133120个prefill token；候选730次prefill和156次decode异步接收，对应886次完成围栏，全部排空。设备token直连1950个、合并为223次D2D复制；扣除预热30个，正式1920个后续decode输入使用设备值，64条请求的首个decode输入来自prefill输出。

## 正确性与版本

95项服务器CPU检查通过，覆盖异步调度、代次失效、图输出覆盖、批次重排、压力重算、EOS、关闭/错误。新SAVE及两个LOAD输入、完整64×32输出均与既有fixture精确一致，各28图检查通过；两LOAD全部rank零capture。正式计时后两边另做4条同prompt的EOS检查，均正确停在`[702,264,6733]`；清缓存后2请求再次生成4token也一致。

首版已通过94 CPU与对应GPU检查，单轮增量+1.91%，但设备直连仅149个token：穿插prefill收集结果后丢失了仍然有效的设备引用。最终扩展引用有效期至实际槽位覆盖，并补代次检查；新版本重新SAVE/LOAD验证，结果独立保留，不合并均值或挑选较高数字。

- 本地提交基线`70450d2`，本轮仍未提交。最终90份生产Python源码与服务器候选逐文件LF归一SHA256一致；相对本轮prefill基线修改6份源码并新增`token_relay.py`，Runtime/BLAS二进制前后hash一致。
- 服务器最终目录：`/home/kanascale/Ember/experiments/runs/decode-relay-v2-20261207/`；本地证据：`experiments/results/decode-relay-v2-20261207/evidence/`。入口`comparison.json`、`commands.json`、`identity.json`、三组`summary.json`、`cpu-tests.log`和`cleanup.json`。首版保留于同级`decode-relay-20261207`。
- 冻结基线`baseline.tar.gz` SHA256 `0581ad024512b9a70049d034cd302620839f236edf2b8b92f20f2653fa2f6430`；最终`candidate-v2.tar.gz` SHA256 `4b6967d8c1dd0a8bfba661023abaeba9d5bc55f15645e10bfe4e5e88d9d7417e`；证据包SHA256 `ab32bf264d0c47d7e8ed81e07a15b03dcd74a36ecb112867b430234a15b2d5e9`。本地源码包在`experiments/runs/decode-relay-v2-20261207/`。
- 驱动：[run_decode_relay.py](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_decode_relay.py)。沿用GPU4–7预约`r_eb94eb4fe3314ff0b1b8f020f0f92c3b`（北京时间2026-12-07 10:00–12:00），未新增claim；本任务进程已清空，reserve保留。

适用说明：最终版本各一次LOAD，属于固定配置趋势；输出吞吐含prefill，不将整批节省全归为纯decode kernel改善，启动差额未作独立归因。NVML为请求后快照，SAVE临时峰值未另采。GPU计算仍使用原串行流，重叠的是CPU调度/提交与GPU执行；greedy fastpath自动使用decode直连，其他执行路径维持原完成协议。提前EOS最多有一轮已接收后继计算，其结果不发布、资源在完成围栏后释放；本次性能负载ignore EOS，不含该额外计算。资源schema、图恢复和跨rank模板研究继续暂停。
