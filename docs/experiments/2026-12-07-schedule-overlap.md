# CPU/GPU 流水调度：C64 单轮 LOAD 对照

结论：首版非采样 prefill 流水调度已实现，最终修正版吞吐 **70.904→76.150 token/s（+7.40%）**，整批耗时 **28.884→26.894s（少1.990s，−6.89%）**；请求后实际显存不变。保留 `--overlap-schedule` / `TPConfig.overlap_schedule=True` 显式入口，默认关闭。

后续更新：2026-12-07用户要求直接默认开启，当前代码已移除上述开关；本页保留当时的开关消融与冻结版本，新增decode设备token直连见[后续记录](2026-12-07-decode-relay.md)。

## 实现与配置

假设：把非采样 prefill 的整组完成等待移到下一次物理访问边界，可让下一轮CPU调度、前缀处理和RPC传输与当前worker提交/GPU执行重叠。主要变量仅为流水调度开关，原模型计算、batch选择、存储布局、资源优化与Foundry v4不变。

worker接收无采样 `prefill_batch` 后先返回队列回执，coordinator提前推进逻辑进度并准备一个后继命令。前向末尾记录CUDA event；每个worker在下一条命令的VMM更新、attention plan、共享输入/workspace改写、诊断或关闭前等待该event。逻辑前缀发布/COW引用释放不绕过该物理边界；采样轮结束立即排出KV释放。event为当前进程对象，Ready前创建；开关不改变图归档兼容身份。

沿用[上次C64对照](2026-12-07-current-stock-c64-mean.md)：Qwen3-32B BF16、h20 GPU4–7、TP4、C64、64条不同2048-token输入、各32输出、greedy/ignore EOS；context4096/page16/chunk128、bucket1/2/4/8/16/32/64、262144逻辑KV token。开启原auto KV、elastic KV、operator resources、shared BLAS workspace和weight packing；24576 MiB设备预算，固定240物理组/7680 MiB KV每卡。

最终版本新SAVE验证一次，然后同一源码/归档关闭→开启各一次LOAD。每组新进程，单请求2048→32预热、清缓存、一次完整C64批次，再采显存和做诊断。h20 `time.monotonic`计时；启动为Popen前→Ready，生成包含同步API入口→返回。SAVE进程到Ready20.611s，整作业50.728s（含输出与图验证），不参与LOAD性能对照。

## 最终结果

| 指标 | 关闭流水调度 | 开启流水调度 |
| --- | ---: | ---: |
| 输出吞吐 token/s | 70.904 | **76.150** |
| 整批生成 s | 28.884 | **26.894** |
| 进程→Ready s | 19.559 | 19.501 |
| 请求后NVML MiB/卡 | 24091 | 24091 |
| 前缀命中token / 抢占 | 0 / 0 | 0 / 0 |
| 预算接纳延后次数 | 626 | 626 |

76项服务器CPU检查通过，覆盖延迟完成、前缀/COW、压力复用、EOS、取消/排空、异步错误及采样后释放。新SAVE和两LOAD的完整64×32输出、输入及旧fixture精确一致，各28图检查通过，两LOAD全部rank零capture。两边prefill、decode bucket及chunk计数相同；含单请求预热共781个prefill batch/133120 token，候选每rank730次异步接收、730次完成围栏，全部排空。

首版结果另行保留：70.777→75.785 token/s（+7.08%），输出与显存相同。审查发现首版把采样结束后的空闲KV释放也延后，最终改为仅在非采样prefill在途时延后；增加回归测试后重新执行上述新SAVE及两LOAD。两版分别冻结，不挑选轮次或合并均值。

## 版本与证据

- 本地基线`70450d2`；最终89份生产Python源码逐文件LF归一SHA256与服务器冻结源码相同。相对合格权重布局基线修改6份生产源码，新增`worker_pipeline.py`；没有改Runtime二进制。服务器旧checkout为`5d244af`且有既存改动，本轮仅使用其`experiments/runs/`下独立冻结目录。
- 最终服务器目录：`/home/kanascale/Ember/experiments/runs/schedule-overlap-v2-20261207/`；本地证据：`experiments/results/schedule-overlap-v2-20261207/evidence/`。入口`comparison.json`、`commands.json`、`identity.json`、三组`summary.json`、`cpu-tests.log`及`cleanup.json`。
- 最终源码包：`experiments/runs/schedule-overlap-v2-20261207/source-v2.tar.gz`，SHA256 `9efd7a722e37972cf91e23105ccf80f70e70009d45c62298334944c4e6068208`；证据包SHA256 `8c4da3fb1ab6efe03191d8b104a60c041470e265864665dab42d7b152aa92310`。首版保留于同级`schedule-overlap-20261207`。
- 复现驱动：[run_schedule_overlap.py](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_schedule_overlap.py)，使用既有环境和固定输入，验证CPU/版本/有效预约后运行三组。沿用GPU4–7预约`r_eb94eb4fe3314ff0b1b8f020f0f92c3b`，北京时间2026-12-07 10:00–12:00；未新增claim，全部本任务进程已清理，reserve保留。

适用说明：这是一个配置、最终两组各一次的趋势，不证明通用或稳定排名；吞吐包含prefill，未单独分解CPU调度与rank主机等待的贡献，也未采集完整GPU空隙时间线。NVML为请求后快照，SAVE临时显存峰值未另采。当前仅覆盖无采样prefill的主机/GPU流水，decode仍等待采样回传，未实现设备token直连或多GPU计算批次并发；资源schema、图恢复加速和跨rank模板研究保持暂停。Windows基础环境缺Torch，相关CPU检查已在服务器隐藏GPU后通过。
