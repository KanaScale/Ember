# Worker 准备流水：单轮 LOAD 吞吐 +1.11%

结论：在已有prefill/decode并发与权重加载流水上，把下一步host输入和prefill attention规划移到上一轮GPU完成围栏之前。Qwen3-32B TP4/C64各一次有效LOAD，**78.013→78.880 token/s（+1.11%）**，整批少0.288s，每卡多2 MiB。保留`--worker-prepare-overlap`，默认关闭。

## 实现与对照

假设：coordinator已经能提前调度，但worker仍在GPU完成后才填输入、规划attention；提前准备能缩短执行间隙。`WorkerPreparation`在接收后、`WorkerPipeline.drain()`前准备后继命令：

- host包先等待前次H2D event，然后填充；decode设备输入上传、captured attention状态更新仍在drain后。提前准备的decode必须记录H2D event，避免后继CPU改写正在DMA的host包。
- prefill在独立准备stream上轮换两个attention wrapper，整数计划和设备元数据独立；执行stream等规划完成event后消费。模型计算、VMM/COW更新、token回收与结果发布沿用原完成边界。
- 复用原128 MiB浮点scratch。安装版FlashInfer的FA2/FA3 planner只计算浮点偏移，规划写入wrapper私有整数/元数据；初始化核对已有后端源码hash、H20 capability及已选backend，计算仍使用原auto策略。

新增状态在Ready前建立，沿用原GraphManager、资源和归档路径；TP4/operator_resources/chunked SAVE/LOAD限定，开关进入兼容身份。关闭时保留此前归档身份，开启使用本轮新SAVE。

配置沿用[权重加载流水](2026-12-07-weight-load-overlap.md)：Qwen3-32B BF16，GPU4–7，TP4/C64，64个不同2048-token prompt各生成32 token，greedy/ignore EOS，context4096、page16、chunk128、七个decode bucket；逻辑KV262144 token、固定240物理组，每卡预算24576 MiB。原累计能力均保留，两组同候选源码，仅切换本项；各一次有效LOAD。服务器单调时钟计时Popen→Ready及生成API入口→返回。

## LOAD 结果

| 指标 | 累计基线 | 加入准备流水 |
| --- | ---: | ---: |
| 输出吞吐 token/s | 78.013 | 78.880 |
| 整批生成 s | 26.252 | 25.963 |
| 进程→Ready s | 18.638 | 18.144 |
| 请求后NVML MiB/卡 | 24265 | 24267 |
| 前缀命中 / 抢占 / 接纳延后 | 0 / 0 / 627 | 0 / 0 / 627 |

decode batch分布、prefill工作量、并发迭代及围栏计数相同。候选每rank准备843条命令，其中838条到达时仍有待drain围栏；最先16次抽样均确认GPU event未完成。含预热共781次prefill规划、156个decode包；各rank准备耗时累计0.355–0.515s。结果说明worker准备仍有少量可隐藏开销，本轮没有得到大幅收益。

## 验证与证据

107项CPU检查通过。两个LOAD完整64×32输出与既有fixture精确一致，各28图检查通过、零capture；EOS及清缓存复用通过。92份生产源码与服务器被测身份逐文件一致，Runtime v4与BLAS二进制前后hash相同。

本轮遇到迁移缓存后的首次FlashInfer JIT编译：SAVE已提交归档并Ready，但请求预热等待编译；最初SAVE服务验证和一次LOAD预热被中止，日志保留。补充按需堆栈后确认一个rank运行ninja，另外三个等FileLock；只放宽该编译子树CPU亲和性，模型worker绑定不变。编译完成后，基线预热通过，再进入正式26.252s计时；候选复用缓存。未为此修改模型执行或重新capture，SAVE本轮只确认归档提交，恢复后正确性由两个LOAD验证。中止轮不计吞吐结果，所有编译/worker进程最终清空。

- 驱动：[run_worker_prepare_overlap.py](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_worker_prepare_overlap.py)。服务器`/home/kanascale/Ember/experiments/runs/worker-prepare-overlap-20261207/`经原链接落在data盘；本地`experiments/results/worker-prepare-overlap-20261207/evidence/`。
- 入口：`comparison.json`、`identity.json`、两组`summary.json`、`cpu-tests.log`、`cleanup.json`；`aborted-save/`、`aborted-baseline/`及`jit-compiler-affinity.json`保留诊断，`jit-artifacts.json`记录编译产物hash。
- 基线提交`70450d2`，累计改动未提交。基线包SHA256 `93ad458e15dfb3ff06bc225e08bda88b99821d68d5d4a051a8e4f2e067724050`；最终冻结包`candidate-final.tar.gz`为`317dcc0bd55894d2e7bae4426b06a54d07787f1c48136fc8146eb9295bde9849`，诊断期间生产源码保持不变；证据包`64cdd093c52bb06a221dab749dff1de2e34a2c0639805cefd47c140261f689ea`。
- 本轮三个claim均已释放：`c_6d37a8ae58424e5a80e34780e1a10d80`、`c_81a79074989049caaf7a778c4b247e49`、`c_933364a072264a3db35222ae05712989`；GPU4–7清空，reserve未取消。

适用说明：固定配置各一次，+1.11%是小幅正向趋势，未证明稳定幅度；抽样证明准备开始时GPU仍忙，不等于全部准备时间都被隐藏，四rank累计耗时不能相加当收益。启动差异不归因于本项；本轮JIT缓存准备单独处理，未比较冷缓存启动或SAVE服务性能。资格仅覆盖审计过的H20后端和本配置，未恢复图恢复加速、跨rank模板或资源schema研究。
