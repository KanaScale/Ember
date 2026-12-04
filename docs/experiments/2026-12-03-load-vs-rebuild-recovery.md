# 预存 SAVE 后的 LOAD 与模板重建恢复对照

## 问题和实验边界

已完成的三维基线比较了模板重建与完整capture并SAVE的**新进程启动**。这不能回答长期持久化产物在服务进程重启时，LOAD是否比按模板重建更快。本轮只计入预存产物已存在后，从服务器进程Popen到本机HTTP health就绪的并行四rank墙钟；SAVE生成、首次模型下载和首次编译不计入。单独检查首轮输出、稳态吞吐与LOAD是否真正激活，避免把fallback当作LOAD。

主要可证伪假设：固定Qwen3-32B BF16 TP4、相同SGLang/Foundry二进制、64个decode bucket、相同GPU和服务入口，独立LOAD预存完整archive的恢复墙钟短于当前模板重建。唯一主要变量是图恢复模式；对照使用当前已合格的main重建路径，不叠加CuTe norm实验分支。若LOAD无法实际恢复或输出不一致，停止性能结论并记录失败。若可运行，按LOAD→重建→重建→LOAD交错，分别报告四次原始墙钟、中位数、首请求/吞吐和GPU replay，不能将rank计时求和。

输入使用2026-12-03已验收main基线的`capture-1`完整SAVE archive及同一已冻结Framework/Runtime快照。archive与SGLang快照、Foundry overlay、runner源码逐项核对SHA；LOAD直接复用原archive配置，禁止在本轮改写其内容。LOAD的Custom AllReduce恢复注册必须激活，且不得退回普通capture。计时在h20上由单调时钟记录，health轮询50ms；GPU通过scheduler有效分配。完整输出先按固定batch1五轮64-token参考比较，再看启动和吞吐。后续预约不为本实验新增，结束仅清理作业并保留用户reserve。

## 四次实测

GPU4–7，2026-12-03 18:00–18:05北京时间。SGLang commit `b8eab207d843333be3a5a6739678dd59fe47e89a`，Foundry ops SHA256 `804bff74b7f66c7f650fbea24009864744c62f0f6aebeb3563e39b0b5e69a2f8`，hook SHA256 `5e7af2e883c4ba936debce07c6fbd8383f4c98d710a320e24ac0fde917272c00`。当前重建取main `3d8aee6`冻结快照，开启已有early来源子进程、批量绑定和当前binary catalog；未使用`codex/explicit-launch-descriptors`的CuTe候选。604个共同源码/输入SHA路径中除各次新建的Foundry配置文件外完全一致。LOAD两次指向同一份预存`capture-1`归档，541文件/873,042,910字节，归档内最新文件修改时间为13:49:58北京时间，早于本轮运行；实验后没有改写。

| 顺序 | 路径 | Popen→health（秒） | 共同batch1吞吐（token/s） |
| --- | --- | ---: | ---: |
| 1 | 独立LOAD | 35.857 | 125.533 |
| 2 | 当前模板重建 | 45.320 | 124.974 |
| 3 | 当前模板重建 | 45.831 | 124.760 |
| 4 | 独立LOAD | 34.801 | 124.631 |
| 中位数 | **独立LOAD** | **35.329** | **125.082** |
| 中位数 | **当前模板重建** | **45.576** | **124.867** |

**在预存archive已存在、相同GPU与模型的本轮新进程恢复中，LOAD比模板重建快10.247秒，约22.48%。** 两次LOAD均快于两次重建，方向在交错次序下保持一致。吞吐中位数相差约0.17%，未见有意义的稳态差距；各rank CUDA event replay中位数约LOAD 7.284–7.289ms、重建7.304–7.308ms。全部四臂各五轮64-token请求的输出与同一参考一致，每rank记录140次replay。

LOAD日志确认`mode=load`，每rank从归档解析64图，Foundry报告`Loaded 64 SGLang graphs`为0.313–0.317秒/ rank，框架decode图循环为1.875–1.896秒/ rank；四rank的通信恢复guard均确认3,354行注册、peer表非空、当前输入与归档匹配。以上为rank内部阶段，可能并行或重叠，不能四rank求和或从端到端墙钟直接相减。当前重建两臂各rank64图、完整模型capture计数0。没有Foundry fallback。

## 解释边界与证据

这回答的是**进程重启后已有完整SAVE archive时的LOAD恢复速度**。上一份三维基线把完整capture并SAVE计入启动，因此48–49秒不能当LOAD启动时间；本轮35.329秒才是该配置下的独立LOAD对照。SAVE可提前准备时，这个LOAD数据比SAVE时的启动对比更贴近用户提出的运行场景。模板重建仍有较小持久化依赖包的存储优势，详见[三维基线](2026-12-03-main-rebuild-baseline.md)，但本轮恢复时间未占优。

本轮沿用安装、JIT和文件系统缓存，不是清空缓存后的磁盘冷读；同一预存archive供两次LOAD使用。只比较固定Qwen3-32B BF16 TP4、H20、64图、batch1服务；未测不同模型、长时段分布、首个业务请求从Popen到完成或峰值内存。两轮交错可检验方向，不能给出通用性能排名。若以后优化恢复关键路径，应先分析当前重建的模型准备、算子参数生成和native建图与LOAD之间的墙钟差额；仅压缩归档体积不能自动缩短恢复。

有效分配为用户现有GPU4–7 reserve `r_dcc59fafd92c49deb3c1c14e15901693`（18:00–19:00北京时间）。18:05确认服务作业退出、GPU4–7进程为空；按用户约定保留reserve，未新增预约或claim。首次控制脚本因helper模块导入路径在启动GPU前失败，修正后四臂全部完成；失败日志一并保留。本地[证据包](../../experiments/results/h20-2026-12-03-load-restore/load-restore-evidence.tar.gz)820,888字节，SHA256 `e4614c7cc13a47f012b37a4458756342ea46fb1399733a9e284114b21f53c855`，76份结果、脚本与日志文件逐项SHA核验通过。原873MB archive留在服务器隔离目录，未复制或覆盖。实验结果另见本地`experiments/results/h20-2026-12-03-load-restore/evidence/analysis-summary.json`。
