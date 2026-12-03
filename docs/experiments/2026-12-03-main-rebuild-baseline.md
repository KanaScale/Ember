# main 模板重建：启动、吞吐与持久化体积

## 结果

2026-12-03，固定Qwen3-32B BF16 TP4、H20 GPU4–7、64张decode图。三组交错对照表明：**当前重建未取得启动收益，吞吐基本持平；共享图资产明显小于四rank完整SAVE。** 对照为完整capture/SAVE，不是LOAD。以下MB均为1,000,000字节。

| 维度 | 完整capture/SAVE | 当前rank模板重建 | 差异 |
| --- | ---: | ---: | ---: |
| 新进程启动，中位数 | 59.651 s | 61.173 s | 重建慢1.522 s，+2.55% |
| 同机服务吞吐，中位数 | 124.413 token/s | 124.365 token/s | −0.038%，基本持平 |
| 所需持久化图资产 | 873.043 MB | 140.129 MB | −83.95% |

启动、吞吐逐轮原始结果：

| 组 | 执行顺序 | capture启动 | 重建启动 | capture吞吐 | 重建吞吐 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | capture→重建 | 63.064 s | 59.622 s | 124.170 | 124.365 |
| 2 | 重建→capture | 59.651 s | 61.899 s | 124.413 | 124.711 |
| 3 | capture→重建 | 57.675 s | 61.173 s | 124.962 | 124.217 |

第一组重建更快，后两组更慢；不删慢轮次，不沿用上一轮4.88%的收益结论。CUDA event测得两边batch1 GPU replay都约7.30ms，与吞吐基本持平一致。启动统计含模型加载及服务启动；文件系统/编译缓存未清空，属于新进程启动，不能称磁盘冷缓存启动。四rank并行墙钟不相加。

## 持久化统计边界

完整SAVE每轮541个文件，逻辑字节873,042,654 / 873,042,910 / 873,042,654；包含四rank共256份二进制图。中位数分类：

| 内容 | 完整SAVE | 重建共享资产 |
| --- | ---: | ---: |
| `.cugraph` | 216,042,816 B | 54,010,704 B |
| JSON描述／配方／元数据 | 617,710,470 B | 86,098,432 B |
| 模块`.img` | 38,072,192 B | 从共同安装环境取得，不在共享包另存 |
| `.txt` | 1,217,176 B | 0 |
| 外部共同layout | 已在SAVE元数据内 | 16,233 B |
| 重建启动新增archive | — | 3,700 B |

重建总计为**共享assets 140,109,136 B + layout 16,233 B + 本轮SAVE目录新增3,700 B = 140,129,069 B**。共享包只计一次，不因四个rank读取而乘四。新增目录仅5份JSON，不包含最终重建图；不能据此报告“archive只有3.7 KB”。共享包来自先前代表SAVE及调用配方导出，不是本轮启动自动产生的全新模板包。它仍含代表rank的完整`.cugraph`文件作为结构来源，尚非最小纯DAG编码。

`.cugraph`本身恰为四份降到一份，减少75%；总资产减少83.95%还包含JSON格式差异、诊断文件与模块持久化策略差异，不能全部归功于跨rank结构去重。上述为图相关文件占用，不是GPU显存或进程RSS；模型权重、共同安装的软件/算子二进制不计入。首次代表SAVE和配方生成成本未包含在重建启动计时。

## 正确性与证据

新验收完成四rank各64图、各72,131节点，完整模型capture调用均为0，逐图logits最大误差0；六次边界切换和308请求/18,100 token/26 EOS与参考一致。六个性能作业的五轮服务输出均匹配参考，非代表rank无需自己的完整节点archive。吞吐只覆盖共同batch1入口，不宣称多并发全bucket吞吐排名。

本地证据目录`experiments/results/h20-2026-12-03-main-baseline/`：`analysis-summary.json`、各轮`summary.json`及`archive-inventory.json`、共享资产逐文件清单、源码指纹和日志。完整证据包SHA256 `b03a20c7e60cf405fa64a87bca23f5d1a5b5e0f2e636b4012f142b5ad95dcf29`，2,029,435字节，340文件逐项SHA核验；大型原始SAVE留在服务器对应results目录，包内保留每个文件的大小和SHA。本轮所有GPU作业已退出，scheduler确认GPU4–7为空，现有reserve保留，未创建claim。

这份报告完成任务1。下一阶段应在新分支降低参数生产和局部capture的串行成本；不能以本轮体积优势替代尚未取得的启动收益。

## 实验计划

冻结主仓库`3d8aee6`。主变量为图生成方式：完整capture/SAVE，对比当前rank独立重建（early来源CPU子进程，操作数预取关闭，批量绑定与binary catalog开启）。固定Qwen3-32B BF16 TP4、GPU4–7、64 buckets、共同Custom AllReduce、Framework/Runtime二进制与服务入口。对照不是LOAD。源码冻结在独立运行目录，不覆盖服务器dirty工作区。

可证伪假设：当前重建路径在该配置减少启动成本，稳态吞吐保持相近，共享持久化输入小于四rank完整SAVE。先重新完成四rank64图及308请求验收，再按capture/current、current/capture、capture/current交错三组；不删慢轮次。启动为服务器单调时钟Popen到health，轮询50ms；吞吐沿用同机batch1公共入口、每轮五次64-token请求，输出须匹配参考。它不代表多并发全bucket峰值吞吐。

持久化统计在作业退出后进行，按文件逻辑字节计数并保留逐文件SHA；不以压缩比例或符号链接inode大小代替实际资产。完整SAVE计全部四rank输出，并单列cugraph/JSON/其余文件。重建计现有共享assets实际文件及外部layout、运行新增archive，另列来源manifest所需输入。模型权重与共用软件环境不纳入两边图archive；重建依赖的算子二进制仍由共用安装提供。重建消费既有代表SAVE派生资产，本次启动计时不含首次模板生产成本，不把资产包当作本次自动SAVE产物。

停止条件：正确性或版本失败立即停止；剩余预约不足时不启动新作业。GPU使用现有预约`r_f4075578fd6041a788439fefecc12111`（北京时间11:00–14:00），结束清理作业、保留reserve。任务1报告完成后再开分支实施任务2。

## 实际版本与环境

服务器目录`experiments/runs/main-baseline-20261203`；主仓库188份Python源码由main按字节部署并记录SHA。SGLang沿用commit `b8eab207d843333be3a5a6739678dd59fe47e89a`及前轮已记录的ModelRunner/loader hook；Foundry ops SHA `804bff74b7f66c7f650fbea24009864744c62f0f6aebeb3563e39b0b5e69a2f8`，未重新编译或升级。重建开启`--source-preparation early --source-process --batch-binding --binary-catalog --captured-push-function`，不启用operand-prefetch。两臂共用同一Framework源码和入口适配。

首次`validate-current`部署遗漏固定环境入口转接，触发`EMBER_GRAPH63_ATTENTION_OFFSETS`缺失，在模型就绪前退出。原因是固定fork调用`graph63_live_owner_probe.run`，合格运行目录使用两行转接到`graph62_current_operator_probe.run`，main的同名文件仍为早期资源诊断。恢复该已存在的入口overlay后新建`validate-current-fixed`重新验收；原失败保留，不纳入性能结果。`entry-adapter.json`记录main原文与实际overlay的SHA。其余main与前轮快照的差异仅文档/包说明；本次报告仍以实际运行SHA和完整新验收为准，不能只用main commit复现整个外部环境。
