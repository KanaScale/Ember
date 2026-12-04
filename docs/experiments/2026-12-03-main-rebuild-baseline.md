# 当前模板重建：启动、吞吐与持久化体积

2026-12-03，基于main `3d8aee6`的现有实现，比较各rank模板重建与完整capture/SAVE的启动时间、吞吐和持久化图资产。固定Qwen3-32B BF16 TP4、H20 GPU4–7及64张decode图；`codex/explicit-launch-descriptors`的新机制不参与本实验。

## 结果

两组完整交错对照完成，全部服务输出匹配固定参考。MB为1,000,000字节。

| 维度 | 完整capture/SAVE | 现有模板重建 | 本轮差异 |
| --- | ---: | ---: | ---: |
| 新进程启动中位数 | 49.424 s | 45.877 s | 重建快3.548 s，7.18% |
| 同机服务吞吐中位数 | 125.283 token/s | 125.054 token/s | −0.183%，基本持平 |
| 所需完整持久化图资产 | 873.043 MB | 140.129 MB | −83.95% |
| 其中纯`.cugraph` | 216.043 MB | 54.011 MB | −75.00% |

逐次数据全部保留：

| 顺序 | 作业 | 启动 | 吞吐 |
| --- | --- | ---: | ---: |
| 1 | capture-1 | 51.393 s | 125.385 token/s |
| 2 | current-1 | 45.860 s | 125.071 token/s |
| 3 | current-2 | 45.893 s | 125.037 token/s |
| 4 | capture-2 | 47.456 s | 125.181 token/s |

两组分别快5.532秒和1.563秒，启动收益幅度存在波动。当前结论限于这两组固定配置测量，跨时段稳定收益仍未证明；外部CPU/I/O负载和缓存状态的贡献未单独计量。四rank的CUDA event replay约7.297–7.310ms，与稳态吞吐基本持平一致。

## 计划与计量边界

可证伪假设：固定Qwen3-32B BF16 TP4、H20 GPU4–7、64 decode buckets及共同Custom AllReduce，现有重建比完整capture/SAVE启动更快、吞吐相当、持久化图资产更少。主变量是图生产方式；重建使用early来源CPU子进程、batch binding、binary catalog及captured push，不开operand prefetch。

服务器单调时钟计`Popen→/health`，50ms轮询；同机共同batch1服务入口，concurrency1，每作业五次64-token请求并与固定参考匹配。另核四rank各64图和完整capture计数。既有同字节全64图logits/308请求验证作为版本准入依据，性能作业另外核验服务输出，计时路径不插入逐图logits比较。

对照是**完整capture并SAVE**，不是LOAD。启动复用安装、编译及文件系统缓存，属于新进程启动，不代表磁盘冷缓存启动。按capture→重建、重建→capture完成两组交错对照，每次启动预留90秒启动上限和300秒服务/清理预算。

193份冻结Python文件、固定Framework入口shim及外部二进制均记录实际SHA；实验使用独立运行目录，未覆盖服务器工作区。

Archive按逻辑文件字节统计，保留逐文件SHA，区别三项：本次SAVE写出目录、纯`.cugraph`字节、重建完整依赖包（共享assets只计一次，另加外部layout及本次新元数据）。已有代表SAVE派生资产的首次生成成本不包含在重建启动内；不能把重建新写出的几KB当作全部archive。模型权重和两边共同安装软件不计入图文件体积，模块镜像与诊断JSON的差异单列。

## 本轮SAVE及完整依赖资产

| 项目 | 完整capture/SAVE | 模板重建 |
| --- | ---: | ---: |
| 本次新写出archive | 873,042,910 / 873,042,398 B，均541文件 | 每次3,700 B，5文件 |
| 纯二进制图 | 216,042,816 B，四rank共256图 | 54,010,704 B，已有共享64图 |
| JSON | 中位数617,710,470 B | 已有共享86,098,432 B，另加上述新元数据 |
| 模块`.img` | 38,072,192 B | 使用共同安装环境中的当前模块 |
| 文本诊断 | 1,217,176 B | 0 |
| 外部layout | 在SAVE元数据内 | 16,233 B |

重建完整依赖资产为140,109,136 + 16,233 + 3,700 = **140,129,069 B**。其本次SAVE目录没有保存重建后的完整节点图，主要包含元数据；真正的结构来源和调用配方来自已有共享资产。纯`.cugraph`从四份降为一份，才是直接的75%跨rank去重；总资产83.95%的差异还包括JSON/诊断格式和模块持久化策略，不能都称为模板结构压缩收益。这些是磁盘逻辑字节，不是显存、RAM或压缩包大小。

## 验证、版本与证据

两个current作业均完成四rank各64图，完整模型capture次数均为0；四个作业各五次服务输出均匹配参考。它们的计时路径不插入逐图logits比较。全64图logits及308请求的版本准入依据为`validate-current-fixed`，对应同字节runtime；其完整模型capture次数为0，逐图logits最大误差为0，308请求/18,100 token/26 EOS与参考一致。

沿用SGLang `b8eab207d843333be3a5a6739678dd59fe47e89a`及已记录Framework hook/入口转接；Foundry ops SHA256 `804bff74b7f66c7f650fbea24009864744c62f0f6aebeb3563e39b0b5e69a2f8`，CUDA hook SHA256 `5e7af2e883c4ba936debce07c6fbd8383f4c98d710a320e24ac0fde917272c00`。193份实际Python源码指纹在`source-hashes.json`，入口shim在`entry-adapter.json`；不能仅凭main commit复现外部fork/overlay。

[原始证据目录](../../experiments/results/h20-2026-12-03-main-baseline-redo/)包含统计、清单及[完整证据包](../../experiments/results/h20-2026-12-03-main-baseline-redo/main-baseline-redo-evidence.tar.gz)。证据包为1,181,945字节，SHA256 `8524f18b392091947e83766cab860d17a3a1f521fbe8d95e01eacdca17a5065b`，278个文件逐项SHA核验通过。大型原始archive保留在服务器各作业目录，包内保存完整逐文件大小/SHA。

实验完成后所有GPU作业已清理，scheduler观测新鲜且GPU4–7进程为空。用户reserve保留，本轮未创建claim。
