# 压缩图产物与异步恢复准备：实验计划

## 目标与机制

在线模板重建相对已有完整archive的LOAD慢约10.25秒；本轮阶段计时显示每rank算子约3.4秒、其余图准备约4.9秒。若将rank专属图的构建移至可提前执行的准备阶段，部署时持久化压缩完整archive，启动时并行解包与模型初始化、在Foundry首次读取archive前等待身份回执，理论上可获得接近直接LOAD的Popen→health墙钟。此机制**不是在线从共享模板独立重建**：用rank专属缓存换取恢复速度，须同时报告存储/迁移代价和回退条件。

来自已验证SAVE的541文件/873,042,910逻辑字节，用zstd level3打包后为45,300,550字节；同设置的共享模板assets为3,740,285字节，二者不是相同内容，压缩包仍相差约12倍。上面的压缩比只证明可存储体积，不证明启动收益。原SAVE archive和SGLang/Foundry二进制保持不变，候选在隔离overlay增加可选LOAD前ready门，CPU stager验证固定包SHA、解包清单数量/总字节后原子发布。无候选环境变量时同一overlay走原LOAD。

## 可证伪实验

- 固定Qwen3-32B BF16 TP4、64 decode buckets、H20 GPU0–3、Custom AllReduce、同一二进制/模型/服务入口/请求参考。主要变量为直接已解包LOAD还是启动时从压缩包异步解包再LOAD；模板在线重建两轮作为第三参照。
- 服务启动计时从启动stager前的服务器单调时钟起，至50ms轮询`/health`；包含解包、等待和所有rank恢复。stager receipt单独记时间。每臂五次64-token请求核输出，LOAD guard和四rank64图必通过。
- 顺序direct→staged→staged→direct→current→current。先验正确性，再比较direct/staged墙钟中位数与current。若staged无法恢复正确图、包身份不匹配或与direct相比仍有明显净惩罚，停止该实现，记录根因。
- 此候选达到LOAD速度，也只能称**提前物化的rank专属缓存**获得恢复收益；不将其算作共享模板在线重建的收益。压缩包需对应固定模型、版本和设备配置，部署阶段准备时间、峰值磁盘与解包峰值另计。

使用用户2026-12-03 20:00–23:00北京时间有效GPU0–3 reserve `r_0c70802fe4674a34937157a188438088`；结束仅清理本任务作业，保留用户reserve。原始证据位于服务器独立目录`/home/kanascale/Ember/experiments/runs/compact-load-20261203/`。

## 验证结果（2026-12-03 20:30）

固定SGLang `b8eab207d843333be3a5a6739678dd59fe47e89a`、Foundry ops SHA256 `804bff74b7f66c7f650fbea24009864744c62f0f6aebeb3563e39b0b5e69a2f8`、CUDA hook `5e7af2e883c4ba936debce07c6fbd8383f4c98d710a320e24ac0fde917272c00`，使用同一新增ready门overlay；direct不设置该门，staged设置。两轮direct与两轮staged均在四rank恢复各64图，TP4 LOAD guard各3354行、peer状态通过；每臂五次64-token请求的输出与固定参考一致。两轮current也均完成四rank64图、完整模型capture=0及相同服务输出。计时均为服务器Popen前启动stager→health，50ms轮询；direct和current没有stager。没有从Windows SSE到达间隔估计服务时间。

| 路径 | 启动两轮 / s | 中位数 / s | 同机batch1吞吐 / token/s |
| --- | --- | ---: | --- |
| 已解包直接LOAD | 35.816、35.815 | **35.816** | 125.347、125.577 |
| 压缩包异步解包再LOAD | 35.616、35.861 | **35.739** | 125.315、125.593 |
| 共享模板在线重建 | 46.531、46.498 | **46.515** | 125.540、125.443 |

两次stager分别耗时0.895、0.876秒，已包含在上述启动计时中；archive SHA256 `e752cd3ca9baca5bcfb4186496f996b0431978449fd81e9081067fadce9181c4`，解包后仍为541文件/873,042,910逻辑字节。staged与direct的中位数差为-0.077秒（0.21%），处于轮间波动，不宣称压缩包比直接LOAD更快。两者可以视为本配置下启动基本持平；在线模板重建仍慢约10.78秒。上述吞吐约125 token/s，未见明确差异。

**架构结论：**若允许在部署前产生rank专属缓存，Ember可以保留可移植的共享模板，同时额外发布压缩的完整执行缓存；启动时CPU解包与模型初始化重叠，Runtime在首次读档案前等身份回执，走已验证LOAD恢复。该缓存能达到LOAD级恢复速度，但启动时实际消费的是完整rank专属archive，**不是共享模板在线独立重建**。完整缓存压缩后45.30MB，共享模板assets同codec为3.74MB（约12.11倍）；解包后磁盘瞬时需要约873MB，加压缩包约45MB。模板在线路径依然保留为无缓存时的通用回退，其性能缺口没有被解决。缓存身份与模型/Runtime/GPU配置绑定；不同模型、编译版本、拓扑及动态更新需要重新物化并验收。

实现入口为[CPU异步解包与原子发布](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/stage_compact_archive.py)、[固定LOAD实验runner](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/run_compact_archive_load.py)和[Foundry可选ready门补丁](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/overlays/compact-load/hooks.patch)。补丁对冻结overlay的dry-run应用通过；小包往返及错误SHA拒绝的CPU检查通过。补丁未修改外部fork或主线默认运行路径。原始71文件、逐文件SHA及包身份收录在本地`experiments/results/h20-2026-12-03-compact-load/evidence.tar.gz`（SHA256 `a95c221b5829ca2acb51d2aa28705bff2a5f4862c158256451ac59cbe569e417`），72项manifest条目在本地解包后逐项通过；服务器保留45MB压缩包及隔离源码，临时解包副本已清理，用户reserve保持不变。
