# 物理预算接纳与按组回收前缀

在在途前缀去重、紧凑分配和弹性KV主线上累计实现两个方向。Qwen3-32B TP4/C64单轮LOAD冷批吞吐+10.10%、再次访问+59.69%，抢占全部消除；设备预算接纳已获得模型收益，按物理组回收已通过正确性但内容保留收益不稳定。105项CPU、新旧SAVE/LOAD及跨版本完整输出通过。

## 实现

- `device_memory_budget_mib`：准备后统计各rank非KV实际占用，按最紧rank及schema slab粒度绑定共同KV预算；固定VA按batch/context需求预留，物理页仍按需提交。默认0，沿用原行为。
- 请求接纳：计算最大页需求，扣除已完成共享整页；预算不足的请求等待，空闲池限制存活物理组数。原prefix刷新、去重、COW与serial-worker完成域保持同一执行路径。
- 物理组回收：检查组内所有活页、缓存引用、请求/COW pin及树依赖；优先逐出能够释放整块slab的冷缓存，必要时用LRU叶回收解除依赖。`trim_kv_cache(target_mib=...)`支持保留部分prefix的定量回收。
- 持久化：预算选项与扩大的虚拟容量进入原归档合同；物理额度在当前进程准备后重新绑定，固定图地址不变，开启此功能需新SAVE。

## 验证配置

假设：原4993逻辑页限制引起C64压力下的抢占和缓存淘汰；扩大VA并用物理预算接纳可减少重复prefill。Qwen3-32B、TP4、GPU4–7、context4096、C64、64种首token不同的2048-token输入、每请求输出32token；chunk128，原workspace/自动KV/fastpath/elastic/紧凑分配/前缀去重全部保留。

基线为上一轮去重冻结版本；候选配置每卡设备预算24576 MiB、16385虚拟页。两组分别一次新SAVE和一次LOAD；每次先单请求预热并清缓存，然后一次冷批与同批再次访问。吞吐为服务器单调时钟包围`generate_many`的2048输出token/整批秒数；GPU工作在原RPC完成边界结束。回收和再次扩容独立于吞吐计时。

## 核心数据

以下为单次LOAD结果，四卡物理KV容量一致：

| 指标 | 原去重版本 | 累计预算版本 |
| --- | ---: | ---: |
| 冷批吞吐（输出token/s） | 55.454 | 61.052（+10.10%） |
| 再次访问吞吐（输出token/s） | 117.217 | 187.180（+59.69%） |
| 冷批实际prefill token | 151798 | 131072（−13.65%） |
| 再次访问实际prefill token | 59998 | 18096（−69.84%） |
| 冷批 / 再次访问抢占次数 | 104 / 24 | 0 / 0 |
| 再次访问prefix命中token | 79266 | 112976 |
| 请求后物理KV（MiB/卡） | 5024 | 7680 |
| 请求后NVML（MiB/卡） | 21909 | 24565–24567 |
| 进程启动（秒，启动子进程至全组Ready） | 18.292 | 18.614 |

预算从准备后非KV占用换算为240个32 MiB组；候选冷批/再次访问有626/56次接纳延后判定，原抢占重算消失。虚拟页4993→16385并不一次性提交全部物理内存。新增吞吐收益来自预算允许的更大KV工作集、接纳约束和更多已完成前缀保留；两版都有在途去重，此轮两个计时阶段的直接整组回收计数均为0，不能将吞吐增量归给整组回收。

候选idle目标回收将KV从7680降至1024 MiB/卡，NVML从24565–24567降至17909–17911 MiB/卡，真实释放6656 MiB/卡。随后再次生成完整32token与原输出一致；全清后只保留32 MiB的group0，NVML16917–16919 MiB/卡。

同一实际缓存快照回收到32个组，对照结果如下；CPU选组耗时独立于上述吞吐计时：

| 缓存快照 | 按组逐出节点 / LRU逐出节点 | 按组 / LRU耗时 |
| --- | ---: | ---: |
| SAVE，准备后额度241组 | 7091 / 7402（少311） | 185.0 / 13.0 ms |
| LOAD，准备后额度240组 | 7425 / 7402（多23） | 218.3 / 14.7 ms |

预算按每次准备后的实际占用重新绑定，SAVE与LOAD相差一组；其内容分布改变后，当前按组评分没有稳定胜过LRU。保留目标回收接口、组引用资格及原LRU路径，后续优化优先降低选组扫描成本并改进内容保留评分。SAVE冷批/再次访问吞吐57.056→61.367、118.908→205.338 token/s，趋势与LOAD一致。

四组全部64×32输出、冷/再次访问、新旧版本及SAVE/LOAD逐token一致；候选回收后再生成一致，LOAD所有rank零capture。实验结束本任务GPU进程为空，GPU4–7的北京15:00–18:00有效预约与20:00–22:00后续预约均保留，未新建claim。

## 证据

- 实现：`capacity_plan.py`、`kv_page_pool.py`、`kv_cache.py`、`prefix_cache.py`、`scheduler.py`、`tp_contract.py`、`tp_worker.py`、`tp_engine.py`、`cli.py`。
- CPU：服务器105项通过，本地48项中47通过、1项因缺Torch跳过；覆盖物理额度、共享页接纳、COW、未发布活页和按组回收。定向pin场景释放同一slab，按组回收逐出1节点，LRU逐出3节点。
- 服务器：`/home/kanascale/Ember/experiments/runs/memory-budget-20261206/`；驱动`run_prefix_refresh_validation.py --model-check memory_budget_model_check.py`。
- 本地原始证据：`experiments/results/memory-budget-20261206/evidence/`中的`comparison.json`、`commands.json`、各组`summary.json`及worker日志；完整结果包`evidence.tar.gz`。计时、输出及资源指标均在h20同机采集。
- 候选源码：`experiments/results/memory-budget-20261206/source-v3.tar.gz`，SHA256 `b5bc6e35b9cfb8c4ef92990ac171cc9ea9fbf8ffd11a21825c6cd70aa6fe910b`；基线`prefix-dedup-20261206/source`，Runtime沿用`restore-native-pipeline-20261204/runtime-v4`，各文件哈希记录于`identity.json`。
- 首次v2实验在基线SAVE期间主动停止以补齐“未发布活页也保活物理组”的判定，记录保留于`interrupted-v2/`，不计入性能结果。

适用说明：单轮固定配置只用于观察趋势，预算入口默认0、启用需新SAVE；本轮允许候选使用更多KV，并非等物理容量消融，也未重测SGLang。物理预算约束KV slab，设备总预算按准备时CUDA实占换算，后续非KV分配和NVML计量口径仍可能变化：SAVE请求后NVML24601–24603 MiB，最多高于24576 MiB配置27 MiB，不能把该配置当作NVML总量硬上限。当前组回收比LRU耗费更多CPU且内容保留收益不稳定；其他模型、配置及公平性不外推。
