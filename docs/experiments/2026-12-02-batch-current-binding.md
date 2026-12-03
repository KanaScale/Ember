# 当前调用记录批量绑定

基线为 `codex/rebuild-startup-preparation` 的57.406/57.209s current，对照capture/SAVE48.026s；固定Qwen3-32B BF16 TP4、64图、804bff74 Runtime和d8d9a04b SGLang入口。旧rank内准备约22s，其中operators和其余lowering/build各约10.5s。

假设：Framework已有带owner的当前局部调用记录，却先为每节点构造KernelVariant/Requirement/CurrentKernel/RecordOwner/Node、注册并查询，最后重组为相同native字节。改为一次消费成批记录，Runtime直接持有不可变section与函数表，可以省掉足够的Python对象和重复字段处理，使启动低于约48s。当前函数/参数仍由本rank实际调用提供，push参数来自当前gate，目标rank不读取自己的完整节点归档。

有界实施：新增opt-in批量producer；保留源记录覆盖、当前二进制身份、节点launch/属性、参数布局、push/pull注册、output/allocator及owner检查；Runtime原生parser和建图入口不变。静态push顺序用DAG线性传播验证，替代每相邻push单独全图遍历。一次构建后不再依赖可变Python记录，native持有section、函数与原始capture/comm资源。仅用于已禁止动态变更的独占准备窗口，不能外推任意并发更新。

先做CPU与旧producer字节等价、遗漏/重复/错误ABI/owner负例，再六边界、全64图逐图logits与308请求，最后同入口两轮current加近邻capture计时。启动边界Popen→health、h20单调时钟；稳态batch1五轮64token、同GPU4–7/通信/二进制。唯一主要变量为批量绑定接缝，不新增编译基线。任何输出差异立即停；同假设两次无新信息失败就改方案。预约不足600s启动+180s请求+120s清理不启动，reserve保留。

19:18六边界、19:20全64图通过：四rank逐图最大误差0、完整capture=0、3354行pull，308请求/18100token/26 EOS与参考一致。全64诊断启动56.114s；19:21净性能52.110s、124.551 token/s，仍未快于capture。第一版batch producer SHA eb6af5f2aee289f1617b3c27adea703ae50edff24d26da1153b1b3b332429dfa；原始运行在服务器batch-current-binding-20261202目录。隔离拷贝有一次无用packet.so路径缺失；实际attention路径直接使用当前wrapper，未依赖该文件，验收通过。

19:22单图graph26 CPU profile发现剩余重复：910次push owner检查/4555次tensor snapshot，129节点重复读取同一gate；配方身份重建调用24352次dataclass递归；attention调用在同准备阶段重复核同一owner。第二候选对同一禁止mutation的准备阶段合并这些owner检查，push一次消费整个当前packet tuple，并用固定schema序列化保持原语义hash。原始current函数和native入口不变。先验全部64图输出，再测净启动；不能把profile插桩耗时直接乘64宣称收益。

第二候选batch-owner-snapshot-20261202全64图/308请求通过，净启动50.028s、124.841 token/s。继续针对profile中的18次模块image拷贝/图和重复SHA计算：第三候选在明确禁止module unload/reload的rank准备阶段持有当前capture来源、共享同一当前模块的不可变image；每次函数/参数仍来自新局部调用。key含ops实例、当前module handle和library类型，scope隔离，准备结束清空；纯image内容身份采用有界缓存。不是跨进程handle缓存，也不替代native当前函数校验。新增epoch隔离/失败不入缓存CPU检查后复验全图，再测同入口。

第三候选全64图/308请求通过，实际1113次查询只拷贝51个当前模块image/rank；净启动49.027s、124.937 token/s。profile同时给出10341次view校验、4368次extent计算、4次结构摘要重序列化/图。第四候选把这些纯CPU描述结果纳入已有禁止mutation的每图准备阶段：首次完整计算、阶段内复用、退出清空，当前rank地址/代际/资源extent继续每次resolve检查。CPU负例明确资源变小仍拒绝、下一阶段描述变更重新计算。仍须全图验收与近邻capture对照，不用旧结果认领新版本。

第四候选全图正确，但49.468s；rank0 operators从7.361升至8.596s，四rank一致，未见该细粒度缓存的净收益。撤销view/extent/call校验的memoization，保留成本较大的结构摘要阶段复用。第五候选改来源边界：全文件字节已匹配合格manifest的SHA后，不再逐call生成相同JSON并重新计算嵌套身份；调用几何/ABI仍验证，实际当前地址仍resolve。CPU核对与旧parser产物完全相同，实际解析字节变化仍因根SHA拒绝。近邻capture两次51.313/48.062s，波动明显；最终必须交错复测，不能选最慢control报告收益。

第五候选 `batch-qualified-recipe-20261202` 全64图及308请求验收通过，52.072s为诊断启动。现在冻结Python/CUDA版本，按current→capture交错做三对净启动。已验证各候选约一分钟完成启动，最终纯性能运行将故障启动上限从600s缩为180s，另外保留300s请求/清理预算；只改变停止条件，计时仍Popen→health。任一路正确性失败立即停止，全部原始值保留，不按结果选慢基线。

测量审查：既有wait_ready默认每1s轮询health，接近持平时有约0–1s观测量化误差。三对冻结测量继续完成；另用独立runner、相同模型代码将两臂轮询统一设为50ms，补两对精测。不能混用不同轮询间隔当优化收益。新runner记录poll间隔与readiness helper源码SHA，启动边界仍是Popen→首次health200，并非改用更早的内部阶段时间。

三对1s轮询冻结结果：current 49.157/49.028/48.033s，capture 49.027/48.028/48.033s。中位数49.028对48.033s，尚未快于capture；相对上一轮current57.209/57.406s，中位数下降约14.4%。随后两对50ms精测使用120s启动故障上限+300s请求/清理预算，两臂完全相同；新任务只有在剩余预约覆盖此预算时启动。

## 最终结论

| 50ms同机health轮询 | 重建启动(s) | capture/SAVE启动(s) | 重建减对照(s) |
| --- | ---: | ---: | ---: |
| 第1对 | 47.998640 | 47.732706 | +0.265934 |
| 第2对 | 47.315375 | 46.775328 | +0.540047 |

重建已接近capture，**尚未实现启动快于capture**。两对精测重建仍慢0.27–0.54s；不把较早51.313s的慢控制组当作优势基线，也不把1s/50ms两个观测口径直接相减。相同旧1s口径下，本轮current中位数49.028s对上一轮约57.308s，缩短8.279s/14.4%。四轮精测吞吐为current124.911/124.890、capture124.915/125.130 token/s，稳态基本持平，不声称吞吐加速。

实现已经落在当前分支，未提交：批量绑定、当前通信packet批量消费及顺序检查、准备阶段共同owner复用、当前模块image共享、根SHA校验后的直接配方解析。撤销的细粒度验证缓存及其49.468s结果完整保留，不把未获益候选混入最终实现。

最终正确性：四rank各64图/72,131节点/3354行pull，逐图首次logits与六次边界切换最大误差0，完整模型capture=0；正常服务308请求/18,100token/26 EOS与参考一致。全部性能轮次5次64token输出与同一参考一致。69项相关CPU测试通过。模型仍是Qwen3-32B BF16 TP4、64 buckets，稳态统一batch1入口，Runtime SHA804bff74，SGLang性能入口d8d9a04b；输入文件、源码与二进制身份以各运行sources为准。

复评：继续减少便宜字段检查容易被缓存本身的成本抵消。下一步应针对剩余算子局部lowering/capture和逐节点Python/C++记录传递，设计Framework直接批量导出当前调用ABI与函数来源的入口，再做同版本模型对照；本轮未实现该后续机制，不预估其收益。保留目前已有收益的版本，停止本轮代码试改。

北京时间19:51:41调度器确认GPU4–7进程为空、没有本任务claim。用户当晚18–20及次日11–14两份reserve均保留，没有取消。原始结果、源码快照与无收益候选保留在服务器五个batch-*隔离目录；本地证据包的核验记录见下文。

## 证据落盘

本地目录 `experiments/results/h20-2026-12-02-batch-current-binding/` 已取回23次运行的summary、逐rank结果、服务请求、日志、profile、全部候选Python源码及最终合格输入包。压缩包SHA256为 `d80e13d6fd23e3e5a5330a797922fc7c2e9a9670325d6d0707018830c8514951`，11,822,932字节；1172个归档文件逐项SHA核验通过。完整SAVE大归档仍留服务器，未删改。

`analysis-summary.json` 从原始回执计算汇总；`implementation.diff` 对比本轮起点prepared-descriptors与最终实现，`local-source-hashes.json` 核对本地19份实现文件与实测快照一致。精测native GPU replay各rank中位数约7.304–7.311ms、CPU enqueue约86–92us，稳态与capture基本一致。根HEAD不是完整进度，所有实现仍为当前分支未提交成果。

本轮停止于已验证版本：剩余20:00前预约已不足新的机制变更所需600s启动+180s全模型请求+120s清理验收预算，未再启动新候选。后续重新查询GPU4–7，继续保留用户reserve。
