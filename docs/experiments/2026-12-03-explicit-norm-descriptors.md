# 当前编译器产物直接生成 norm 参数

任务1基线完成后创建`codex/explicit-launch-descriptors`，基于`773eac2`。可证伪假设：让实际FlashInfer后端在同一kernel选择与参数打包代码中导出描述，代替每图129个norm调用的局部capture，可减少启动工作且保持同一模型输出。首切片为RMSNorm/fused-add-RMSNorm，后端接口接受dtype、batch、hidden、stride和epsilon，不包含Graph编号、层数或固定地址；现有模型适配层仍限定已合格配方。

最终CuTe实现：Framework从当前编译对象核对compact tensor ABI，按当前weight/activation地址、batch和epsilon构造参数；通过编译器自身的初始化/加载入口物化private CUDA library并取得当前kernel。Runtime检查函数ABI、模板launch与owner，消费既有批量图入口。每rank跨64图复用两类norm函数准备，省去norm tensor view、warmup执行、局部capture及参数回读；其他算子路径保持不变。模块、当前arena和权重由产物持有。

验收顺序为CPU绑定及owner检查、四rank全部64图/logits/六边界/308请求、同机交错启动及吞吐。性能口径为热编译缓存下的新进程启动，不是清空编译/文件缓存后的首次冷启动。正确性失败先定位；同假设两次无新信息失败停止。本轮GPU0–3实验完成后按用户要求停止，不追加实验或预约。

## 实际机制与计划修正

后端导出是与正常执行共享同一CUDA函数体、dispatch及参数构造的分支，不是Python抄写kernel名称/ABI。输入为当前dtype、batch、width、stride、epsilon和PDL选择；输出当前CUDA library kernel、grid/block/shared-memory、标量字节和资源槽角色。Framework提供当前arena/weight地址和模型norm模块的epsilon；Runtime核ABI、当前image身份并持有模块、arena、模型权重及标量owner。每rank跨64图复用后端描述及函数/image查询；参数地址仍逐图绑定。

审查原模板后发现，它实际使用FlashInfer **CuTe DSL** norm，不是CUDA norm fallback。两者每个调用仍对应一个节点，但launch形状和函数属性不同。因此新增显式owner的`current_launch`契约：当前producer允许用实际后端的launch/function attributes生成native节点，模板继续提供节点ID、依赖边及节点属性。不修改原模板、不改变通信gate的来源身份。普通owner默认仍要求旧配置完全一致；当前配置需通过数值范围和函数身份校验。

早期CUDA候选曾计划比较原CuTe、CUDA局部capture、CUDA直接描述符三臂；CUDA候选未通过原token验收，该性能计划已取消。最终实际比较的是原CuTe局部capture重建、原CuTe直接参数重建、完整capture/SAVE，详见文末结果。

## 已定位的失败

1. `validate-direct`：ABI句柄可查询，但镜像查找失败。原导出的是CUfunction，而JIT实际按CUDA library注册；改为`cudaGetKernel`及library身份，v2模块重新编译27.641秒（独立于启动计时）。
2. `validate-direct-v2`：错误地把流launch的PDL开关与节点扩展位比较。实际129个norm节点扩展位均零，但相关依赖含129条`(1,0,1)` PDL边。修正为核后端选择并保留原依赖/节点属性。
3. `validate-direct-v3`：模板配置不匹配。轻量诊断发现batch64 RMSNorm旧配置`(128,1,1,32,1,1,20496)`，CUDA当前配置`(32,20,1,64,1,1,80)`；根因是CuTe/CUDA后端不同。由此补上当前launch契约并显式选择实验后端，未继续盲重试旧配置。

最初ABI smoke还暴露了默认CuTe选择和wire几何顺序问题；修正后CUDA模块BF16/FP16 × width1024/5120/8192 × 两种norm共12组，包含strided输入，当前描述符与同模块实际capture的函数、几何和参数字节逐项相同。这证明的是CUDA后端自身一致性，不是旧CuTe模板适配。13项相关CPU检查通过，包括默认拒绝launch差异、显式owner使用当前launch且保持DAG、资源槽绑定与ABI边界。

## 验收与性能

CUDA候选`validate-direct-v4`完成四rank各64图、逐图logits相对当前CUDA eager误差0，但308请求中77个code-b38/b39请求的token与原CuTe参考不同；请求形状、结束原因及其他字段相同。它没有通过原验收标准，三臂性能序列在门槛处停止，没有用改变参考结果的方法放行。

随后转向原CuTe内核：从当前编译对象的host IR验证compact tensor ABI（pointer + int64动态行数），从实际后端配置对象取得线程/每block行数/shared memory，以当前Framework指针、batch和epsilon构造参数。只支持明确识别的compact ABI及cluster=1，不按槽大小猜复合结构，也不读取旧归档参数。

`validate-cute-v1`在旧`ops.find_current_functions`遍历全局模块时SIGSEGV；该路径停止。CuTe实际编译对象提供`cuda_init`/`cuda_load_to_device`、kernel符号及当前cubin，v2改为调用这两个同源host入口直接物化private CUDA library、按该library查询kernel，并由owner持有/释放。它不需要全局函数扫描、warmup kernel或局部capture。原CuTe kernel不变，owner仍要求当前launch与既有模板匹配。

**`validate-cute-v2`通过**四rank各64图、各72,131节点，完整capture=0、norm局部capture=0，逐图logits误差0；308请求/18,100 token/26 EOS与原参考完全相同。各rank全部norm描述/绑定累计约0.784–0.797秒；这不是端到端收益，也不与旧capture的局部计时直接相减。

早期GPU4–7窗口只完成CuTe v2正确性验收和单个原重建计时，不用它计算候选收益。下文GPU0–3的三组同期实验已经完成，结论是新机制没有取得相对原重建的净启动收益。[现有实现基线实验](2026-12-03-main-rebuild-baseline.md)使用独立main实现，不含本分支改动，两份报告不混算。

## 实现范围

本轮首切片覆盖RMSNorm/fused-add-RMSNorm，目标是消除每rank64次norm局部capture及8,256次captured norm调用；其他算子仍有现有局部capture。CUDA后端支持不同dtype/width/stride，但切换后未通过原token验收，不能推荐。CuTe候选保留原内核，当前仅接通compact ABI、cluster=1；全模型适配仍使用固定Qwen3-32B配方及activation布局，未证明任意模型、后端或动态图通用。下一步推广应以其他实际后端的同源描述出口为单位，不再假设模板中的旧launch常量可以通用。

## 早期候选证据

本地`experiments/results/h20-2026-12-03-explicit-norm/explicit-norm-paused-evidence.tar.gz`：2,398,842字节，SHA256 `f605c97732636d132ab0415a4dd519825667412b5f953c874e9f0af966e28d20`，382文件逐项核验通过；最终8份运行源码与本地一致。内含CUDA/CuTe失败记录、v2成功验收、旧候选源码包和当前实现。实验CUDA模块so SHA256 `fdd623282120a926b54aef3f114b2aa3e0aea5ed138f39a6938d727538ea346e`，v2编译27.641秒；最终CuTe候选不使用该模块。服务器目录`experiments/runs/explicit-norm-20261203`保留，未覆盖主工作区或旧基线。

## CuTe候选性能验证计划（2026-12-03下午）

用户指示继续，并指定本次使用GPU0–3。固定已验收CuTe v2字节、原CuTe设备内核、Qwen3-32B BF16 TP4及64 buckets。先在本组GPU完成全64图/六边界/308请求验证，再三组交错比较原重建、CuTe直接参数重建、完整capture/SAVE；不将GPU4–7上的旧计时当作本次对照。

主要假设是：省去每rank64次norm局部capture及对应warmup/view/readback，可以降低服务器Popen→health墙钟，吞吐保持相近。原重建与候选唯一开关为`EMBER_CUTE_NORM_DESCRIPTOR`；capture/SAVE作为完整启动参照。采用同一Framework/Runtime、50ms就绪轮询、共同batch1服务入口，每作业五轮64-token请求；正确性要求与现有参考完全匹配。首次编译不纳入热编译缓存的新进程启动计时；每次记录版本、源码SHA及当前图覆盖。

申请有效GPU0–3 claim后由单个序列作业持有，子作业完成只清理进程，整组结束/失败/取消时由序列释放claim；保留用户reserve。任一正确性或版本失败停止性能序列；若初组三组没有一致净收益，只依据诊断中新的成本证据决定调整，不反复重复同一假设。

## GPU0–3最终结果与判断

2026-12-03 15:12–15:22，北京时间，三组顺序分别为original/cute/capture、cute/capture/original、capture/original/cute。下表吞吐是各次共同batch1服务五轮结果的中位数；启动为服务器单调时钟Popen→health，50ms轮询，覆盖四rank并行启动、全部64图准备和服务就绪。capture臂为完整capture/SAVE，不是LOAD。

| 组 | 路径 | 启动（秒） | 吞吐（token/s） |
| --- | --- | ---: | ---: |
| 1 | 原重建 original | 51.512 | 124.950 |
| 1 | CuTe直接参数 cute | 47.143 | 124.711 |
| 1 | 完整capture/SAVE | 48.452 | 125.450 |
| 2 | 原重建 original | 46.782 | 124.454 |
| 2 | CuTe直接参数 cute | 47.024 | 125.093 |
| 2 | 完整capture/SAVE | 48.351 | 125.175 |
| 3 | 原重建 original | 46.737 | 125.393 |
| 3 | CuTe直接参数 cute | 46.751 | 124.633 |
| 3 | 完整capture/SAVE | 47.731 | 125.665 |
| 中位数 | 原重建 original | **46.782** | **124.950** |
| 中位数 | CuTe直接参数 cute | **47.024** | **124.711** |
| 中位数 | 完整capture/SAVE | **48.351** | **125.450** |

**相对原重建：候选中位数慢0.242秒（0.52%），没有证明新机制带来净启动收益。** 第一组快4.370秒，但第二/三组分别慢0.242/0.015秒；保留第一组原始结果，不把该组较慢的original启动当作可稳定省下的成本，也不任意剔除它。吞吐中位数低0.19%，没有吞吐增益。

相对完整capture/SAVE，候选中位数快1.327秒（2.75%），各组分别快1.309/1.327/0.980秒；吞吐低0.59%，CUDA event replay各rank各轮中位数约7.270–7.280ms。这支持本固定配置下的重建路径快于capture，但不能把该差距归因于此次norm机制：原重建本身已有相同方向的收益。所有吞吐轮次输出均与参考一致；未测不同并发、跨时段稳定性或峰值RSS。

在本组GPU重新完成正确性：四rank各64图、72,131节点，逐图logits最大误差0，六次边界切换及308请求/18,100 token/26 EOS与原CuTe参考完全一致；完整模型capture=0、norm局部capture=0。候选norm描述/绑定每rank累计0.802–0.809秒，仅为诊断计时，不能四rank求和当墙钟节省。原路径计时从局部capture前开始，候选计时还包含后端准备，边界不同，不直接相减。16项相关CPU检查通过，包含当前library持有/释放、加载失败清理及权重/epsilon/arena换代拒绝。

机制目标已完成首切片：norm当前函数和参数来自编译器产物与Framework资源，摆脱其局部capture。但启动收益假设未获支持，保留opt-in，不切换默认实现。本轮不追加调参或重复计时；若用户以后继续，先解释更大准备阶段的关键路径与可省预算，再决定扩展后端描述协议，而不是仅凭减少capture次数推断加速。该解释尚待测量，本轮不指定未经证实的瓶颈。

## 版本、证据与停止状态

- 分支`codex/explicit-launch-descriptors`，基于`773eac2`，实现与文档未提交；完整运行身份以SHA快照为准。
- SGLang `b8eab207d843333be3a5a6739678dd59fe47e89a`；Foundry ops SHA256 `804bff74b7f66c7f650fbea24009864744c62f0f6aebeb3563e39b0b5e69a2f8`；hook SHA256 `5e7af2e883c4ba936debce07c6fbd8383f4c98d710a320e24ac0fde917272c00`。GPU为H20 0–3、driver580.178.04。
- 原重建与候选共享固定Framework hook、early来源子进程、batch binding及当前binary catalog，仅切换`EMBER_CUTE_NORM_DESCRIPTOR`；均使用原CuTe内核。没有启用失败的CUDA替代模块。
- 服务器隔离目录`experiments/runs/explicit-norm-gpu0-20261203`，原dirty工作区未覆盖。`deployed-source-hashes.json`固定196份Python实现；8份合格源码与本地字节一致。两处runner清理分支仅改为由sequence统一持有/释放claim，前后SHA记录于`orchestration-overlay.json`，不改计时执行路径。
- 本地证据`experiments/results/h20-2026-12-03-explicit-norm-gpu0/explicit-norm-gpu0-evidence.tar.gz`，2,820,152字节，SHA256 `9dfedbffb424bf99b32339d9efcab53ae58fa9ca51a679aa81fe87f1dbac8cdc`；400文件及196份冻结源码逐项核验通过。包含每次summary、profile、日志、源码、归档清单及claim回执，大型capture archive留在服务器。本轮不另声称archive体积收益，三维基线见任务1报告。
- claim `c_731486e4b1c14f7b894ae5dc9b7777ba`于**15:22:23释放**；退出前确认GPU0–3无作业，scheduler记录state=released、active_gpu_ids为空。保留用户reserve，不新增预约。按用户要求，完成本次后暂停，等待后续指示。
