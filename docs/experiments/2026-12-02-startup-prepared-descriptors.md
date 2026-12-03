# 重建启动：稳定描述准备与当前绑定分离

分支：`codex/rebuild-startup-preparation`，从现有dirty工作区建立，保留全部历史未提交/未跟踪成果；未自动提交。

## 已知基线与有界计划

固定Qwen3-32B BF16 TP4、64 buckets、GPU4–7、804bff74 Runtime、d8d9a04b model_runner的同入口实验：current启动70.035s，capture/SAVE 48.064/48.230s；吞吐约125 token/s持平。Graph25 profile native build约16ms，主要CPU热点在注册、稳定ABI/作用域描述反复校验、调用配方重复解析及线性地址区间检查。证据见[全64图记录](2026-12-02-all64-current-binding.md)。不能把profile累计时间求和或乘64当墙钟。

假设：把可复用的稳定描述准备与当前rank资源绑定分离，能降低当前70s启动而保持输出和动态owner拒绝语义。首候选将hash格式判断改为等价C正则；作用域与kernel variant校验按完整不可变字段值复用（有界缓存，无CUDA句柄/owner）；当前算子配方在来源覆盖验证时解析一次，绑定阶段复用同一份解析结果；VMM布局预合并为不可变区间索引，按二分查找范围。当前函数、参数、comm、owner仍走原绑定与native构建，不复用旧rank参数。

先验CPU等价与失效边界，再用新隔离目录验全部64图首次logits、最终六次切换及308请求/18,100token/26 EOS。通过后同入口performance current/Capture对照，启动边界仍Popen到health（h20单调时钟），稳态共同batch1入口、5轮64token及GPU事件。性能试验仍取消逐图诊断eager，版本须与正确性候选一致。目标至少降低约10%启动，争取60s内；这是试验目标，不是结果。若不达预期，根据新profile决定进一步机制调整；同一无信息失败不超过两次。任何输出差异立即停止该候选并保留证据。

用户预约GPU4–7至12月2日20:00北京时间，沿用有效reserve，完成/失败只清理作业及本任务claim，不取消reserve。单次600s启动+180s请求+120s清理，剩余窗口不足则不启动。

54项相关CPU测试通过，包括错误/变化scope与ABI、hash语言边界、随机有洞/相邻区间等价和原有owner失效检查。GPU尚未验证。

## 首轮定位与当前push函数来源修正

`run-20261202-1855-descriptors-validation` 在全部rank前26图（pull区间）首次输出误差0后退出。rank0/1/3 fault日志定位在graph26的 `resolve_current_tail_functions -> adapter.current_function_record`，rank2在push preflight被动收到Gloo断开；没有完整验证或性能结论。全局hook表中的候选handle为何失效尚未确定，不能归因为CPU缓存或称已定位底层根因。

修改该接缝：Framework每rank对当前comm做一次batch1 push局部capture，从实际节点取得唯一function/module/ABI并强持有capture、tensor和comm workspace，后续图复用此函数owner；各图129个push参数仍由自己的当前通信gate生成。此路径不遍历全局函数候选，不执行完整模型capture，也不新增pull表行。优先验证graph0/25/26/56/62/63跨算法边界和308请求，之后重验全部64图。CPU owner置换/ABI拒绝及相关测试通过；GPU待验。

六边界 `run-20261202-1902-captured-push-boundaries` 已通过四rank首次输出、六次切换及308请求，39.024s为诊断启动。current push调用提供的函数owner路径通过边界验证，旧全局表SIGSEGV的底层成因仍未确定。reserve保留；接下来同候选扩全部64图。

全64图 `run-20261202-1905-descriptors-all64` 已通过：四rank各64图/72,131节点，首次输出最大误差0，六次切换及308请求一致，完整capture=0。61.316s仍含逐图eager等诊断，相同旧候选为74.084s。启动正式同入口性能试验 `run-20261202-1908-descriptors-perf`，比较旧current 70.035s及capture 48s基线；不以诊断差值代替净收益。

## 首次净启动结果

`run-20261202-1908-descriptors-perf` 通过完整token对照，启动57.406s（旧current70.035s，减少12.629s/18.03%）；吞吐125.022 token/s，与旧125.037基本一致。rank0全部图阶段合计operators10.478s、plan/comm1.288s、remaining lowering/build10.466s；旧为19.017/1.100/14.714s。此分解不是四rank墙钟，也不能把框架准备阶段直接称为native建图。正在同候选复测，并重新跑同配置capture作为近邻对照。

复测 `run-20261202-1911-descriptors-repeat` 通过token对照，启动57.209s、吞吐124.768 token/s，与首测57.406s一致。当前净启动改善约18.0–18.3%，不是GPU执行加速。运行近邻capture控制组确认原48s基线是否仍适用。

## 验收结果与本轮结论

| 路径 | 启动墙钟(s) | batch1吞吐(token/s) |
| --- | ---: | ---: |
| 旧current（前轮同配置） | 70.035 | 125.037 |
| 本轮current首测 | 57.406 | 125.022 |
| 本轮current复测 | 57.209 | 124.768 |
| 本轮capture/SAVE控制组 | 48.026 | 125.236 |

新路径净启动减少12.63–12.83s，约18.0–18.3%；仍比近邻capture/SAVE慢9.18–9.38s。GPU replay约7.30ms和模型吞吐基本不变，无稳态收益结论。此次是重建路径自身的启动改善，尚未取得相对capture的净优势。正确性为全64图四rank各72,131节点、首次logits误差0、六次切换和308请求；性能臂相同batch1入口的5轮64token完整输出一致。55项相关CPU测试通过，原有动态owner检查继续保留。

本轮保留上述有实测收益的机制；不继续凭猜测改CUDA native builder。剩余rank内准备约22s，后续若要超过capture，应集中改造CPU调用描述到native参数的批量传递/注册，先量化其可消除预算；静态缓存优化不能直接宣称消除了局部capture成本。当前push查询崩溃通过新的实际调用来源路径避开，旧全局函数表失效的底层根因仍未证明，不倒推出普遍修复。

代码在 `codex/rebuild-startup-preparation`，尚未提交。源码差异与前后哈希、所有运行summary/log/逐rank输出/请求及事件计时位于 `experiments/results/h20-2026-12-02-prepared-descriptors/`，完整SAVE归档保留服务器。全部实验作业已结束，GPU4–7无本任务claim；用户当晚及次日reserve均保留。
