# EP decode 输入打包与页表计划复用（2026-12-11）

结论：GPU0–3完整累计LOAD吞吐565.483→586.482→599.547 token/s（+6.02%），三组528个输出token全同、四rank零capture，请求峰值维持19,735MiB/卡。本日同卡组vLLM为533.304、SGLang为621.732 token/s，当前分别高12.42%、低3.57%。保留输入打包和计划复用；两项无收益的专家分块候选已撤回。

## 先分析再选择

既有稳定trace中，专家第一GEMM约26.99μs/层，最后rank到达后的AllReduce约5.76μs；较长归约包含等待慢rank，不能全部算通信收益。H20实际78个SM，原生专家同输入样本有7个活跃专家、168个有效up块。尝试N32→N16增加并行度，K维累加顺序不变，四分区逐元素相同，但最慢分区42.134→75.287μs。编译证据显示warp布局由[1,4]变成[4,1]，静态MMA指令数由8变16；合并up/gate为一次宽GEMM后仍41.846→44.867μs。停止该方向，small_moe.py已恢复原SHA256：1ecd9c064c846b2277c4209d0323607b9bd39f66cf3397046b5bf22ab75eff87。

转查已有图间间隙，按process/correlation匹配CUDA API和GPU时间：31次稳定重放中，每rank图提交前平均754μs、8次stream sync、15次memcpy。源码确认EP没有启用TP pinned输入打包：每步5份Python数据先转CUDA临时张量，再复制到固定图输入，并填写FlashInfer不读取的整块context_slots。节点profiling下graph launch自身约710μs，单独保留，不作为可消除CPU成本。

## 保留实现

1. **复用TP输入打包。** EMBER_EP_INPUT_STAGING=1使attention-DP worker使用既有input_staging和pack_step_inputs；batch1只上传tokens/positions/slots/lengths共32字节，跳过dense contexts。固定图输入布局改变，需新SAVE；沿用ExecutionResources、InitPlan及图恢复流程。
2. **页表未变时复用SIMT计划。** EMBER_EP_PLAN_REUSE=1限定已审计FlashInfer后端、pinned输入、非Tensor Core decode。当前SIMT DecodePlanImpl读取indptr，不读取末页长度；物理页表及indptr相同则只异步更新last_page_len，跨页或换物理页时走原完整plan。复用不依赖“禁用split-KV”的推断，仍保留原SIMT拆分算法。DMA事件移到输入与末页更新之后；worker已有完成围栏保护下一步复用。LOAD/InitPlan完成后清空缓存键，第一步必定重规划。该项只改变运行时更新，复用输入打包归档，无新增图内算术或归档格式。

## 完整LOAD验收

Qwen3-30B-A3B BF16，H20 GPU0–3，纯TP1×EP4、attention DP、每rank batch1，四并发各128token；context4096、KV1025×16、chunk128。保留fused prefill、设备relay、完整精确router、原生小行数专家、精确残差/QKV融合及累计启动/H2D优化。Torch2.14.1+cu130、FlashInfer0.7.4和Runtime沿已验收环境；operator resources与prefill持久化图仍未迁入EP。每组一次，服务器单调时钟计请求范围，NVML每50ms采样。

| 累计路径 | LOAD Ready秒 | 首次16token秒 | 四路128吞吐 token/s | Ready/请求峰值 MiB每卡 |
| --- | ---: | ---: | ---: | ---: |
| 本轮配对基线 | 10.428 | 0.159119 | 565.483 | 19,221 / 19,735 |
| ＋TP输入打包 | 10.627 | 0.151348 | 586.482 | 19,221 / 19,735 |
| ＋页表计划复用 | 10.932 | 0.152693 | 599.547 | 19,221 / 19,735 |

单项吞吐增益为3.71%、2.23%，累计6.02%。SAVE单列：Ready11.532s、19,201MiB/卡、每rank capture一次。输入打包和最终LOAD均528token与配对基线完全一致，并与SAVE首4token一致。59项CPU测试及6个subtest通过；GPU attention图28个案例逐元素相同，覆盖页内/跨页、物理页更换、请求切换和1024/2048/4096附近长度。原20案例结果与扩展28案例均保留。CPU首次发现漏加构造参数，修复后通过；系统Python缺pynvml导致一次导入前退出，未启动GPU服务。

最终trace保持724kernel/步、31次完整稳定重放/1488层。专家第一/第二GEMM26.988/12.966→26.847/12.893μs，图内跨度5.562→5.628ms；group图间间隙1.371→0.776ms。按rank拆分，图提交前754→202μs，stream sync 8→0.194次、memcpy 15→3.194次，graph launch API 710→702μs。证据支持收益来自图外输入准备和重复规划减少。剩余专家到达差仍约13.24μs，真正归约约5.74μs；下步应补同上下文整层对照，区分SGLang剩余专家计算、注意力和提交开销，不再从启动慢推断吞吐收益。

## 使用、版本与证据

完整配置新增EMBER_EP_INPUT_STAGING=1、EMBER_EP_PLAN_REUSE=1，并继续开EMBER_EP_EXECUTION_FUSION=1、EMBER_EP_SMALL_EXPERTS=1、EMBER_EP_EAGER_PREFILL=0及原relay/启动优化。新开关默认0；关闭计划复用可用同一输入打包归档，关闭输入打包须使用旧布局归档。最终归档：服务器experiments/runs/ep-input-staging-20261211/archive-input-staging，complete SHA256为b500826e13ccd42ae060604f30b2bbe584b91b9c873126979db82ff9e5e4f81a；ep_execution v4、ep_decode_moe v5不变，输入布局由现有执行资源digest约束。

实现：[tp_worker.py](../../ember/distributed/worker.py)、[execution_plan.py](../../ember/execution/execution_plan.py)、[graph_manager.py](../../ember/graphs/graph_manager.py)。入口：[输入打包对照](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_input_staging_ab.py)、[计划复用消融](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_plan_reuse_ab.py)、[GPU边界检查](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_plan_reuse_numerics.py)、[图间分解](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_host_gap.py)、[最终trace](https://github.com/KanaScale/Ember/blob/cb730800e0c270fc534abe09fee73e9e2af5c3f7/experiments/runtime_ep_input_final_profile.py)。

runs：ep-up-parallel-20261211保存理论、失败专家候选、编译证据与原源码备份；ep-input-staging-20261211保存基线/SAVE/LOAD与CPU记录；ep-plan-reuse-20261211保存最终LOAD、GPU数值与清理；ep-input-final-profile-20261211保存最终trace及两份分解。服务器HEAD仍b95805039828cc7091abbbb8705f81e63eac64b3，既有dirty保留；每个SAVE/LOAD/profile阶段源码身份前后相同。GPU0–3已清空，无新增claim；reserve r_96515aca851b4ca593a89c78234d0d38（北京时间12月11日23:00至12月12日00:00）及其他既有reserve保留。外部对照沿本日同卡组ep-current-external-20261211，未重复启动框架。

边界：单模型单配置、每组一次；吞吐比较包含HTTP请求端到端范围，不等于纯kernel稳态时间。trace为带节点profiling的完整稳定子集，不能把其绝对间隙直接外推无profiling收益。跨框架文本/路由不同，剩余3.57%尚未做同上下文全层闭合；未扩展模型质量结论。计划复用仅资格化当前SIMT后端，不推广到Tensor Core、动态后端或未审计版本。
