# 固定 decode 规划与统一输入包：未取得模型收益

结论：将attention规划从逐token操作提升为bucket生命周期状态，并把动态页表合入已有输入包。正确性、SAVE/LOAD通过，吞吐1067.229→1060.493 token/s（−0.63%），NVML不变。已撤回生产接入，原型保留在冻结源码中；当前生产继续使用上一轮整数工作区定容版本。

假设与实现：已审计FA2非tensor-core后端在context64/page16下，每请求最多4页，低于规划器8页的最小chunk；有效request/tile索引、输出indptr、chunk大小、valid mask及plan offsets均保持不变。初始化一次plan，把整数状态登记为external内容就绪资源；每步只更新页表。`DecodeMetadataPacket`借用已有int64输入包的空闲context区域作为int32页表，C16输入与页表共904 B、一次异步H2D；固定地址、别名、布局与串行stream合同统一进入ExecutionResources、图租约及归档digest。共享StepResources使用统一容量布局，各bucket保持相同字段基址。

配置：Qwen3-32B BF16 TP4，batch/context64、page16、chunk128、KV257页，C16、25输入/32输出，GPU4–7。两组均保留workspace共享、自动KV、整数工作区定容及fastpath；只改变上述规划/输入包生命周期。每组一次SAVE/LOAD，h20单调时钟记录，正式请求前预热一次并清prefix。

| LOAD指标 | 原实现 | 固定规划与输入包 |
| --- | ---: | ---: |
| 吞吐 token/s | 1067.229 | 1060.493 |
| 请求完成 s | 0.479747 | 0.482795 |
| API启动 s | 18.712029 | 18.588712 |
| 进程→Ready s | 18.769383 | 18.646324 |
| NVML MiB/卡 | 17179 | 17179 |
| allocated B/卡 | 17034704896 | 17034693632 |

验证：81项CPU通过。七bucket各覆盖长度1/15/16/17/63/64、混合长度和补齐，共56次GPU核对，有效整数计划字段不变，动态页表图重放逐位一致。全模型四rank七bucket、workspace污染、teacher/chunk logits、跨组完整16×32 token一致，LOAD零capture；无GPU进程残留，原预约保留。

证据：h20 `experiments/runs/decode-plan-packet-20261206/` 的`cpu-v2.log`、`probe-v2.json`与`source-v2/`；模型对照在`decode-plan-model-20261206/`，包含`identity.json`、`commands.json`、两组摘要及`acceptance.json`。本地同名`experiments/results/`保存源码和证据包。候选源码tar SHA256 `5d13000aea9f9d49aab32acb592b79ac9a5fdcf3775315951a868b573f1beedd`；基线tar `3692057f0ea827bbf979f4230e4005765ba075a33189414993257afe405df33e`。Runtime沿用已合格v4，实际so哈希在identity中。首次探针比较整个整数缓冲时遇到未初始化padding差异；按已审计字段范围核对后通过，首轮日志保留。

后续筛选：当前每卡KV池257 MiB。16条相同25-token prompt只有首个16-token整页可直接共享，剩余尾页需COW，最多减少15个活跃页，即15 MiB/卡；这也不会自动减少已分配物理池。更大显存空间需要转向长上下文的KV物理提交/回收，而非继续压缩当前小工作区。

适用说明：这是固定短上下文与实际后端文件哈希下的单次实验；没有证明稳定吞吐或启动收益。共享StepResources组合新增部分仅做CPU验证，模型GPU对照沿用arena关闭。减少规划次数没有转化为本配置实际收益，不能据此排除其他负载；长上下文KV物理提交/回收尚未实现。本轮两条无收益路线均已撤出生产，图恢复加速研究保持暂停。
