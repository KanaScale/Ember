# 执行资源 schema 扩展

## 有界计划

- 覆盖权重与模型 buffer、KV storage、通信 storage/handle、图输入与 CPU staging；声明真实别名、恢复策略、就绪条件和图引用。
- 假设：借用现有分配接入统一合同，不改变模型结果和显存占用；合同能识别形状/别名变化，并阻止图仍引用时释放租约。
- 唯一主要变量：execution resource contract 接入；模型、Runtime、KV 容量、workspace 共享策略不变。基线为本地 `c3b2d94` 上上一轮冻结 `source-final-v4`；候选单独快照并记录 SHA。
- 先做 CPU 语义验证，再用 TinyLlama TP4、max batch/context 64、40 KV blocks、fastpath，在 GPU0–3 各做一次基线 LOAD、候选 SAVE、候选 LOAD。验证全部 decode bucket、固定 teacher-forced logits、C8 生成 token 与基线一致，LOAD 零 capture。
- h20 同机 `perf_counter` 记录 API 初始化和一次 C8 冷请求 32-token 完成时间；异常才重测。错误即停止该组，先定位再决定是否继续。

## 实现与结果

`ExecutionResources` 将既有分配接入 `ResourcePlan/BoundResourceSet`，由 GraphManager 消费合同：

| 范围 | 合同行为 |
| --- | --- |
| 权重、模型 buffer | 保存 dtype/shape/stride/offset 与共享 storage；声明 reload/external 内容要求 |
| KV key/value | 声明固定 storage、容量及 zero 恢复语义，随 decode 图保留 |
| TP 通信 | 注册 reduce/gather storage 和当前 rendezvous owner；peer/signal 表按新进程重建后核对地址 |
| decode 输入、staging、int workspace | 识别打包输入的别名；区分 device/host_pinned/host，CPU 地址每进程重绑 |
| 生命周期与归档 | 图绑定只需地址；权重消费和全组同步后发布 content/group；图销毁后归还租约；完整合同和 digest 写入 SAVE |

TinyLlama 每 rank 纳入 **239 个命名资源、203 个真实 storage**（合同另含 203 个 storage root，总计 442 项）：135 个权重、22 个模型 buffer、2 个 KV、3 个通信资源、77 个 bucket 资源。7 组打包输入的 35 个别名视图归于既有 storage。七个图 bucket 的租约均已建立，就绪要求检查通过；float workspace 继续由原共享计划管理。

- CPU：42 项通过，涵盖 storage 别名、非连续 view、空 buffer、地址无关的合同身份、就绪条件、external handle 图保活、销毁顺序及延迟权重 LOAD 时序。
- GPU：基线 LOAD、候选 SAVE、候选 LOAD 各一次全部通过。全部 decode bucket、固定 teacher-forced logits、C8 的 256 个生成 token 与基线逐位一致；候选 LOAD 四 rank 均零 capture。独立 FP32 最大绝对误差 0.605851，NRMSE 0.006301。

| 同配置 LOAD，单次 | 基线 | 候选 |
| --- | ---: | ---: |
| API 启动 / s | 12.0174 | 11.9148 |
| C8 冷请求输出 / token·s⁻¹ | 2662.09 | 2795.34 |
| 每 rank allocated / byte | 844975616 | 844975616 |
| 每 rank reserved / byte | 891289600 | 891289600 |
| 每 rank device used / byte | 1512964096 | 1512964096 |

代码不新增 CUDA 分配、拷贝、同步或逐 token 注册表查询；本轮收益是扩大全生命周期合同覆盖，显存占用保持不变。作业结束 GPU0–3 无残留进程，原预约保留，未新建 claim。

## 证据

- 本地：`experiments/results/execution-resources-20261205/`，包含候选 tar、CPU 日志、三组 summary、worker 日志、源码/Runtime SHA 与 scheduler 前后快照。
- 服务器：`/home/kanascale/Ember/experiments/runs/execution-resources-20261205/`；候选 `source/`，新归档 `archive/`，固定 logits 与原始结果在 `validation/`。上一轮 `resource-schema-20261205/source-final-v4` 和 `archive-final-v4` 保留。
- 候选源码 tar SHA256：`d44ca65b115aff7b19095b206b7c63b445407237e11ca3ab74e49a90f0c5a82c`。合格 Runtime v4 沿用，逐文件 SHA 见 `validation/identity.json`；验收驱动另存 `run_validation.py`，未改变被测源码。

限制：本轮没有新增显存复用或自动 KV 扩容，单次计时只看趋势、不宣称 5% 性能收益；只新增 TinyLlama TP4 的 GPU 资格，Qwen3 fused/push 和单卡入口未重跑 GPU。合同声明恢复语义，实际分配、初始化和页级引用计数仍由原模块执行；临时权重加载 staging、图内部激活和第三方库隐藏分配未全面纳入。新身份 `execution-resources-v2` 要求新 SAVE，旧归档不补写身份；图恢复加速研究仍暂停。
