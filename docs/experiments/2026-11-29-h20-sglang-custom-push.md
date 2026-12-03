# h20：Foundry 下恢复 SGLang Custom push 的最小原型

本轮承接[真实 Foundry TP2 对照](2026-11-29-h20-sglang-foundry-tp2.md)，固定 SGLang `b8eab207d843333be3a5a6739678dd59fe47e89a`、Foundry rc5、Qwen3-32B BF16 和 H20 GPU 4/5。CPU 源码复核纠正了最初的恢复设计：当前实际派发的 `1shot_push` 不使用输入指针表，`use_graph=False` 不等于无法被 CUDA Graph 捕获。优先检查 push workspace 与本地 epoch，而不是先实现 `_pending_graph_inputs` sidecar。

## 原型改动

复制原隔离环境到 h20 `/home/kanascale/ember-baselines/envs/sglang-foundry-push-probe`。`prepare_foundry_custom_ar_probe.py` 核对 rc5 `hooks.py`、`pins.py` 的原始 SHA256 并备份，仅在显式实验环境变量下放开 Custom AR、关闭替代 Symm communicator，增加捕获 scope 前后的地址日志。所有其他 Foundry 限制保留。原型没有重建句柄、改写 Graph 参数或保存输入指针表；若发现表行注册即停止。它尚不能作为 v1、pull、DCP、跨节点或任意模型的通用支持。

## 短请求与地址验收

原生 Custom→SAVE→独立进程 LOAD 各完成一次预热和一次 16-token、并发 1 测量，完整输出一致。SAVE/LOAD 确认 Foundry 激活且无回退。[三臂摘要](../../experiments/results/h20-2026-11-29-sglang-custom-push/smoke-summary.json)及同目录 `smoke-arm*.json` 保存完整输出。这里不报告短请求性能收益。

离线读取两 rank、32 个 batch Graph 的 JSON，共发现 **8,256 个 `all_reduce_1shot_push_kernel` 节点**（每 rank 4,128 个）。按固定源码中 TP2 `AllReducePushParams` 的 64-byte 布局解析参数，所有节点的 peer slot、epoch、slot stride 均与 SAVE 和独立 LOAD 的实际 workspace 日志相同。两种模式捕获 scope 前后的 pending/registered rows 都为零。[地址核验](../../experiments/results/h20-2026-11-29-sglang-custom-push/push-audit.json)保留逐 rank 检查及节点样例。

这说明当前 push-only 配置已能利用现有初始化和 Foundry 地址恢复机制完成首次 replay；此前“必须先补输入指针表 sidecar”的判断不适用于这个负载。虚拟地址一致本身不是完整通信正确性证明，短请求通过也不能代替并发与长时间验收。

本轮原始 archive、日志和请求记录保留于 h20 `/home/kanascale/Ember/experiments/runs/tp2-push-probe-2026-11-29a/`。短时分配 `c_2be464dedd244133b0ee5a59a65b69f2` 已在 GPU 清空后释放。后续吞吐实验使用独立输出目录，同机 `127.0.0.1` SSE 计时。

## 同机吞吐复测

同一隔离环境、同一模型和 Graph 配置、复用上述 push archive，按原生 Custom→原生 Symm→LOAD→LOAD→原生 Symm 启动五次独立服务。每臂预热后按并发 1/8/32、每请求 64 token 各测三轮。下表为各臂中位数 tok/s；相邻配对比较 LOAD ①/Symm ①、LOAD ②/Symm ②。

| 并发 | 原生 Custom | Symm ① | LOAD ① | LOAD ② | Symm ② | LOAD 相邻配对增幅 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 78.529 | 71.422 | 78.585 | 78.669 | 71.355 | +10.03% / +10.25% |
| 8 | 557.552 | 508.622 | 553.263 | 553.772 | 504.761 | +8.78% / +9.71% |
| 32 | 1775.192 | 1666.326 | 1778.996 | 1781.398 | 1663.752 | +6.76% / +7.07% |

两次 LOAD 相对本轮原生 Custom 的差异为：并发 1 +0.07%/+0.18%，并发 8 −0.77%/−0.68%，并发 32 +0.21%/+0.35%。指定负载中的稳态吞吐已接近原生 Custom，基本收回此前相对 Symm 的差距。这是局部实验原型的结果，不是 Ember 推理引擎已获得这些加速，也没有测得通用冷启动收益。[五臂摘要](../../experiments/results/h20-2026-11-29-sglang-custom-push/performance-summary.json)与[输出分布](../../experiments/results/h20-2026-11-29-sglang-custom-push/performance-analysis.json)保存完整设置。

所有请求完整返回，但严格输出等价仍未通过。并发 1 的序列一致；并发 32 的集合及 93/3 计数一致。并发 8 本轮原生 Custom 是两种序列、21/3；LOAD 两臂均为三种序列，计数分别 14/7/3、14/6/4。此前原生 Custom 也曾出现三种序列，说明目前不能用一次计数归因于 LOAD，仍需在相同流式请求下记录分歧处 logits 与实际 batch/Graph 形状。**这项未解决的功能差异阻止把试验性解 pin 当作通用修复。**

本轮没有额外开启 GPU profiler；派发证据是归档中明确的 push 节点、独立 LOAD 的激活/无回退日志与完成的请求。原始长请求数据位于 h20 `experiments/runs/tp2-push-performance-2026-11-29a/`。分配 `c_fc5b8d78254043d79b7024a34c1845c8` 在五臂结束且 GPU 进程为空后自动释放。

## 对 co-design 方向的修正

**16:35 受控验收更新：**[核心与边界矩阵](2026-11-29-h20-sglang-push-controlled.md)已严格通过：原生/SAVE/LOAD 核心每臂 218 个请求、原生/LOAD 边界每臂 144 个请求，完整输出、结束原因、真实执行形状一致，包含 batch 32 与 EOS 缩批。capture 准入、SAVE 后与 LOAD 前归档检查均已验收，[集成与回滚说明](sglang-custom-push-integration.md)已整理。以下诊断过程保留为时间记录；原吞吐实验的无控制异步输出差异没有被抹除，也不能推广为任意调度下恒等。

**16:00 后续诊断：**[原流式负载的采样前记录](history.md#2026-11-29-h20-sglang-push-output-diagnostic)已复现第 26/48 token 分歧。原生 Custom 与 LOAD 的首轮三种序列及 9/4/35 计数相同；全部 12,288 个输出 token 对齐到真实 argmax，序列变化与 prefill 分组相对应。未发现 LOAD 独有的新序列或采样错误，但固定调度的严格配对验收仍待完成。已增加 replay 前的 push 节点/workspace 检查，并通过独立 LOAD 短验收。

当前证据支持先把兼容能力按具体算法和资源依赖分类，而不是为所有 Custom AR 预设统一的输入指针表恢复机制。push 的 slot/epoch 已由现有初始化和地址恢复路径重建；pull 的图输入注册仍是另一项问题。下一步先处理并发输出差异，再把实验性的全局开关收窄为可核验的 push-only 能力条件，并加入配置不符时拒绝运行的检查。只有发现现有路径无法重建的真实状态时，才新增生命周期接口。
