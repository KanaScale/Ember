# 当前状态与接续点

维护日期：2026-12-05，北京时间。本页只描述当前实现与接续边界；完整数据、版本和计时定义见[核心实验索引](../experiments/README.md)。

## 当前决定

用户决定图恢复加速暂时到此，整理文档并将 `codex/native-tp-engine` 累积成果提交、合并到本地 `main`。本次只整理与集成，不新增算法、不跑 GPU、不推送远端。此前在线跨 rank 模板重建路径仍暂停；归档缩小或局部构图最佳值不能代替模型净收益。

恢复主线固定为：合格后端 InitPlan → CPU 权重流水线与提前 module/exec 预热 → 按 SAVE 分配顺序逐图交接 → 权重、prefill、通信及所有 rank 就绪后 Ready。prepared/retained/source-graph 等实验分支已退役，不恢复旧开关。

## 已实现与资格

| 能力 | 当前状态与边界 |
| --- | --- |
| 原生 TP 引擎 | coordinator/worker、当前通信资源、每 rank 完整 SAVE/LOAD、全组 Ready；LOAD 禁止 capture 回退 |
| 三层架构与初始化合同 | ModelAdapter、ExecutionPlan、GraphManager 分离；InitContract/BoundInitPlan 声明并绑定后端资源 |
| 动态 KV 与调度 | 固定 storage、按需增长、压力回收重算、prefix cache/COW、批量 prefill；Qwen3/TinyLlama 多请求已验证 |
| Qwen3 decode 优化 | packed projection、融合小算子及显式 fastpath/fusion；fused 路径限 BF16 短上下文，不能外推其他配置 |
| Llama 适配与精度 | TinyLlama-1.1B TP4 fastpath 已通过真实权重独立 FP32 与 SAVE/LOAD 验收；FP32 残差修复累积舍入，llama3 RoPE/大模型/长上下文未有 GPU 资格 |
| 跨 rank 共享模板 | 历史技术与验证保留；成本未胜过完整 rank 归档 LOAD，已暂停，不是当前恢复路径 |

当前归档身份为 `ember-tp-v2`，执行布局 `batched-prefill-v1`，模型执行 `dense-decoder-v2-fp32-llama-residual`；具有 InitPlan 的后端使用 `backend-init-plan-v3-batch-prefill`。执行身份变化须新 SAVE，不给旧归档回填身份。Runtime 使用合格 v4，完整 SHA 与重建入口见[Runtime 文档](../../runtime/native_restore/README.md)。

## 最后合格结果

- **TinyLlama TP4 / 25→32 / C1**：Ember API 启动 11.756603s、571.47 token/s；原始 SGLang + Foundry 15.804526s、423.71 token/s。Ember 为同日上一轮数据，非同期交错 A/B；启动排除构造器外部 import，不能与 HTTP Popen→health 比较。两组 32 token 相同。见[旧基线对照](../experiments/2026-12-05-stock-tinyllama.md)。
- **TinyLlama 精度**：原门槛 NRMSE≤2%、max_abs≤1.0 不变，最终 C16 压力 max_abs 1.296919→0.328081；22 个实际请求/608 位置独立 FP32 审计通过。冷/热近分数 greedy 可分叉，同配置 SAVE/LOAD 仍逐位一致；不能声称普遍序列等价。见[精度修正](../experiments/2026-12-05-bf16-residual.md)。
- **恢复计时**：TinyLlama 最慢原生 graph_build 21.610ms，完整 materialize 1.135687s（含 warmup/重叠）；Qwen3 统一路径历史最慢 graph_build 85.411ms、Popen→health 18.064508s。不同模型/版本/范围不可混比，历史约 44ms/52ms 不是当前保证。
- **多请求收益**：Qwen3 C8 冷/热单轮 743.595/825.937 token/s，对应旧实现 474.487/471.712；同时启动 17.963→23.373s 回退，原因未隔离。TinyLlama C8 冷/热为 3334.24/4038.21，无旧版合格吞吐基线。见[批量执行](../experiments/2026-12-05-prefix-batched-prefill.md)。

这些实验分别对应各自冻结源码，不能将所有历史最优数字拼成当前版本性能。最新 TinyLlama 修正后尚未重跑 Qwen3 GPU 性能；Qwen3 CPU 数学回归不能替代新版本 GPU 验收。

## 后续边界

不自动继续图恢复优化。后续由用户选择完善模型/后端资格、长上下文与不同负载、调度与 prefix 规模化，或补同版本质量/性能对照。保留原生持久化合同，不复制模型专属图生命周期、不堆积恢复策略开关。

原始证据保留在 h20 `/home/kanascale/Ember/experiments/runs/` 与本地 `experiments/results/`；具体目录、hash、失败记录由核心报告索引。`docs/reports/` 私有，不纳入提交。最后 GPU 作业已清理并保留 reserve；未来实验必须重新取得有效分配，历史 GPU0–3 授权不自动延续。

本次集成检查：364 份 Python 源码 AST 与 pyproject TOML 解析通过，798 处本地文档链接无缺失，20 份文档归档逐文件 SHA256/CRC 通过。与 h20 上次合格 `source-final` 的 166 份源码按 LF 归一后 SHA256 全同；隐藏 GPU 的 CPU 回归共 83 项，79 通过、4 跳过。之后仅移除两份测试末尾的多余空行，运行时代码未改。服务器日志保留在 `experiments/runs/doc-integration-20261205/`。本机初次完整 CPU 尝试受缺少 Torch/套接字权限限制，随后依赖无关子集 38 通过、1 跳过，服务器补验通过；未据此修改测试语义或降低门槛。本次不产生新的 GPU 性能结论。

整理前完整状态、接口与入口快照和 15 份阶段记录见[文档归档](../experiments/native-engine-history.md)。跨 rank 技术合同见[历史绑定契约](legacy-binding-contracts.md)，架构取舍保留在[决策记录](decisions.md)。
