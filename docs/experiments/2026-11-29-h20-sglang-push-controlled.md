# h20：Custom push 受控批次与多 prompt 验收

## 结论

在固定 H20 TP2、Qwen3-32B BF16、SGLang `b8eab207d843333be3a5a6739678dd59fe47e89a`、Foundry `0.1.0rc5` 下，**原生 Custom → 新 SAVE → 独立进程 LOAD 的受控核心矩阵通过严格配对**：每臂 218 个请求、12,340 个 token，完整 token 序列、结束原因和逐步执行形状全部一致。两次重复覆盖相同服务进程内请求结束后的再次分配；这不是任意异步调度下逐请求恒等的证明。

本轮不报告新吞吐结论。此前 [push 恢复性能](2026-11-29-h20-sglang-custom-push.md)约 6.8%–10.3% 的配对增幅仍来自未开启诊断的同机实验；这里仅补功能与兼容边界。

## 方法

客户端使用同机 `127.0.0.1`，一次提交输入列表并保持 SSE 流式输出。`--enable-tokenizer-batch-encode` 让这组请求一次交给调度器。服务端临时钩子仅记录已有 CPU metadata：请求 ID、输出位置、batch 大小、行号、forward 类型和是否使用 Graph；不读取 logits，不增加 GPU 同步。其开销仍不用于性能测量。

24 类组合，各两轮：颜色列表覆盖 batch 1/3/4/7/8；算术、代码、中文、结构化提取、较长上下文和 EOS prompt 各覆盖 batch 1/4/8；另加一个不同长度、不同内容的混合 batch 8。固定长度请求生成 64 token；EOS 组正常停止，每臂 26 个请求均生成 2 token。较长上下文仍限制在服务的 256-token context 内。

分析器拒绝 prefill 没有形成请求指定的单一 eager batch、固定长度 decode 被拆批、decode 未使用 Graph、缺失或重复的请求/位置记录。通过形状检查后，按 case/run/输入序号对三臂完整输出与结束原因配对，不比较无控制的序列计数。

## 修正一次 ready 判定

第一次运行 `tp2-push-controlled-2026-11-29a` 的客户端完整返回，但形状检查发现首个 batch 1 请求中途变为 batch 2：后台 server warmup 混入了测试。旧 `/model_info` 能响应并不代表 warmup 已结束。

依据固定版本的 `http_server.py`，改用 `/health`：服务器状态为 `Starting` 时返回 503；并设置 `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0`，使健康检查本身不插入生成请求。修正后的 `...2026-11-29b` 通过全量形状验收。第一次记录保留为被拒绝的准备运行，不合并进结果；没有放宽形状断言。

## 核心矩阵结果

| 模式 | 组合轮次 | 请求 | token | 正常 EOS | 相对原生的完整输出/结束原因/形状 |
| --- | ---: | ---: | ---: | ---: | --- |
| 原生 Custom | 48 | 218 | 12,340 | 26 | 参考 |
| SAVE | 48 | 218 | 12,340 | 26 | 218/218 一致 |
| 独立 LOAD | 48 | 218 | 12,340 | 26 | 218/218 一致 |

SAVE/LOAD 都确认 Foundry active，没有静默回退。[机器分析](../../experiments/results/h20-2026-11-29-sglang-push-controlled/core-analysis.json)、[命令与环境](../../experiments/results/h20-2026-11-29-sglang-push-controlled/core-summary.json)及同目录三个 `arm*.json` 保存完整输入和 token 输出。原始日志与归档在 h20 `/home/kanascale/Ember/experiments/runs/tp2-push-controlled-2026-11-29b/`。

## 准入与恢复检查

本轮实际启用了新的 capture guard：仅接受单节点 SM90、TP2、无 PP/DP/CP/EP 的 target decode；捕获期间要求 BF16 且原生策略选择 one-shot push，并拒绝向其他通信路径回退。正常 eager warmup 保留原生选择。捕获结束恢复原方法，不向稳态 Graph replay 增加 Python 包装层。

两 rank 的 SAVE 均检查了从 10,240 到 327,680 byte 的 32 种消息尺寸；SAVE 后与 LOAD replay 前分别验证每 rank 32 张 Graph、4,128 个 push 节点的 rank/slot/epoch/stride。LOAD 的 capture guard 记录为空，符合恢复流程跳过捕获的预期，实际恢复依赖由归档检查覆盖。[guard 记录](../../experiments/results/h20-2026-11-29-sglang-push-controlled/core-guard-audit.json)。

本轮仍是实验集成：没有处理 v1、pull、多节点、MoE 或任意模型的全部依赖，也没有新增 IPC sidecar。CPU 负例确认不支持的算法/dtype/fallback 在 kernel launch 前被拒绝，异常退出后方法恢复；错误拓扑被拒绝。安装脚本增加校验后的 `--restore`，遇到其他源码修改时拒绝覆盖。

## 边界补充

复用本轮新归档，仅运行原生 Custom → 独立 LOAD：较长上下文 batch 32、代码 batch 32、混合 EOS batch 8，各两轮。每臂 **144 个请求、8,844 个 token**，完整输出、结束原因、逐步执行形状 **144/144 一致**，每臂 6 次正常 EOS。混合组实际出现 decode Graph **batch 8 → batch 5** 的切换；不是仅根据客户端并发数推断。

核心矩阵及边界矩阵的所有进程内重复轮次也完全一致。两组总共记录 942 个请求、54,708 个 token；这是多个实验臂的总记录量，不是独立 prompt 数。至此停止对同一颜色样例和同一吞吐差额的重复扫描。

[边界分析](../../experiments/results/h20-2026-11-29-sglang-push-controlled/boundary-analysis.json)、[运行摘要](../../experiments/results/h20-2026-11-29-sglang-push-controlled/boundary-summary.json)及同目录 `boundary-arm*.json` 保存完整证据。原始日志在 h20 `experiments/runs/tp2-push-boundary-2026-11-29a/`。临时形状记录补丁已恢复；准备运行、核心矩阵和边界矩阵的三次分配均在 GPU 4/5 清空后释放，分配 ID 与时间见各运行摘要。

## 结论边界与下一步

当前可以把候选从“仅短请求能跑通”提升为“固定版本/硬件下，有受控核心及边界验收的 push-only 集成原型”。保持默认 Foundry 行为，仍需显式 opt-in；没有改写 Ember 核心、重建输入指针表或实现通用通信恢复。

下一步先整理集成/回滚方式并同步公开证据，再选择另一条**原生策略确实会选中**的通信路径检验资源契约。不能为制造新问题强制把当前 TP2 工作负载切到 pull，也不能将候选边界内的通过推广为任意异步调度的 bitwise 一致。
