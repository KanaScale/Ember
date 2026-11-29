# SGLang 通信恢复：已验证的资源边界

截至 2026-11-29，Ember 在固定 SGLang fork `b8eab207d843333be3a5a6739678dd59fe47e89a`、Foundry `0.1.0rc5`、H20、Qwen3-32B BF16 上验证了两条路径。这份契约描述已有实现，不引入新的通用 Resource Manager。

## 两种算法需要不同的恢复动作

| 资源 / 行为 | TP2 one-shot push | TP4 graph-table two-shot pull |
| --- | --- | --- |
| 实测图形状 | batch 1–32 | batch 39–64；1–38 仍为 push |
| kernel 直接依赖 | peer push slots、epoch、stride | 本 rank 的 peer 指针表行、semaphore、pull workspace |
| 初始化已重建的部分 | workspace 与 peer mapping | communicator workspace、空 GPU 指针表及其稳定地址 |
| Capture 的额外副作用 | 当前负载没有输入表注册 | forward 将本地输入地址/尺寸加入列表，capture scope 退出后注册 |
| LOAD 缺失的部分 | 未发现需要补建的输入状态 | 跳过 forward，所以列表为空，表内 peer 地址未填充 |
| 最小处理 | 解除两个选择 pin，核验归档与实际 workspace | 保存输入列表；在原生注册位置补回列表，调用原生 IPC/VMM 注册 |
| 不能复制的状态 | 旧进程句柄与未经核验的 peer 地址 | 旧 IPC/VMM 导出句柄、旧 peer 映射内容 |
| 稳态新增调用 | 无 | 无；检查与重建均在服务 ready 前 |

TP4 的 eager multicast 并不等于 multicast Graph 已恢复。本轮归档只接受真实 BF16 TP4 push 和 graph-table pull 的精确符号；整个请求 trace 仍包含 eager multicast。

## 生命周期及所有权

1. **框架初始化：**SGLang communicator 拥有 workspace、peer 映射和 GPU 输入表。其原生 lease/销毁路径继续管理这些资源，实验补丁不另起所有者。
2. **SAVE：**Foundry 负责地址布局和 Graph 归档。TP2 检查 capture 的 dtype/算法；TP4 只记录本 rank 输入地址、尺寸、顺序、注册结果及 workspace 身份，不改变原生注册过程。
3. **独立 LOAD：**框架重建 communicator，Foundry 重建兼容的布局并恢复 Graph。TP4 补回 Host 输入列表后，原生注册重新交换句柄和创建当前进程 peer 映射，在原本的注册位置填入 GPU 表。
4. **Ready 前：**每 rank 核验归档参数、rank、workspace、表行覆盖与本地输入；TP4 先确认空表，再确认所有 peer 项非零。任何一项失败均阻止验收，不继续报成功或静默改用另一通信算法。
5. **Serving / teardown：**稳态走原始 Graph replay；实验 method wrapper 在 scope 结束或异常时恢复。运行器清理自己的整个服务进程组，等 GPU 清空后释放 scheduler 分配。

稳定地址与有效内容是两个不同条件：Foundry 重建表的地址，不意味着注册逻辑已填充内容。反过来，push 没有读取这张表，就不能因为别的算法需要它而提前为 push 建 sidecar。

## 已验收和未验收

- TP2：[核心/边界受控矩阵](2026-11-29-h20-sglang-push-controlled.md)分别为每臂 218/144 请求，包含真实 8→5 Graph 切换；[无诊断吞吐](2026-11-29-h20-sglang-custom-push.md)相对 Symm +6.8%–10.3%。
- TP4：[616 请求严格配对与性能](2026-11-29-h20-sglang-tp4-pull.md)包含实际 64→38 切换，每 rank 3,354 注册行；相对 Symm +2.6%–12.8%，并发 64 仍有残余差额。四 rank trace 与原生派发相同。
- 上述结果不覆盖多节点、其他 dtype、其他模型、强制算法、v1 communicator、任意并行组合、长期压力或跨 rank 模板共享。
- 这是同一通信子系统的两种算法。尚不能据此把契约提升为已证明可跨 Attention / Autotune / 调度复用的通用机制。

## 实现入口与回滚

TP2 见[已验收集成步骤](sglang-custom-push-integration.md)。TP4 使用独立包副本 `overlays/sglang-tp4-pull/foundry`，安装器选择 `--probe-kind tp4-pull`，不要扩大 TP2 的准入条件。

两种路径均接入[启动前源码核验](2026-11-29-h20-source-preflight.md)：在 CPU 阶段区分实际 commit、已验收二进制和两种 hooks，防止同名版本或错误 overlay 混入。它记录所选文件指纹，不代替表项重建、GPU 输出或性能验收。

| 工作 | 代码入口 | 失败时保留的证据 |
| --- | --- | --- |
| pin/scope 安装和恢复 | `prepare_foundry_custom_ar_probe.py` | 原文件指纹、备份、当前补丁校验 |
| TP2 scope / capture | `foundry_custom_ar_probe.py` | 算法、dtype、workspace 检查 |
| TP4 SAVE / LOAD | `foundry_tp4_pull_probe.py` | 每 rank observation、空表记录、恢复 guard |
| TP4 离线核验 | `inspect_sglang_tp4_archive.py` | 每图节点、表行对应和源文件指纹 |
| 完整运行 / 清理 | `run_sglang_foundry_tp2.py` | 命令、环境、Foundry 激活与 fallback、全输出和日志 |

安装脚本默认只核验，显式 `--apply` 才写入；`--restore` 必须选择同一 probe kind 且当前补丁/备份 hash 匹配。去掉 TP4 overlay 的 `PYTHONPATH` 可回到保留的环境。不要把观测 manifest 当作通用 archive 格式，也不要用未验收版本替换固定依赖后继续加载旧图。

## 后续研究决策

通信闭环完成后不继续扩展“支持算法数量”。先量化启动与准备代价，保留最小可复现补丁。下一独立候选应确有原生收益或恢复失败，并核对上游是否已修复；只有多个独立子系统反复要求同一生命周期协议时，才考虑在 Ember 中抽象公共接口。
