# 正式 LOAD 中保持 Graph 不变的编译分支对照

## 问题、前提与停止条件

要回答的问题：上游现有编译支持能否在恢复同一组 decode Graph 后保留图外编译的局部优势？如果正确性、执行形状与分支检查通过，就复用现有能力，不新建 Ember 编译恢复层。若任何检查失败，本轮时间数据无效，先用已有证据定位，不盲目轮换开关。

领取 GPU 前已完成以下核查，记录于 [preflight.json](../../experiments/results/h20-2026-11-29-vllm-load-branch/preflight.json)：

- 使用[两阶段 SAVE](2026-11-29-h20-vllm-two-pass.md)成功生成的归档，正式 SAVE 日志明确跳过容量 profiling，上一次独立 LOAD 已通过。
- 四张图 JSON 与已验收指纹一致，无重复 runtime identifier；这项检查本身不等于整个 archive 的内容认证。
- vLLM `eed7819`、编译 overlay、Foundry `pr_exact_20261118` 的关键 Python 文件和原生 extension 与已验收构建匹配。
- 现有原生同图 ABBA 结果作为逐分支完整输出及形状参考。没有用历史原生计时计算 LOAD 加速比。
- 分析器负例覆盖 token 错误、形状漂移、Graph 替换及编译分支未生效，三项 CPU 测试通过。

只启动一次 LOAD，90 秒上限；不重新 SAVE，不扩大模型或吞吐矩阵。

## 实验与验收

H20 GPU 4、Qwen3-1.7B BF16、Torch 2.11.0。一个进程完成初始化与 Graph 恢复后，按 compiled → uncompiled → uncompiled → compiled 执行同一请求方案。通过模型已有的 `do_not_compile` 标志切换图外分支；LOAD 初始化仍允许编译，保证两种运行分支都可用。**这不是两个独立进程的默认 LOAD 配置开关或启动时间对照。**

每轮先提交 16-token prompt，进入 decode 后加入 128-token prompt，每请求生成 16 token。四轮合计 8 请求、128 token、80 step。每轮实际组成：纯 prefill 1、mixed 3、decode 16；mixed 形状为 1+63、1+63、1+2。

新增 Graph inventory 记录 wrapper、descriptor、Graph 对象身份与捕获计数。初始化后的清单与每轮结束清单完全一致，证明这四轮没有通过重捕获/替换图改变对照条件。每个 step 的编译标志与预设分支相符；实际 Foundry 模式为 LOAD。完整输出与对应原生分支参考一致，实际调度形状也逐步匹配。

编译与未编译路径的短请求 token 本来存在差异，因此这里是同请求方案、同执行形状的分支诊断，**不是所有输入张量值固定不变的算子消融**。没有因为分支间 token 不同而放弃对应参考检查，也没有把“所有请求结束”当成输出验收。

## 结果

计时来自 h20 进程内 `perf_counter()`，在 forward 前后同步 GPU；图清单检查在轮次之外，不计入 forward 时间。

| 顺序 | prefill forward ms（1 次） | mixed 中位数 ms（3 次） | decode 中位数 ms（16 次） |
| --- | ---: | ---: | ---: |
| compiled 0 | 18.125 | 8.702 | 1.970 |
| uncompiled 1 | 787.063 | 31.063 | 1.969 |
| uncompiled 2 | 32.553 | 31.071 | 1.969 |
| compiled 3 | 9.059 | 8.238 | 1.968 |

相邻两组 uncompiled/compiled 的 mixed 时间比分别约 3.57×、3.77×；decode 基本不变。首次切换至未编译路径的约 787 ms 单独保留为首次使用成本，不混入稳态中位数，不在本轮进一步追查 JIT 或分配明细。

结果支持：**该正式 LOAD 已保留现有图外编译路径的局部优势，停止为此开发新的编译恢复机制。** 这是一进程内、每状态两轮的同步诊断，无置信区间；不能声称 TTFT、吞吐、冷启动或整个服务有同等倍速。自然生成时分支输入内容不同也是解释边界。

完整数据：[结果目录](../../experiments/results/h20-2026-11-29-vllm-load-branch/)。入口为 [`vllm_execution_probe.py`](../../experiments/vllm_execution_probe.py) 的 `--mode load --arm shared-graphs`；分析器为 [`analyze_vllm_shared_load.py`](../../experiments/analyze_vllm_shared_load.py)。

GPU claim `c_88dc06830c1e4277a93fd02b4d5d7f25`，GPU 4，北京时间 **19:53:12–19:53:54**，进程结束、监测为空后释放。运行命令、环境、源文件指纹和释放记录均保留。

## 决策

通信恢复仍是当前主要的增量实现证据；编译方向补齐了上游能力在合规流程下的可行性与局部成本对照。两者不能合并为已验证的通用资源管理器，也不应把本轮上游能力当成 Ember 新贡献。

关闭当前编译筛选，不追加同 prompt 的 HTTP 或吞吐扫描。后续已固化[两阶段 SAVE 的准备入口](../../experiments/README.md#vllm-两阶段-save-的准备与验收)，真实容量种子的 CPU 准备通过，相关准备/分析/归档检查共八项测试通过；没有为此重新跑 GPU。当前计划已统一，只有明确需要服务级收益来回答新的研究问题时，才设计新的服务负载和对照。
