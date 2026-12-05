# 原生引擎阶段记录归档（2026-12-05）

中间方案和整理前的文档快照已移出当前阅读路径，原文逐字节保留。它们描述当时版本，不代表当前接口或可用开关。当前结论见[核心实验索引](README.md)。

- [文档 ZIP](../../archives/native-engine-docs-2026-12-05.zip)
- [路径、字节数和 SHA256 清单](../../archives/native-engine-docs-2026-12-05.json)

ZIP 内保留仓库相对路径；解压到独立目录查阅，避免覆盖当前代码。原始日志、模型归档和私有报告未移动、未纳入此 ZIP。

<a id="2026-12-04-borrowed-allreduce"></a>
## 消除 row AllReduce 输出拷贝

归档内路径：`docs/experiments/2026-12-04-borrowed-allreduce.md`。类型：阶段记录。

<a id="2026-12-04-decode-fastpath"></a>
## 原生TP decode多机制优化：候选实现与CPU验收

归档内路径：`docs/experiments/2026-12-04-decode-fastpath.md`。类型：阶段记录。

<a id="2026-12-04-engine-performance-comparison"></a>
## Ember Engine 与 SGLang Engine 简单性能对照

归档内路径：`docs/experiments/2026-12-04-engine-performance-comparison.md`。类型：阶段记录。

<a id="2026-12-04-fastpath-gpu"></a>
## Decode fastpath GPU单轮验收与对照

归档内路径：`docs/experiments/2026-12-04-fastpath-gpu.md`。类型：阶段记录。

<a id="2026-12-04-hotpath-cleanup"></a>
## 每步执行冗余清理

归档内路径：`docs/experiments/2026-12-04-hotpath-cleanup.md`。类型：阶段记录。

<a id="2026-12-04-native-engine-cleanup"></a>
## 原生引擎防御性开销清理

归档内路径：`docs/experiments/2026-12-04-native-engine-cleanup.md`。类型：阶段记录。

<a id="2026-12-04-native-throughput"></a>
## 原生TP吞吐优化组

归档内路径：`docs/experiments/2026-12-04-native-throughput.md`。类型：阶段记录。

<a id="2026-12-04-native-tp-engine"></a>
## Ember 原生持久化多卡引擎

归档内路径：`docs/experiments/2026-12-04-native-tp-engine.md`。类型：阶段记录。

<a id="2026-12-04-pipeline-prewarm-ablation"></a>
## InitPlan流水线恢复提前预热：单变量消融

归档内路径：`docs/experiments/2026-12-04-pipeline-prewarm-ablation.md`。类型：阶段记录。

<a id="2026-12-04-restore-attributes"></a>
## 图恢复节点属性调用合并

归档内路径：`docs/experiments/2026-12-04-restore-attributes.md`。类型：阶段记录。

<a id="2026-12-04-restore-pipeline"></a>
## 原生恢复流水线实现

归档内路径：`docs/experiments/2026-12-04-restore-pipeline.md`。类型：阶段记录。

<a id="2026-12-04-restore-prepared"></a>
## 预热准备数据交接：Framework + Runtime 协同恢复

归档内路径：`docs/experiments/2026-12-04-restore-prepared.md`。类型：阶段记录。

<a id="2026-12-04-restore-retained"></a>
## 保留完整预热exec，资源就绪后绑定内存节点

归档内路径：`docs/experiments/2026-12-04-restore-retained.md`。类型：阶段记录。

<a id="2026-12-04-restore-source-graph"></a>
## 完整CUgraph预热复用，真实内存绑定后实例化

归档内路径：`docs/experiments/2026-12-04-restore-source-graph.md`。类型：阶段记录。

<a id="2026-12-04-restore-weight-overlap"></a>
## 图恢复提前到权重填充之前

归档内路径：`docs/experiments/2026-12-04-restore-weight-overlap.md`。类型：阶段记录。

<a id="snapshot-readme"></a>
## Ember 原型

归档内路径：`README.md`。类型：整理前快照。

<a id="snapshot-docs-native-tp-engine"></a>
## 原生持久化张量并行引擎

归档内路径：`docs/native-tp-engine.md`。类型：整理前快照。

<a id="snapshot-docs-team-status"></a>
## 当前状态与接续点

归档内路径：`docs/team/status.md`。类型：整理前快照。

<a id="snapshot-docs-team-interfaces"></a>
## 模块契约与资源责任

归档内路径：`docs/team/interfaces.md`。类型：整理前快照。

<a id="snapshot-docs-team-project"></a>
## 项目定位与架构

归档内路径：`docs/team/project.md`。类型：整理前快照。
