# Ember 单会话接手入口

新会话先读 [AGENTS.md](../../AGENTS.md)、[项目与架构](project.md)、[当前状态](status.md)，检查实际 git 状态，再看[本轮复盘](retrospective-2026-11-30.md)。涉及实现时按需读[接口契约](interfaces.md)、[架构决策](decisions.md)和相关源码。原始实验与历史[任务索引](tasks/README.md)供追溯，不要求通读。

当前采用单会话接续，不使用多 Agent。原 Custom Agent 配置、协作流程及模板已归档到本地 `archives/multi-agent-team-2026-11-30.zip`；历史技术报告、实验记录、代码和未提交成果继续保留。工作进展由当前会话更新状态和契约；新会话从项目文档接手。

本地旧运行目录与一次性备份已按[归档清单](../../archives/README.md)打包；仍在使用的源码、测试依赖、实验原始证据和明日 GPU 入口留在原路径。
早期增量实验文档另见[历史实验索引](../experiments/history.md)和 `archives/history_experiments.zip`；当前核心证据与在研记录仍在 `docs/experiments/`。
