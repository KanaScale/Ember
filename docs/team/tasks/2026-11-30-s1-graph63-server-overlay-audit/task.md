# graph 63 GPU smoke 前服务器 overlay 来源审计

- 状态：六文件只读内容审计完成；服务器其他 overlay/运行态未全核，未部署或运行 GPU。
- 主 Agent / 执行：当前主会话；本轮重建的 Foundry Integration Custom Agent。独立 Reviewer 后续按需核验。
- 目标：确认 h20 实际 Python import、合格 Foundry so/固定 fork commit 与相关 dirty overlay 的具体来源/差异，提出不会覆盖 `/home/kanascale/Ember` 或服务器固定 fork 工作树的隔离实验方案。仅为了后续 smoke 的版本身份，不自动升级基线。
- 已知：h20 env `/home/kanascale/ember-baselines/envs/sglang-foundry-push-probe/bin/python` import SGLang `/home/kanascale/ember-baselines/sglang-foundry-dep-b8eab`，HEAD `b8eab207...`；其 `decode_cuda_graph_runner.py`、`cuda_graph_setup.py`、`model_runner.py`、`eager_runner.py`、`flashinfer_backend.py`、`symm_workspace.py` 均 dirty。Foundry v2 so SHA256 `49df293a...43310` 匹配；`/home/kanascale/Ember` 也有大量 dirty/deleted 文件。主 Agent 只读 SSH 已核，此状态不能覆盖同步。
- 必读：`AGENTS.md`、`docs/team/{README,project,status,interfaces}.md`、本任务、S0 provenance、固定 fork/Foundry build 身份以及本轮静态准备/startup 任务。按需定向 `git diff --` 相关六文件和 `git status --short`，不要扫描或复制全部历史/日志。
- 可写白名单：仅 `docs/team/tasks/2026-11-30-s1-graph63-server-overlay-audit/integration-report.md`。服务器和其他本地文件只读，不创建 worktree/目录、不改包、不开 GPU。你并非独占代码库，不撤销他人改动，不再委派。
- 验收：逐文件说明服务器 dirty 与本地 fixed fork/拟 patch 的关系、是否已包含旧 Ember overlay/必要修复、具体冲突及可保留全部现有更改的隔离方案；给一份可执行但本轮不执行的最小同步/哈希核对计划。未知标未知。报告按模板落盘，返回简短摘要。
- 预算：一次定向审计；若 SSH 受限，记录实际失败并转本地材料，不重复无新信息尝试。GPU 无预约/作业；清理不适用。

## 主 Agent 验收记录

主 Agent 只读 SSH/SCP 将六份服务器源复制到全新本地证据目录并逐一核对 SHA256；Integration 独立比较该快照与固定 fork HEAD，六文件均仅 CRLF/LF 差异，无语义 overlay。该结论只覆盖六份文件，不证明其他包/运行态。保留服务器 dirty 工作树；后续使用隔离 fork 源树与精确 import/hash 门禁。见[Integration 报告](integration-report.md)和manifest（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/server-overlay-audit/manifest.json`）。
