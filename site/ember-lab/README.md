# Ember Research Lab Site

本站是公开访问的静态 Sites 项目。**Ember 主仓库中的这个目录是源码**；`sites/ember-lab/` 是独立的 Sites Git 发布检出目录，已从主仓库忽略。站点以 Ember 文档作为证据来源；卡片摘要维护在 `dist/data.js`，每条记录都链接到对应的仓库文件。更新实验结论时先更新仓库文档，再同步摘要与 `updated` 日期。

本地检查：

```bash
node scripts/verify.mjs
node scripts/serve.mjs
```

发布前从 Ember 主仓库根目录运行 `node site/ember-lab/scripts/sync-deploy.mjs`，将源码复制到 Sites 发布检出目录；然后在该目录运行 Sites 的 source workflow 保存和部署版本。该脚本不清理已删除的旧文件，删除资产时要在发布检出目录单独检查差异。

站点默认不采集访客输入，也不需要数据库、登录或外部运行时服务。它展示的是截至标注日期的研究状态；性能判断只依据带明确测量边界的实验记录。
实验页只列当前结论所需的核心证据与下一阶段进度。早期增量实验保存在主仓库的[历史索引](../../docs/experiments/history.md)和本地归档包中；本地源码更新不会自动发布到 Sites。
12 月 1 日的三份实验文档已在 GitHub 证据分支 `codex/site-experiment-sources-20261201` 发布；站点卡片链接到固定提交 `8ffca486` 中的 Markdown 文件，由 GitHub 正常渲染。原始 GPU 结果仍在本地工作区，未随站点发布。
