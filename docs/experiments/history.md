# 历史实验文档索引

以下 26 份增量验证、早期基线与中间诊断已打包到仓库本地的 [实验历史压缩包](../../archives/history_experiments.zip)。原始路径和 SHA256 见[清单](../../archives/history_experiments-manifest.json)。解压到仓库根目录可恢复原路径；不要覆盖当前同名工作文件。

保留在 docs/experiments/ 的是当前结论所需的核心证据、测量方法与 11 月 30 日至 12 月 1 日的在研记录。归档不改变这些历史实验的事实和版本边界。

| 历史文件 | 原标题 |
| --- | --- |
| <a id="2026-11-27-h20-archive-inventory"></a>2026-11-27-h20-archive-inventory.md | Foundry archive 文件组成（2026-11-27） |
| <a id="2026-11-27-h20-batch"></a>2026-11-27-h20-batch.md | Ember 多请求与 Graph batch 验证（2026-11-27） |
| <a id="2026-11-27-h20-chunk-prefill"></a>2026-11-27-h20-chunk-prefill.md | 分块 prefill 的首轮 GPU 验证（2026-11-27） |
| <a id="2026-11-27-h20-flashinfer"></a>2026-11-27-h20-flashinfer.md | Ember FlashInfer decode 与 Foundry 恢复实验（2026-11-27） |
| <a id="2026-11-27-h20-full-prefill"></a>2026-11-27-h20-full-prefill.md | 整段 prompt prefill 的正确性与初步性能（2026-11-27） |
| <a id="2026-11-27-h20-prefill-profile"></a>2026-11-27-h20-prefill-profile.md | FlashInfer Graph prefill 初步测量（2026-11-27） |
| <a id="2026-11-27-h20-vllm-fork-smoke"></a>2026-11-27-h20-vllm-fork-smoke.md | Foundry-vLLM fork 的同模型可行性检查（2026-11-27） |
| <a id="2026-11-28-h20-ember-http-streaming"></a>2026-11-28-h20-ember-http-streaming.md | Ember 流式 HTTP 服务 GPU 验收（2026-11-28） |
| <a id="2026-11-28-h20-mixed-prefill-stagger"></a>2026-11-28-h20-mixed-prefill-stagger.md | 错峰到达的长短混合请求（2026-11-28） |
| <a id="2026-11-28-h20-prefill-stage-cost"></a>2026-11-28-h20-prefill-stage-cost.md | 长短混合请求的同步分段计时（2026-11-28） |
| <a id="2026-11-28-h20-sglang-baseline"></a>2026-11-28-h20-sglang-baseline.md | SGLang 0.5.23 流式基线与混合 chunk 检查（2026-11-28） |
| <a id="2026-11-28-h20-sglang-tp2-custom-ar"></a>2026-11-28-h20-sglang-tp2-custom-ar.md | h20：SGLang TP2 Custom AllReduce 原生开关筛选 |
| <a id="2026-11-28-h20-upstream-http-comparison"></a>2026-11-28-h20-upstream-http-comparison.md | 上游服务统一 HTTP 边界初查（2026-11-28） |
| <a id="2026-11-28-h20-vllm-clean-baseline"></a>2026-11-28-h20-vllm-clean-baseline.md | Foundry-vLLM 隔离 worktree 流式基线（2026-11-28） |
| <a id="2026-11-28-h20-vllm-clean-prep"></a>2026-11-28-h20-vllm-clean-prep.md | Foundry-vLLM 隔离基线准备（2026-11-28） |
| <a id="2026-11-28-h20-vllm-upstream-baseline"></a>2026-11-28-h20-vllm-upstream-baseline.md | 上游 vLLM 0.33.0 流式基线（2026-11-28） |
| <a id="2026-11-29-h20-flashinfer-tactics"></a>2026-11-29-h20-flashinfer-tactics.md | H20：FlashInfer V2 tactics 原生收益筛选 |
| <a id="2026-11-29-h20-foundry-graph-switch"></a>2026-11-29-h20-foundry-graph-switch.md | 新版 Foundry Graph 切换策略验证 |
| <a id="2026-11-29-h20-foundry-template-model"></a>2026-11-29-h20-foundry-template-model.md | Qwen3-32B TP4：跨 rank 模板归档的真实模型验证 |
| <a id="2026-11-29-h20-rank-template-proof"></a>2026-11-29-h20-rank-template-proof.md | 跨 rank Graph Template：语义绑定原型与双 GPU 验收 |
| <a id="2026-11-29-h20-sglang-push-output-diagnostic"></a>2026-11-29-h20-sglang-push-output-diagnostic.md | h20：Custom push 流式输出分歧诊断 |
| <a id="2026-11-29-h20-sglang-tp2-torch-symm"></a>2026-11-29-h20-sglang-tp2-torch-symm.md | h20：SGLang TP2 Custom 与 torch symmetric memory 原生对照 |
| <a id="2026-11-29-h20-sglang-tp4-native"></a>2026-11-29-h20-sglang-tp4-native.md | h20：TP4 原生通信筛选与输入指针表证据 |
| <a id="2026-11-29-h20-vllm-load-branch"></a>2026-11-29-h20-vllm-load-branch.md | 正式 LOAD 中保持 Graph 不变的编译分支对照 |
| <a id="2026-11-29-sglang-custom-ar-restore-analysis"></a>2026-11-29-sglang-custom-ar-restore-analysis.md | SGLang Custom AllReduce 的 LOAD 恢复切入点 |
| <a id="2026-11-29-sglang-tp4-pull-analysis"></a>2026-11-29-sglang-tp4-pull-analysis.md | TP4 pull：由真实派发收窄恢复协议 |
