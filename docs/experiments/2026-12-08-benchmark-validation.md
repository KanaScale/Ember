# 统一 benchmark 的 CPU/GPU 验收

结论：AIPerf 0.14.0 已通过 Ember、正常 SGLang、vLLM 的真实短请求接口验收；保留旧三方 runner 的 SAVE/LOAD、模型微基准与资源计时，新体系补齐统一服务压测。新增 raw SSE 独立验收，避免 HTTP200、空流或 parser 不识别 token 时产生假成功。

## 配置与结果

假设：同一冻结输入、同一 Completions 客户端能在三框架取得完整输出，首个非空内容的原始单调时间戳应与 AIPerf TTFT 一致。只用 Qwen3-32B BF16、H20 GPU4–7、TP4、128输入/128输出、C1，各后端一次；不是吞吐优化对比。

| 后端 | 执行 | 完整输出/结束标记/usage | 与历史参考token ID一致 | raw TTFT |
|---|---|---|---|---:|
| Ember | 复用 comparison-v2 归档 LOAD，全部累计优化 | 通过，128/128 | 是 | 40.614116ms |
| SGLang | comparison-v2 正常配置 native | 通过，128/128 | 是 | 77.456353ms |
| vLLM 0.33.0 | 已有环境 native | 通过，128/128 | 是 | 46.258919ms |

三者均为128个内容chunk、`finish_reason=length`、完整`[DONE]`，usage均为128输入+128输出=256；raw首内容TTFT与AIPerf一致。输出文本及重新分词得到的token ID，与comparison-v2短请求参考输出完全一致。Ember每rank LOAD的capture/CUDA capture为0，源码/Runtime身份前后相同。

服务器主目录 `/home/kanascale/Ember`，HEAD `a91a1bc`，原有benchmark与comparison-v2未提交成果保留，未改`ember/**`。实际环境：Ember/SG使用Torch2.14.1+cu130、Transformers5.19.0、FlashInfer0.7.4；vLLM环境使用Torch2.14.0+cu130、Transformers5.20.2、FlashInfer0.7.2.post1。vLLM首次编译曾打印共享内存等待提示，随后正常完成，无需更改执行策略或重测；没有升级依赖。

## 本次完善

- 新增`stream_audit.py`：逐请求检查Completions文本、非空内容、finish_reason、原始usage、`[DONE]`和时间顺序，拒绝流内错误、token-ID JSON冒充文本、DONE后数据；独立重算TTFT，与AIPerf核对到1微秒容差。
- 正常结束不再仅依赖AIPerf退出码/HTTP状态/汇总usage。空首chunk不计TTFT，0或错误TTFT不能通过。错误保存在`run.json`和日志中。
- 新增可重复的CPU`conformance`入口，真实AIPerf访问原生接口+假引擎；正常并发/预热/到达率通过，HTTP200空流与流内错误均拒绝。26项CPU检查通过，包含Unicode、输入冻结、口径、错误、allocation与结果分组。
- 新增`gpu_smoke`入口，复用`experiments/three_way_metrics.py`的准备环境、Ready和本任务进程清理，不复制旧实验源目录、不重建SAVE。支持当前allocation、到期前清理、固定单配置验收与完整原始记录；原生Ember入口可保存LOAD证据。
- 标记`purpose=protocol-smoke-only`，与正式性能数据分组隔离；报告明确不可用于性能排名。最终增量中的版本记录和报告分组只做CPU验证，GPU执行/协议路径沿用本次已通过代码。

## 证据与复现

- GPU：`experiments/runs/benchmark-gpu-smoke-20261208/`。重点看`results.json`、`cleanup.json`、`identity-{before,after}.json`、`package-versions.json`、`report-audited/`及各后端的`client/measure/profile_export_raw.jsonl`、`output-check.json`。
- CPU：`experiments/runs/benchmark-conformance-20261208/conformance.json`，正常记录在`valid/`，失败记录在`empty/`和`error/`。
- 本地证据：`experiments/results/benchmark-validation-20261208/artifacts.tar.gz`。使用方式见[benchmark入口](../../benchmarks/README.md)。
- 原reserve：`r_b77081e892dd4acdbf597e8dbadc5539`，GPU4–7，2026-12-08 14:00–18:00（北京时间）。本次直接复用，没有创建claim；已清理全部本任务GPU作业，scheduler复核四卡进程为空，reserve保留。

边界：仅验收此短请求的协议、输出及计时链路，不代表三框架通用正确性或性能排名。Ember为LOAD、SG/vLLM为native，依赖版本及显存预算不同，不作为LOAD性能对照；大并发、长上下文、持续到达的GPU验收仍待后续明确实验。新体系保留独立OpenAI适配入口，并未改用截图提及的SGLang parser；它解决标准服务客户端接入，旧runner仍负责细粒度模型实验。当前只支持greedy单字符串Completions，流式取消和完整Chat API不在本次范围。
