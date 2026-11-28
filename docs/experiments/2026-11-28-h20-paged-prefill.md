# FlashInfer paged chunk prefill 原型验证（2026-11-28）

在 Ember 现有分页 KV cache 上增加了可选的 `--chunk-attention flashinfer`。当前路径仍是每轮一个 chunk 的整模型 forward，但每层 attention 在写入当前 chunk 的 K/V 后，使用 FlashInfer 0.6.13 的 `BatchPrefillWithPagedKVCacheWrapper` 读取同一份分页 KV；wrapper 的 `plan()` 每个 chunk 调用一次、跨模型层复用。默认 `--chunk-attention torch` 保留原实现。FlashInfer workspace 在 decode Graph materialize 后建立，不属于已捕获的 Graph 资源。接口设计参考 [FlashInfer 官方 paged prefill 文档](https://docs.flashinfer.ai/api/attention.html)，实际参数以 h20 安装的 0.6.13 签名核对。

## 正确性

h20 GPU 6、Qwen3-1.7B BF16、FlashInfer decode、KV block size 16、max context 64、32 个 KV blocks，运行 `batch_suite --boundary --prefill-chunk-size 16 --chunk-attention flashinfer`。[摘要与逐阶段日志](../../experiments/results/h20-2026-11-28-paged-prefill-suite/summary.json)已保存；大型 Foundry archive 只保留在服务器。

| 阶段 | 结果 | chunk plan | 结束后可用 KV blocks |
| --- | --- | ---: | ---: |
| Hugging Face 两组参考 | 成功 | — | — |
| Ember eager | 输出与参考一致 | 17 | 31 |
| 原生 CUDA Graph | 输出与参考一致，decode Graph replay | 17 | 31 |
| Foundry SAVE | 输出与参考一致，decode Graph replay | 17 | 31 |
| 独立进程 Foundry LOAD | 输出与参考一致，decode Graph replay | 17 | 31 |

`all_passed=true`。原生 Graph、SAVE、LOAD 的 replay bucket 计数均为 batch 1: 8、batch 2: 2、batch 4: 1。此前还单独运行一次 eager 跨页检查，[原始输出](../../experiments/results/h20-2026-11-28-paged-prefill/eager.json)的 token 与已保存的 Hugging Face 参考一致。h20 上 22 项 CPU 测试全部通过，包括非连续物理页和半页 chunk 的页表检查。这里验证了本组 prompt 的输出 token 与 KV 回收；尚需更广的上下文长度和 LOAD→HTTP 并发验证。

## 初步延迟

在同卡、10 ms 错峰下运行一组 full→FlashInfer chunk 配对，[原始摘要](../../experiments/results/h20-2026-11-28-paged-prefill-stagger10-pair1/summary.json)的两次运行均通过，chunk/decode 交错 3 次。full 的长请求 TTFT、短请求 TTFT、短请求完成时间分别为 18.0、25.1、152.7 ms；FlashInfer chunk 分别为 127.4、26.5、208.1 ms。chunk 减 full 为 +109.5、+1.4、+55.4 ms。单组结果仍显示明显的完整响应成本；与[此前 PyTorch chunk 的三组配对](2026-11-28-h20-mixed-prefill-stagger.md)跨实验比较不能证明算子替换有稳健收益。

下一轮在同卡交替运行 PyTorch chunk 与 FlashInfer chunk，并单独记录每个测量组的 FlashInfer `plan()` 耗时；然后决定继续优化 page metadata/plan，还是转向减少整模型 forward 次数的混合执行。Foundry LOAD→HTTP 并发和更长上下文也需验收。当前版本不应作为默认 prefill 路径。

无 GPU 期间已补齐对照入口，下一次领取单卡后可运行：

```bash
CUDA_VISIBLE_DEVICES=<已分配的物理 GPU ID> python -m experiments.mixed_prefill_suite \
  --model <同一个 Qwen3-1.7B 模型目录> --output <新的结果目录> \
  --pairs 3 --stagger-ms 10 --prefill-chunk-size 16 --compare-chunk-backends
```

套件在独立进程中交替运行 PyTorch 与 FlashInfer chunk，逐配对检查长、短请求的完整输出 token 序列，并保存各次实际错峰间隔。`chunk_attention_plan_seconds` 现覆盖页表生成、CPU 张量构造和 FlashInfer wrapper `plan()`；三段分别写入 `chunk_attention_plan_stages_seconds`。这些值是 CPU 侧墙钟时间，GPU 操作可能异步，不能直接当成 GPU kernel 时间。配对差值和各阶段中位数写入 `summary.json`。本段只记录实验准备，不表示已得到新的 GPU 测量结论。

GPU claim `c_a0938c0d61c446ffaf76ab96d5a2432f`（北京时间 10:54:43–10:57:55）用于跨模式验收；`c_17cd4839fefa4184826aad6516471bde`（10:58:48–10:59:25）用于单组延迟探索。均为 GPU 6，即时领取，结束后已释放。
