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

在同卡、10 ms 错峰下运行一组 full→FlashInfer chunk 配对，[原始摘要](../../experiments/results/h20-2026-11-28-paged-prefill-stagger10-pair1/summary.json)的两次运行均通过，chunk/decode 交错 3 次。full 的长请求 TTFT、短请求 TTFT、短请求完成时间分别为 18.0、25.1、152.7 ms；FlashInfer chunk 分别为 127.4、26.5、208.1 ms。chunk 减 full 为 +109.5、+1.4、+55.4 ms。单组结果仍显示明显的完整响应成本；与[此前 PyTorch chunk 的三组配对](history.md#2026-11-28-h20-mixed-prefill-stagger)跨实验比较不能证明算子替换有稳健收益。

## 同卡 backend 配对与 LOAD→HTTP（16:51–16:57）

随后在 h20 GPU 6、同一模型上运行三组交替顺序的 PyTorch chunk 与 FlashInfer paged chunk 对照，chunk size 16、目标错峰 10 ms。[六次运行的原始摘要与日志](../../experiments/results/h20-2026-11-28-chunk-backends-stagger10-3pairs/summary.json)均通过各自的 Hugging Face token 检查，并观察到 3 次 chunk/decode 交错。服务器上部署的是较早版本的套件，它没有保存跨 backend 的 token 序列比对或 plan 分段时间；这里只能报告各运行分别与参考一致，以及 FlashInfer 的 plan 总时间。

| FlashInfer chunk 减 PyTorch chunk | 配对 1 | 配对 2 | 配对 3 |
| --- | ---: | ---: | ---: |
| 长请求 TTFT | -6.5 ms | -30.0 ms | -12.4 ms |
| 短请求 TTFT | +2.1 ms | +3.1 ms | +1.4 ms |
| 短请求完成时间 | -5.5 ms | -57.4 ms | -16.8 ms |

FlashInfer 每轮调用 5 次 plan，累计 CPU 墙钟时间 1.00–1.04 ms，计时包括现有实现的 metadata 准备与 `wrapper.plan()`，GPU 操作可能异步。替换 attention 算子给长请求和短请求完成时间带来一致方向的收益，但短请求首 token 有小幅回退；完整响应仍远慢于上面的整段 prefill 单组结果，继续优化应优先减少独立整模型 forward 次数。当前服务器版本无法拆出 metadata、张量构造与 wrapper plan 的占比。

复用本页正确性验收产生的 archive，在新进程以 Foundry LOAD 启动 HTTP 服务，并发发送四个跨页长 prompt、每个生成 4 token。[HTTP 原始结果](../../experiments/results/h20-2026-11-28-paged-prefill-http-native-deps/http_batch.json)为 `passed=true`：四路 token 前缀与 HF 参考一致，计划 batch 1/2/3、Graph replay bucket 1/2/4，执行 16 次 paged chunk prefill 与 16 次 plan。服务器已自动关闭。首次启动遗漏仓库要求的 `LD_LIBRARY_PATH=/home/kanascale/envs/foundry-native-deps/lib`，在 Foundry 导入阶段失败且没有性能数据；补齐后通过验收。仍需更长 context 与不同模型配置的验证。当前 paged chunk 不作为默认 prefill 路径。

本轮配对 claim `c_55623fab1b254316a775d979b01d7c7b`（北京时间 16:51:54–16:53:16），LOAD→HTTP 成功 claim `c_c315d9dc3d2746a7b636355644c13c3b`（16:56:38–16:57:12），首次失败 claim `c_c2be2f9be94f47d8b28b72c5a36c4e38`（16:55:17–16:55:49）；均为 GPU 6，作业结束后已释放。

配对测量使用的命令形式：

```bash
CUDA_VISIBLE_DEVICES=<已分配的物理 GPU ID> python -m experiments.mixed_prefill_suite \
  --model <同一个 Qwen3-1.7B 模型目录> --output <新的结果目录> \
  --pairs 3 --stagger-ms 10 --prefill-chunk-size 16 --compare-chunk-backends
```

本地新版套件可逐配对检查完整 token 序列，并把 `chunk_attention_plan_seconds` 拆成页表生成、CPU 张量构造和 `wrapper.plan()` 三段。以下同步后的复测已取得这些字段；两版计时都是 CPU 墙钟时间，不能直接视为 GPU kernel 时间。

## 同步后复测：plan 分段（19:00–19:02）

服务器 `/home/kanascale/Ember` 同步到 `ca263e3` 后，在 h20 GPU 6 用同一 Qwen3-1.7B、chunk size 16、目标 10 ms 错峰运行三组交替顺序的 PyTorch chunk 与 FlashInfer paged chunk。新套件检查每组两种后端的**完整 8-token 序列相同**，六轮均通过前 4 个参考 token 和 KV 回收检查，并观察到 chunk/decode 交错。[原始摘要和每轮 stdout/stderr](../../experiments/results/chunk-plan-stages-2026-11-28-3pairs/summary.json)已归档。

| FlashInfer chunk 的 5 次 plan 累计 CPU 墙钟 | 三轮中位数 |
| --- | ---: |
| 页表 metadata 生成与校验 | 0.029 ms |
| CPU 张量构造 | 0.049 ms |
| FlashInfer `wrapper.plan()` | 0.942 ms |
| 合计 | 1.023 ms |

三个阶段在每轮相加等于总计。`wrapper.plan()` 占约 92%，页表生成与张量构造合计约 0.078 ms；即使完全去掉后两者，也不足以解释当前约 200 ms 的短请求完成时间。下一步应优先验证减少独立整模型 forward 次数与真实混合执行，而非先优化页表 Python 循环。这里的 `wrapper.plan()` 是 CPU 调用墙钟，不隔离异步 GPU work。

配对中 FlashInfer 减 PyTorch 的长请求 TTFT 为 -9.1、-5.6、-24.3 ms；短请求完成时间为 -10.5、-6.0、-37.1 ms；短请求 TTFT 为 +1.3、+2.1、-3.0 ms。这些与先前三组配对的方向大体相近，但幅度仍有波动。实际记录的客户端错峰为 10.84–10.93 ms，包含提交调用与 tokenizer 时间，不等于服务器入队时间。

本轮 claim `c_ad9a501500b648658e5950caaabb970d`（GPU 6，北京时间 19:00:18–19:01:59）已在所有进程退出、设备监测为空后释放。

GPU claim `c_a0938c0d61c446ffaf76ab96d5a2432f`（北京时间 10:54:43–10:57:55）用于跨模式验收；`c_17cd4839fefa4184826aad6516471bde`（10:58:48–10:59:25）用于单组延迟探索。均为 GPU 6，即时领取，结束后已释放。
