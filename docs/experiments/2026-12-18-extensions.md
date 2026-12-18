# P42–P45 服务、量化与投机解码

2026-12-18 · h20 · `7d4aca8` 加工作区修改。**四项功能已通过代表配置验证。MTP 的主要成本来自逐步执行验证和草稿网络。将两者放进同一张持久化图后，计数请求从 248.3 提高到 260.2 输出 token/s。** 原 BF16 TP4 C64 获得 1890.3 输出 token/s，133 条输出与既有参考一致。

## 新进程 LOAD

| 阶段与证据 | 模型和配置 | Ready 秒 | 输出 token/s | 请求峰值 MiB/卡 |
| --- | --- | ---: | ---: | ---: |
| [P42](../../experiments/results/extensions-20261218/front.json) | Qwen3.5-0.8B，GPU 4，4 路 HTTP | 2.821 | 见延迟 | 2342.8 |
| [P43](../../experiments/results/extensions-20261218/experts.json) | Qwen3-30B-A3B，GPU 4，INT8 专家，C4 | 14.815 | 439.4 | 31916.8 |
| [P44](../../experiments/results/extensions-20261218/lora.json) | Qwen3-32B INT8，GPU 0–1，DP2 × TP1，C8 | 10.730 | 307.3 | 34840.8 |
| [P45 普通图](../../experiments/results/extensions-20261218/mtp.json) | Qwen3.5-0.8B，GPU 0，C1 | 2.962 | 248.3 | 2342.8 |
| [P45 验证图](../../experiments/results/extensions-20261218/mtp.json) | 同上，单步 MTP | 2.980 | 260.2 | 2444.8 |
| [主线回归](../../experiments/results/extensions-20261218/tp4.json) | Qwen3-32B BF16，GPU 0–3，TP4 C64 | 4.673 | 1890.3 | 32563.7 |

Ready 从 h20 创建进程前的单调时钟计到引擎就绪。P43–P45 每组预热一批，再连续计时四批，每请求 32 个输出 token，逐批对照 token，抢占均为零。请求峰值取就绪后 NVML 相对空闲基线的最大单卡增量。P43、P44、P45 验证图的 SAVE 就绪分别为 17.652、16.788、5.055 秒。LOAD 均零捕获。

## 关键证据

- **P42**　[HTTP 实验](../../experiments/extension_front.py)同时发短请求、长提示、每次读后等待 12 ms 的慢请求和主动断连请求。短请求 108.7 ms 收到首段非空文本、159.2 ms 完成，长提示首段 144.9 ms，慢读 1.381 秒完成。四请求平均排队 23.2 ms，生产首 token 92.0 ms，每请求平均 TPOT 再取均值为 10.0 ms。增量消费 140 个 token，记录一次断连，队列和递归槽全部释放。CPU 另验队列满时保留最终快照和 UTF-8 跨 token 断点。
- **P43**　[离线转换](../../ember/weights/quantize_experts.py)处理 16 个分片、48 层、18432 个专家投影，含比例的专家存储由 57.982 GB 降至 29.035 GB，减少 49.9%。[整模型实验](../../experiments/extension_moe.py)复用路由与专家分片，按选中专家计算，SAVE 和 LOAD 四路输出相同。独立算子检查以归一化词嵌入驱动首层真实路由器，5 个 token 各选 8 路，共 31 个专家。与相同量化权重的 FP32 参考相比，相对 L2 误差 1.45×10⁻⁴，临时显存 0.96 MiB。
- **P44**　[双副本实验](../../experiments/extension_lora.py)用首层 q、v、o 的受控 rank-2 因子。首个 token 发出后换槽，在途 64 个 token 保持不变。新请求输出随版本改变，再切回与原版相同。两副本最终摘要和槽号相同，旧版引用清零，基础请求保持原输出。四条基础和四条适配请求混合计时。CPU [独立参考](../../tests/test_lora_versions.py)对比反量化权重加低秩增量的 logits。
- **P45**　[分布测试](../../tests/test_rejection.py)目标为 10% / 30% / 60%，模型草稿校正后为 10.04% / 29.51% / 60.45%，查表为 10.09% / 30.14% / 59.77%，各抽 10000 次。[TP4 验证](../../experiments/extension_speculative.py)故意截短一份词表返回，回滚一次后 24 个 top-1 输出与常规解码一致。
- **P45 MTP**　[Qwen3.5 的草稿层输入顺序](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5_mtp.py)用于核对移位嵌入和目标隐藏态。[Ember 实现](../../ember/models/mtp.py)将双位置验证、第一位置的递归检查点和下一草稿放进同一张图。首版 eager 为 85.3，对应普通图为 248.5。改造后 [LOAD 对照](../../experiments/extension_mtp.py)接受 14/17 个提案，回滚 3 次，32 个输出完全一致，吞吐 +4.8%，显存 +102 MiB。非贪心温度 0.8、top-k 16、top-p 0.9、种子 41，接受 5/9，输出可复现。

## 复现入口

[接口与布局](../team/interfaces.md#流式响应量化专家与版本切换) · [投机请求与部署](../team/interfaces.md#投机解码) · [分配及测量脚本](../../experiments/extension_allocation.py)。h20 `experiments/runs/extensions-20261218/{front1,moe1,lora1,mtp1,mtp2,ext}` 保留逐组源码与 Runtime 哈希、工作区差异、日志和释放记录。使用 Foundry runtime-v4。普通混合图来自 `text-tasks-20261217/batch2/hybrid/archive`，P43、P44、P45 分别用自身 SAVE。P43、P44 均启用权重索引、非融合初始化计划、重叠加载、FlashInfer 和快速解码。h20 CPU 155 项通过，另 1 项 Node.js 客户端测试在 Windows 通过。

主线使用 `service-20261217/archive-p17a`，启用原生执行镜像、权重恢复和传输计划、预填充图与 AOT、分数图、弹性 KV、混合调度与 token 中继。LOAD 预算 32008 MiB，450 个 KV 组。沿用 [C64 负载](2026-12-12-steady-transfer.md)，计时 34.669 秒共 65536 个输出 token，有效并发 64，零抢占。详见 `service-20261217/native-p19aext-{service,bench}`。

**边界**　P42 慢读没有打满实际套接字缓冲区。P43 临时显存为独立算子值，整模型 NVML 采样覆盖就绪至退出。P43、P44 检查执行一致性，尚未量化相对 BF16 的任务质量损失或多卡专家通信成本。P45 仅显式启用，当前按单请求执行，非贪心仍用 eager 验证。计数提示的短窗口收益不能外推到多请求或其他负载。主线和前次 4–7 卡组不同，本次 4–7 有其他任务，跨组数据仅供参考。各阶段有独立源码记录，早期验证未用最终版本重跑。
