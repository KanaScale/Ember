# h20：TP4 原生通信筛选与输入指针表证据

## 结论

固定 SGLang fork `b8eab207d843333be3a5a6739678dd59fe47e89a`、Qwen3-32B BF16、H20 四卡下，原生 Custom 相对原生 torch symmetric memory 的四臂相邻配对吞吐优势为 **5.5%–12.4%**。独立 profiler 在四个 rank 中均观察到读取图输入指针表的 two-shot pull。这个候选值得进入真实 Foundry SAVE/LOAD 对照，但本报告没有 TP4 持久化或恢复收益的结论。

TP2 push 的[受控验收](2026-11-29-h20-sglang-push-controlled.md)不能直接推广到这里。保留现有 TP2 guard，未强制更改原生算法，也没有新增表项恢复机制。

## 负载与计时

GPU 4/5/6/7，单节点 TP4，FlashInfer attention，关闭 radix cache 和 AllReduce fusion；context 256，max-running 64，完整 decode Graph 覆盖 batch 1–64，禁止 padding，prefill eager。原生 Custom → Symm → Symm → Custom 四次独立服务，每臂并发 1/32/64、每请求固定 64 token、各三轮。使用 `/health` 等待 warmup 完成，健康检查不插入生成请求。

所有时间来自 h20 回环 SSE 客户端；GPU profiler 在另一组服务中单独采样，没有进入性能数字。

| 并发 | Custom ① tok/s | Symm ① | Symm ② | Custom ② | 相邻配对优势 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 124.995 | 111.233 | 111.316 | 124.898 | +12.373% / +12.201% |
| 32 | 2581.321 | 2441.118 | 2440.339 | 2574.546 | +5.743% / +5.499% |
| 64 | 3740.318 | 3494.442 | 3498.954 | 3727.150 | +7.036% / +6.522% |

配对分别是 Custom ①/Symm ①、Custom ②/Symm ②。服务端 e2e 同向；精确字段见[运行摘要](../../experiments/results/h20-2026-11-29-sglang-tp4-native/screen-summary.json)。不同 TP 配置的数字不可直接当作线性扩展效率：此处只比较 TP4 内的通信开关。

## 实际派发与源码解释

独立并发 64、每请求 16 token 的采样中，每个 rank 都有：

- Custom `all_reduce_1shot_push_kernel<BF16,4,...>`：129 次。
- Custom `all_reduce_2shot_pull_kernel<LoadStoreImpl<...,4,true>,...>`：1,935 次。
- Custom `all_reduce_2shot_pull_kernel<MultiCastImpl<...,4,false>,...>`：258 次。
- Symm `multimem_all_reduce_kernel<BF16,16>`：2,322 次。

这里两个 `true/false` 的含义必须按模板层级区分。`LoadStoreImpl` 的最后一个参数是 `kUseGraph`，C++ 在它为 true 时读取 `params.graph_params[rank]`；kernel 最外层最后的 true 是 PDL，不能混淆。[完整符号与 trace SHA256](../../experiments/results/h20-2026-11-29-sglang-tp4-native/dispatch-analysis.json)和[采样摘要](../../experiments/results/h20-2026-11-29-sglang-tp4-native/dispatch-summary.json)保存四 rank 的证据。

固定源码 `configs/custom_all_reduce_v2.py::_sm90_configs` 中，TP4 **graph** 的 push 阈值为 384 KiB，后续走 two-shot pull；该 graph 配置没有 multicast 范围。multicast 范围在 **eager** 配置中。Qwen hidden size 5120、BF16 每行 10,240 bytes，因此 batch 38 仍在 push 阈值内，batch 39–64 进入输入指针表 pull。不能把 eager 的 multicast 区间误套到 graph。trace 同时出现 multicast 与表项 pull，与不同阶段的原生选择相符；单靠未标注阶段的 trace 不对每个节点逐一认定 prefill/decode。

## 输出与边界

所有测量请求完成 64 token；并发 1 的序列一致，并发 32 的两种序列及 93/3 总计数在四臂相同。并发 64 则有 2–4 种序列，跨臂分布不同；**未通过严格输出等价**。不能复用 TP2 的分歧诊断替 TP4 自动免责，也不继续重复无控制计数扫描。若推进恢复，应直接在固定 prefill 的 batch 38/39/64 和 EOS 跨阈值负载验收。

[输出分布与吞吐分析](../../experiments/results/h20-2026-11-29-sglang-tp4-native/screen-analysis.json)保留完整序列摘要；同目录 `arm*-requests.json` 保留完整输入输出。原始日志和 trace 在 h20 `experiments/runs/tp4-native-screen-2026-11-29a` 与 `tp4-native-dispatch-2026-11-29a`，本地也有副本。

分配 `c_81164ef351014bd197782e1bb219c5c1` 于北京时间 16:38:17 获取，16:44:38 在四卡进程清空后全部释放。下一步先测真实 Foundry 的 TP4 替代路径与内核，再做最小的 SAVE 注册观察；只有实际发现 LOAD 缺失表项时才实施重建。
