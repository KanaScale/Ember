# 原生双缓冲权重传输，反序对照 Ready 提前 272 ms

后续[独立 C64 稳态验收](2026-12-12-steady-transfer.md)已完成。原流水线和原生传输的稳态吞吐分别为 1674.17 和 1677.64 token/s，未观察到回退。

**保留原生批量传输。** Qwen3-32B BF16 TP4 的两组配对 LOAD 均有收益。CUDA 初始化更接近的反序对照中，Ready 7.403 → 7.131 秒，首个正确 32 token 请求完成 7.862 → 7.598 秒。最慢 rank 的权重流水线从 3.513 降到 1.717 秒。

## 实际服务结果

h20 H20 4–7，B64，context 4096，17 个权重分片页缓存全热，LOAD 预算 32008 MiB/卡，449 组物理 KV。沿用[合并 TP 缓冲区和精简规划](2026-12-12-packed-tp.md)的累计配置，开启双 InitPlan、提前 H2D、延后等待、存储就绪即读、CuTe 与 FlashInfer 离线准备、精确 norm、CUDA 和 tokenizer 并行、meta 预热、权重期 8 线程及服务期 4 线程。保留紧凑参数、共享工作区、弹性 KV、reduce-norm、并行 prefill、合批与融合、首 token 直连、mixed 2048 和 4 ms 接纳。每对仅切换传输实现。

| 执行顺序 | HTTP Ready | 首段内容 | 首请求完成 | 请求至首段 | 后续 C4 token/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| ① 原生 | 6.933 s | 7.141 s | 7.382 s | 207 ms | 432.81 |
| ② 原流水线 | 7.625 s | 7.857 s | 8.103 s | 232 ms | 428.87 |
| ③ 反序原流水线 | 7.403 s | 7.614 s | 7.862 s | 211 ms | 426.82 |
| ④ 反序原生 | **7.131 s** | **7.355 s** | **7.598 s** | 224 ms | 432.83 |

前三列按 h20 单调时钟从 Popen 计至健康检查成功、SSE 首段非空文本和 DONE。首轮最晚 CUDA 初始化为 2.511 / 2.710 秒，原生在读权重前已经领先约 202 ms，故补反序。反序 CUDA 初始化为 2.499 / 2.494 秒，Ready 缩短 **3.67%**，首请求完成缩短 **3.36%**。四组最满卡的 Ready 最近采样、首请求峰值及发出首请求至 C4 完成的峰值均为 18163.69、18165.69、18185.69 MiB。

## 改了什么，还能省多少

[WeightPipeline](../../ember/weights/weight_pipeline.py) 继续用原有 safetensors 切片、两个 64 MiB pinned 槽、独立传输流和最终参数视图。读取线程把 707 个视图一次交给传输线程。[绑定代码](../../ember/weights/native_weights.py) 检查形状、类型、行跨度和目标容量，持有文件映射到传输完成。[原生循环](../../runtime/weight_transfer/transfer.cpp) 在一次释放 Python GIL 的调用中按行搬运 717 块共 16382076928 字节，交替填槽与异步 H2D，只清零词表尾部。每次提交前等待前一块传完，返回前排空本流，保留原有图交接和全组 Ready 边界。

反序对照取四 rank 最晚时刻，读权重从 3.412 提前至 3.379 秒，权重完成从 6.897 提前至 5.096 秒，图提交从 7.156 提前至 6.850 秒，图交接从 7.326 提前至 7.042 秒。权重和图准备原本已大幅重叠，两次原生权重都比图提交早 1.57–1.75 秒完成。继续缩短拷贝耗时的直接空间已小。更值得研究的是减少图提交前的串行工作，反序原生组每 rank 的精确 norm 准备仍需 1.10–1.15 秒，主通信准备仍需 1.53–1.61 秒。

另有四项试验已撤回。提前导入 CUTLASS 使原配置 Ready 多 43 ms，缩短 Python 线程切换间隔多 73 ms。OpenMP 被动等待使首请求提前 40 ms，C4 从 425.87 降到 415.08 token/s。原生传输下提前注册 `ml_dtypes` 仅比首轮原生快 28 ms。这些探索与正式对照分开记录。

## 复现与证据

- h20 主工作区 `d30644f` 加未提交改动，四组正式 LOAD 及 GPU 探针的 tracked diff 摘要为 `cf5bc6f065d7`，415 项文件哈希一致。Runtime v4 `61afdcf610d3`，BLAS native-v2 `eff055342e65`，传输库 `eb0838c876b0`，FlashInfer 0.7.4。复用 `experiments/runs/first-use-20261212-next-paired/archive-aot`，complete.json 摘要 `49a1ce44fcc1`，每次 LOAD 前后归档一致。未增加权重副本或 SAVE 成本。
- 134 项 CPU 测试通过。[GPU 探针](../../experiments/load_init_ablation/check_transfer.py) 的 11 个分块逐位通过，覆盖跨步和连续输入、空分片、词表补零、向量与槽复用。四组正式及五组探索共 45 条全文与历史参考一致，每 rank 恢复 7 张 decode 图和 22 张 prefill 图，零 LOAD 捕获、零模型预热前向和零 KV 抢占。
- [逐卡数据](../../experiments/results/native-weight-20261212/analysis.json)和[证据包](../../experiments/results/native-weight-20261212/evidence.zip)包含所有组的命令、版本、差异、采样和日志。解压后用 `python -B experiments/load_init_ablation/audit_transfer.py <解压目录>/runs` [离线复算](../../experiments/load_init_ablation/audit_transfer.py)。

在 h20 的[验收环境](../team/server-workspace.md)下，用 g++ 11.4 和 CUDA 13 离线构建到新目录。已有验证库在 `experiments/runs/native-weight-20261212/libember_transfer.so`。复用已有库时直接设置 `LIB`，跳过构建。为[采集脚本](../../experiments/load_init_ablation/run.py)指定新的 `RUN_NAME` 和当前有效的 GPU 4–7 分配 `LEASE`。基线去掉最后的 `--native-transfer`。

```bash
LIB="experiments/runs/${BUILD_NAME:?}/libember_transfer.so"
mkdir "$(dirname "$LIB")" && g++ -O3 -std=c++17 -Wall -Wextra -Werror -fPIC -shared -fopenmp \
  -I/usr/local/cuda/include runtime/weight_transfer/transfer.cpp -L/usr/local/cuda/lib64 -lcudart -o "$LIB"

PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=4,5,6,7 python -B experiments/load_init_ablation/run.py \
  "experiments/runs/${RUN_NAME:?}" "${LEASE:?}" early --pack-tp-buffers \
  --archive-aot experiments/runs/first-use-20261212-next-paired/archive-aot \
  --transfer-library "$LIB" --native-transfer
```

单模型热缓存，两次顺序相反的对照。首轮 Ready 少 691 ms、首请求少 721 ms，包含初始化波动，反序请求自身到首段多约 13 ms。C4 仅观察短请求，稳态另测。沿用启动图集，未混入另一套混合分桶、私有 FA3 与 cohort 调度，未用额外打包的 rank 权重。新路径默认关闭，仅验证上述平台、数据布局与依赖。GPU 4–7 已清空，原预约自然到期，后续 claim 已释放。
