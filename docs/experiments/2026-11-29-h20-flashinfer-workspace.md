# h20：FlashInfer per-stream workspace 的最小捕获验证

## 要回答的问题

通信恢复闭环结束后，下一候选是独立的 Kernel / Workspace 生命周期。[Foundry Issue #51](https://github.com/foundry-org/foundry/issues/51)报告 FlashInfer 0.7.4 GEMM 的首次 workspace 分配落在 Foundry capture 内而失败。先隔离实际分配函数，避免下载/启动完整 FP8 模型来调试同一个分配边界。

2026-11-29 核对上游发现，[PR #43](https://github.com/foundry-org/foundry/pull/43)已于 **11 月 28 日合并**，新实现改用 torch 原生 `CUDAGraph`；Issue #51 的旧回复“等待 #43”不能再当作最新状态。当前实验环境的 `foundry-core 0.1.0rc5` 仍是旧捕获实现，而已合并源码的项目版本字符串也仍为 rc5，故后续必须记录源提交/文件指纹，不能只比较包版本号。

## 最小实验

H20 单卡、Torch 2.14.1+cu130、FlashInfer 0.7.4、已安装 Foundry rc5。每个模式独立进程，调用真实 `flashinfer.utils._get_stream_cache_buf` 申请 4 KiB，再用两个普通 torch 算子读写该 workspace，capture 后 replay 并校验全部 256 个输出字节。没有实际 GEMM、模型或吞吐测试，也没有 SAVE 文件 / 独立 LOAD。

| 模式 | 准备位置 | 捕获与 replay | 结果 |
| --- | --- | --- | --- |
| 原生 torch | 首次申请发生在 capture 内 | 通过 | 256 个输出全部正确 |
| Foundry rc5 lazy | 首次申请发生在 capture 内 | 失败 | `torch.cuda.use_mem_pool` 找不到 torch 当前捕获图 |
| Foundry rc5 prepared | capture 前、**同一 stream** 调用分配函数 | 通过 | 256 个输出全部正确，cache 复用已准备地址 |
| Foundry rc5 wrong-stream | capture 前、另一个 stream 准备 | 失败 | 目标 stream 仍首次分配，触发相同异常 |

失败的外层错误为 `Graph contains no nodes`，这是 context 退出时又失败覆盖了内层异常；保存的完整 traceback 保留 `get_currently_capturing_graph()` 根因。不能只根据最后一行把问题误诊为空图。

这验证了 **stream 是资源身份的一部分**。提前准备并不是任意 stream 上运行一次函数即可，但仅通过 capture/replay 也不足以证明跨进程可恢复：还要核对 SAVE/LOAD 的准备顺序、地址、private pool 所有权、缓存绑定与后续 eager 复用。

结果在 [`experiments/results/h20-2026-11-29-flashinfer-workspace`](../../experiments/results/h20-2026-11-29-flashinfer-workspace)，四个 `rc5-*.json` 保存全输出或异常链；原始日志在 h20 与本地 `experiments/runs/flashinfer-workspace-rc5-2026-11-29a`。FlashInfer `utils.py` SHA256 为 `84a5963f7a2fd0b56fe9c7653165f9764f692090253553e31f099be41f2169fb`。

GPU 4 分配 `c_a7629422f4e94961923a1f01bf32e5a2`，北京时间 **17:36:10–17:36:57**；四个独立进程结束且监测为空后释放。脚本对每进程限时 90 秒，本轮没有重试或改变预期以绕过失败。

## 决策与下一关

### 上游新版捕获对照：已通过

独立构建提交 `8ebf121eb0a6503da0d672eb34ba6b295bf3f7a1` 后，同一四模式矩阵**全部通过**，每种 256 个输出完整正确。即使 workspace 首次分配发生在 capture 内，新 wrapper 也能提供 torch 所需的捕获上下文。新版 `graph.py` 指纹为 `8d63b68d2b6ea5fc42c558116205648d80a548e7530304b353da3832373afd20`，详见同目录 `head-*.json` 和 [构建来源](../../experiments/results/h20-2026-11-29-flashinfer-workspace/build-provenance.json)。

GPU 4 分配 `c_e8cef46b144f4ffd8210851eb01e096c` 于北京时间 **17:48:03–17:48:37** 使用后释放。由此停止为旧 rc5 首次分配错误开发专用补丁；问题单仍开放不代表其原始异常在最新提交仍存在。本轮不据此宣称整个 Issue #51 已解决：实际 GEMM、SAVE/LOAD 和 Host cache 重绑定仍须分别验证。

不把上述 rc5 的已知问题直接包装为 Ember 新贡献。当前独立目录构建和最小矩阵已完成，原通信环境及 archive 保持不变。

### 独立 SAVE/LOAD：图正确不等于 Host cache 已恢复

新版上分别对 lazy 与同 stream prepared 执行 SAVE→退出→LOAD；每次 LOAD 先 replay，再在同一 capture stream 执行 eager，最后修改输入再次 replay。四个独立进程的三个阶段、每阶段 256 个输出均正确（依次为 8、9、13）。但两种 LOAD 的资源身份不同：

| LOAD 准备方式 | eager 前 Host cache | 归档 workspace 地址 | 后续 eager workspace 地址 | 复用 |
| --- | --- | --- | --- | --- |
| lazy | 无对应条目 | 105553223221248 | 139697414209536 | 否 |
| 同 stream prepared | 已有条目 | 105553223221248 | 105553223221248 | 是 |

lazy 路径证明了恢复图可以在旧地址正确执行，而 Python cache 仍不知道这块 workspace。后续 eager 申请的是另一块 buffer；提前在 SAVE/LOAD 两侧按相同顺序准备，可在这个固定配置下保持地址及缓存身份。结果没有证明通用重绑定协议，也未测净显存或吞吐损失。

脚本 [`flashinfer_workspace_roundtrip.py`](../../experiments/flashinfer_workspace_roundtrip.py)，完整输出为上述结果目录的 `roundtrip-{lazy,prepared}-{save,load}.json`。原始日志/归档在 h20 `experiments/runs/flashinfer-workspace-roundtrip-2026-11-29a`；本地保存 JSON/日志。GPU 4 分配 `c_c46bf6db8b9643aca1941ed68e05f30c`，北京时间 **17:50:53–17:51:38**，进程结束后释放。

### 实际 FP8 GEMM：正确性通过，缓存身份差异仍在

使用真实 `flashinfer.bmm_fp8(..., backend="cublas")`，输入 `[1,16,128]`、列主序权重 `[1,128,128]`，FP8 e4m3fn 输入、BF16 输出。默认 stream 先初始化后端，单独的 capture stream 对比 lazy 与 prepared；SAVE 与 LOAD 保持相同准备顺序。每次先 replay，再在同 stream 修改 scale 并 eager，最后再次修改 scale 并 replay。每阶段完整 2,048 个输出分别应为 128、256、384。

| 独立进程 | 三阶段完整输出 | eager 前目标 cache | eager 复用归档/捕获 workspace |
| --- | --- | --- | --- |
| 原生 Graph | 全通过 | 已填充 | 是 |
| lazy SAVE | 全通过 | 已填充 | 是 |
| lazy LOAD | 全通过 | 空 | 否 |
| prepared SAVE | 全通过 | 已填充 | 是 |
| prepared LOAD | 全通过 | 已填充 | 是 |

该 API 请求的 workspace 为 **41,943,040 字节（40 MiB）**。lazy LOAD 记录的归档地址 `105553298718720` 与随后 eager 地址 `139730754732032` 不同；prepared LOAD 两者均为前者。首次 JIT 编译在原生进程内完成，各进程均未超过 90 秒，没有通过重试或放宽输出检查获得通过。

这证明真实算子的 Host cache 身份差异，不等价于净显存增加 40 MiB：allocator 的保留/映射、实际 kernel 是否使用全部 workspace 均未计量。也没有测量模型吞吐或声称已经完整解决 Issue #51。示例采用常量矩阵便于逐元素精确验收，不能代替广泛数值精度测试。

完整输出是同目录 `gemm-{lazy-native,lazy-save,lazy-load,prepared-save,prepared-load}.json`；原始日志在两端 `experiments/runs/flashinfer-workspace-gemm-2026-11-29a`，图归档保留于 h20。GPU 4 分配 `c_2dd0de83aaeb4b8385f1e0e1ef36e237`，北京时间 **18:00:21–18:01:35**，五个进程退出且 GPU 监测为空后释放。

**本轮停止条件：**旧捕获错误已由上游消除；真实 GEMM 的独立恢复和前后 eager 互用正确。保留“同 stream、同准备顺序、地址与缓存身份分别核对”的最小做法，暂不开发通用 cache rebind 或整模型 FP8 适配。只有目标负载出现可测显存/延迟代价或正确性故障，才继续该路线；下一项先在 CPU 上审查 V2 tactics 的实际持久化接口。

[Issue #52](https://github.com/foundry-org/foundry/issues/52)的 V2 tactics 是另一条候选；其当前收益还没重测，不能搬用历史 12%–17%。本轮未测试或实现 V2 tactic 导出/安装。
