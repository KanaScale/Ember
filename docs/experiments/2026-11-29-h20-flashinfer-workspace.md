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

不把上述 rc5 的已知问题直接包装为 Ember 新贡献，也暂不为旧 capture 写专门补丁。先在独立目录构建固定上游提交 `8ebf121eb0a6503da0d672eb34ba6b295bf3f7a1`，保持已验收通信环境与 archive 不变，再运行相同最小矩阵。

- 如果新版已消除错误，则停止旧版专用修复，继续检查是否还有独立 LOAD / cache rebind 问题。
- 如果新版仍失败，保存明确异常和最小边界，再判断是上游 capture 缺陷还是框架准备阶段的缺口。
- 只有跨进程路径通过，才扩展到真实 GEMM 和模型，不由 4 KiB 合成 workspace 推断模型性能收益。

[Issue #52](https://github.com/foundry-org/foundry/issues/52)的 V2 tactics 是另一条候选；其当前收益还没重测，不能搬用历史 12%–17%。本轮未测试或实现 V2 tactic 导出/安装。
