# Ember 原生 DP 与启动验收（2026-12-10）

Ember 新增 `--dp-size`：一个服务内并行启动多个独立的 `TensorParallelEngine` 副本，`--tp-size` 表示每副本的 TP 宽度。每组 worker 只看到分配给自己的 `CUDA_VISIBLE_DEVICES`；Ember 按在途请求数与轮转次序分发请求，各副本独立调度、KV、图和 SAVE/LOAD。一个 DP 归档根目录包含 `dp_i` 子归档与最终提交的 `ember-dp-v1` 清单，LOAD 验证模型/执行配置、数量及各子归档哈希。HTTP `/generate`、流式请求、`/stats` 和 `/profile` 沿用 Ember 接口。启动时全局规划互不冲突的 worker CPU，保留启动线程直到其子 worker 关闭，tokenizer 的首次导入只执行一次并与各 GPU worker 启动重叠。

实验：h20 H20、Qwen3-32B BF16、每副本 TP1、max_batch4、context4096、1025 KV blocks、FlashInfer。保留单卡已验收的完整累计优化：InitPlan（含 prefill 初始化前移）、tokenizer/worker、提前 CUDA、meta 预热、精确 CuTe norm、权重 CPU/H2D 流水、operator resources、prefill/decode 并发、worker 准备、整段/页尾 prefill 图、QKV 融合、KV 裁剪、合批、首 token relay 与 mixed forward；权重打包按用户要求关闭。计时为服务器脚本的 Popen→HTTP `/health` Ready，每组一次 LOAD。

| 配置 | GPU | LOAD Ready | Ready 显存 | LOAD capture | 请求正确性 |
|---|---|---:|---:|---:|---|
| DP2×TP1 | 0–1 | **9.124 s** | 各 68,365 MiB | 0/0 | 首请求及四并发32-token通过 |
| DP4×TP1 | 0–3 | **11.030 s** | 各 68,365 MiB | 0/0/0/0 | 首请求及四并发32-token通过 |

最终 DP4 同版新 SAVE 至 Ready 为17.842s，随后直接 LOAD 上表结果；归档281MiB、根清单 SHA256 `41f7ed7742f86e90deefcfb10378ff4cc0f8fd5fc60d8eb27464d71aa6c23fd0`。四并发请求逐条与既有 Qwen3-32B TP4 参考一致，DP4 每副本各收到一条，DP2 两副本各处理两条；两组首次16-token请求文本相同。DP2 在 GPU0–1 LOAD 的归档由同型号 GPU4–5 SAVE，验证了设备迁移。上一轮单卡完整累计优化 LOAD 为8.422s，属于此前实验，不作为同轮消融。18项相关 CPU 测试通过；最终 DP4 测量前后源码身份一致，基于 commit `b95805039828cc7091abbbb8705f81e63eac64b3` 的未提交增量。

原始证据：h20 `experiments/runs/runtime-native-dp4-gpu0-20261210-accepted/` 和 `runtime-native-dp2-gpu0-20261210-retry2/`，含命令、`EMBER_` 环境、服务日志、summary、profile、归档、源码哈希与清理记录；入口为 [`runtime_native_dp_startup.py`](../../experiments/runtime_native_dp_startup.py)。早期 DP2/DP4 LOAD 虽 Ready 但请求失败：并行初始化线程提前退出触发 Linux worker 父线程死亡信号，随后发现 tokenizer 首次懒导入并发竞态；失败记录分别保留在 `runtime-native-dp-20261210/`、`runtime-native-dp4-gpu0-20261210/` 和 DP2 的首次 GPU0–1 目录。修复后重新完成上述验收。GPU0–3 作业进程已清空，本任务仅使用预约并按项目规则保留 reserve。

适用范围：这是单模型/单配置的 DP2 与 DP4 功能和启动验收，尚未测稳态吞吐或同配置外部框架 DP 对照；DP×TP 的设备分组通过 CPU 测试，但 TP2/TP4 副本组合未做本轮 GPU 验收。原生 DP 不依赖 SGLang/vLLM 等推理框架，图持久化仍使用现有 Foundry Runtime。多副本归档按副本保存，本轮 DP4 磁盘开销约为单卡归档四倍。
