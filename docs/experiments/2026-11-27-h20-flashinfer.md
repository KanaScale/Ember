# Ember FlashInfer decode 与 Foundry 恢复实验（2026-11-27）

## 结果

在 h20 物理 GPU 4 上，Qwen3-1.7B BF16 使用 FlashInfer 0.6.13 的 paged KV decode，已经通过 eager、原生 CUDA Graph、Foundry SAVE 和独立进程 LOAD 的成组请求对照。短输入覆盖 Graph bucket 1/2/4；51-token 输入跨越 16-token KV page，batch 3 使用 bucket 4 的 padding。所有生成 token 与逐 prompt 的 Hugging Face 贪心参考一致，结束后 KV block 全部归还。另以 LOAD 模式启动 HTTP 服务，四路并发请求也通过实际合批和 Graph replay 检查。

原始证据：[跨页 suite 摘要](../../experiments/results/h20-2026-11-27-flashinfer-boundary-v2/summary.json)、[LOAD 日志](../../experiments/results/h20-2026-11-27-flashinfer-boundary-v2/load.stderr.log)、[HTTP 并发结果](../../experiments/results/h20-2026-11-27-flashinfer-boundary-v2/http_batch.json)、[短输入 SAVE 输出](../../experiments/results/h20-2026-11-27-flashinfer/save.stdout.log)。服务器保留完整 archive，分别在 `experiments/results/h20-2026-11-27-flashinfer/archive` 与 `experiments/results/h20-2026-11-27-flashinfer-boundary-v2/archive`；每个约 1.5 GiB，不纳入 Git。

## 环境与实验

| 项目 | 配置 |
| --- | --- |
| GPU 与模型 | h20 物理 GPU 4；`Qwen/Qwen3-1.7B` BF16 |
| 软件 | Python 3.12、PyTorch 2.11.0+cu130、CUDA 13.0、FlashInfer 0.6.13、服务器已有 Foundry 源码构建 |
| 短输入 | 4、2、1、2 个请求依次运行；max context 32、16 个 KV blocks、block size 16；生成 4 token |
| 跨页输入 | 51-token 长 prompt 的 batch 3，再运行长短混合 batch 2；max context 64、32 个 KV blocks、block size 16；生成 4 token |

短输入下，FlashInfer eager/native/SAVE/LOAD 均生成参考 token；native/SAVE/LOAD 实际 replay bucket 4/2/1 分别 3/6/3 次。跨页 suite 的 `all_passed=true`：长 prompt 的参考 token 为 `[3555, 374, 279, 1790]`，`Hello` 为 `[25, 358, 2776, 4460]`；四种 Ember 路径全部一致。跨页运行实际计划 batch 3/2/1 共 54/4/50 步，Graph 路径 replay bucket 4/1 各 3 次，31 个可用 KV blocks 全部释放。LOAD 日志显示三张已存 Graph 被构建，没有重新 capture。

HTTP 服务用同一跨页 archive 和配置启动独立 LOAD 进程，四个并发请求都返回 `[12095, 13, 576, 6722, 315, 279, 3639, 4180]`。`/stats` 记录 12 次 batch 4 step，其中 7 次为 Graph replay、5 次为 eager prefill；服务退出后释放 GPU。这个检查证明 LOAD 后可以对真实并发请求使用 FlashInfer decode Graph。

首次跨页运行的脚本把 bucket 2 replay 误列为必需，因而写出 `all_passed=false`；[原始误判摘要](../../experiments/results/h20-2026-11-27-flashinfer-boundary/summary.original.json)保留。混合长短请求没有同时进入 decode，bucket 2 的 4 步都走 eager；修正断言后完整重跑，得到上面的 `all_passed=true`。这次修正没有改变模型输出或 Graph 选择逻辑。

短输入 GPU claim `c_ae994834707946439a87fce5f9a4685f` 在北京时间 08:55:01–08:56:59 使用并释放；首次跨页 claim `c_2373a66ab07a4a8992a52d9a786271e4` 在 08:58:22–09:00:00 到期；最终跨页 claim `c_57b3bb8357bd4e19b65316b798c6c177` 在 09:03:46–09:05:27 使用并释放。
HTTP claim `c_9829328646844870bd9bfe0d676582f5` 在 09:07:20–09:08:33 使用并释放。

## 资源生命周期与限制

Ember 为 batch bucket 1/2/4 分别持有 FlashInfer wrapper、128 MiB float workspace、内部 int workspace 和固定 GPU page metadata。SAVE 与 LOAD 按相同顺序创建它们，并在 capture/restore 前调用 `plan()` 和 warmup。每个 decode step 在 Graph 外重新 `plan()`，同步更新固定 metadata 缓冲区；Graph 仅执行 `run()`。Archive 兼容性记录包含 attention backend、FlashInfer 版本及相关 GPU 地址。Python wrapper 本身在 LOAD 进程中重新创建。

这验证了当前 FlashInfer decode 的功能兼容性，还没有证明性能收益或泛化的 Co-design 机制。Prefill 仍逐 token 使用 PyTorch attention；每步重算 `plan()` 有 CPU 和同步拷贝成本。当前实验也未覆盖更长上下文、batch 大于 4、FlashInfer prefill 及分布式执行。下一步测分阶段启动与 decode 延迟，并定位 prefill 和 plan 的成本。
