# 将局部 capture 的 allocator 准备合并到恢复阶段

## 假设与实验边界

固定 Qwen3-32B BF16 TP4、H20 GPU0–3、64图、原Foundry二进制及现行SGLang fork。唯一主要变量为 `EMBER_CURRENT_CAPTURE_EPOCH`。Framework在独占恢复阶段持有所有图和资源，Runtime将每段 `torch.cuda.graph` 的 device/host cache eviction 合并为阶段入口一次，保留同步与公开 `capture_begin/capture_end` 生命周期。现行Foundry分配区域退出清理仍执行。不得与QKNorm显式ABI候选叠加。

可证伪假设：数百次局部capture的重复allocator整理占据显著启动墙钟，合并后能缩短64图在线重建。先验四rank64图、六边界及308请求输出；失败即停止。通过后比较相同runner、同机Popen→health、50ms health轮询、同机batch1吞吐；已有完整archive LOAD单独作为目标。小于测量波动的差异不算收益，不四rank求和。

服务器隔离快照：`/home/kanascale/Ember/experiments/runs/capture-epoch-20261203`。沿用用户20:00–23:00北京时间GPU0–3 reserve，保留预约。

## 结果与决定

候选每rank合并284次局部capture的allocator准备，四rank64图、六边界及308请求/18,100 token/26 EOS通过，受控输出差异为空；11项相关CPU检查通过。同步和公开capture生命周期保留，未改变kernel参数来源。

| 运行顺序 | 模式 | Popen→health | batch1 token/s |
| --- | --- | ---: | ---: |
| 1 | epoch开 | 48.701秒 | 125.270 |
| 2 | epoch关，原重建 | 46.327秒 | 125.166 |
| 3 | 完整archive LOAD | 35.619秒 | 125.209 |
| 4 | epoch开 | 46.413秒 | 125.155 |

全部同机请求输出与参考一致。第二次候选仍比LOAD慢10.794秒。首轮rank0三个阶段累计为operator 3.374秒、plan/通信0.780秒、其余lowering/build 5.651秒；关闭后分别3.351/0.778/5.547秒，阶段成本没有下降。首轮额外约2秒未归因，不能全部归到allocator或作为收益判断的依据。

两次候选均未显示收益，停止该路径。候选调用接线、helper和测试已从活动源码撤回，只在本地忽略运行目录及服务器隔离快照保留；保留上一轮已验证实现。此结果否定“重复allocator eviction是当前主要缺口”的假设，不能据此断言完整Framework/Runtime co-design无效。在线模板的主要成本仍是逐图当前调用参数生产及其余lowering，继续推进应针对整段工作，而非再削减这一准备调用。

本地证据：`experiments/results/h20-2026-12-03-capture-epoch/evidence.tar.gz`，124文件，SHA256 `07083daaa58ed2d45c3c54a6d6ba59ac8f69b5a65307bf85fae7d751041b3939`。计时源码、开关、命令、rank回执、完整输出验收均包含其中。
