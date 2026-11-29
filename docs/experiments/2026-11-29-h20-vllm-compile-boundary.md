# H20：vLLM 未捕获 forward 的编译边界

> **19:30 更正：**下文两次 LOAD 停滞使用的是遗漏第二阶段 SAVE 的归档，不能用来判断合规流程下的 LOAD 能否恢复。按上游要求补齐第二阶段 SAVE 后，编译 LOAD 已通过 4 请求 / 64 token / 40 step 的完整输出与形状验收。过程、原因边界和防复发检查见[两阶段 SAVE 复核](2026-11-29-h20-vllm-two-pass.md)。保留原失败记录，不再把它列为当前恢复阻塞。

## 先补齐实际执行形状

已有 TP2 工作允许 Foundry LOAD 编译，但缺少服务器内部 mixed step 的直接记录。本轮先在干净 fork `eed7819a258033030a03e0f56d8fc7543434e1dc`、Torch 2.11.0+cu130、H20 单卡、已有 Qwen3-1.7B BF16 上补齐证据；没有复跑旧 TP2 吞吐矩阵。

`experiments.vllm_execution_probe` 使用同进程引擎、逐步提交，先让 16-token prompt 进入 decode，再提交 128-token prompt。预算 64 tokens，关闭 prefix cache，Graph bucket 1/2/4/8，FULL_DECODE_ONLY。引擎仍采用版本默认的 asynchronous scheduling，但客户端逐步推进；**实际 trace**才是形状判据。

每轮直接记录到：

- 1 次纯 prefill，16 tokens，`cudagraph_mode=NONE`。
- 3 次 mixed，分别为 decode 1 + prefill 63、1+63、1+2，均 `NONE`。
- 16 次纯 decode，均为 `FULL` Graph。

两轮共 40 steps，两臂的请求长度、每步 scheduled/computed/prompt token 和图模式完整一致。内部随机 request ID 后缀不用于跨进程配对。所有请求生成 16 tokens，但完整 token 序列在编译与未编译之间不同；`passed` 只表示阶段完成、目标分支及形状命中，**不表示跨臂输出相等**。

## 排除 decode 图不同的混杂因素

第一轮两进程分别捕获编译/未编译图，会同时改变 decode 内核，因此不能直接当作 Foundry LOAD 开关实验。

追加一次**同一进程、同一组已编译 Graph**对照。初始化与捕获仅一次，此后只在图外切换 Qwen3Model 已有的 `do_not_compile` 分支，按 compiled→uncompiled→uncompiled→compiled 执行相同负载。没有重捕获图，也没有改写已安装源码。

| 顺序 | 纯 prefill 同步 forward（ms，1 次） | mixed 中位数（ms，3 次） | decode 中位数（ms，16 次） |
| --- | --- | --- | --- |
| compiled 0 | 18.010 | 8.390 | 1.963 |
| uncompiled 1 | 781.394 | 30.423 | 1.961 |
| uncompiled 2 | 30.708 | 30.730 | 1.960 |
| compiled 3 | 8.481 | 8.042 | 1.961 |

首次切至未编译路径的约 781 ms 是该路径的首次使用成本，不能混入稳定时间；本轮没有进一步归因到具体 JIT/分配。mixed 的明显差额与 decode 基本不变支持“图外编译分支”的局部因果边界，**这些是加同步后的诊断时间，不是 HTTP 延迟或吞吐结论**。

同图对照里，长请求的完整 16-token 输出四轮相同；短请求在两种编译状态下分别重复一致，但两组从第 11 个 token 起分歧。没有继续扫描 prompt 或追逐计数；保留完整输出，后续直接比较真实 SAVE/LOAD 是否恢复到编译参考。

## 真实 Foundry 对照：SAVE 通过，LOAD 失败后停止

使用原有、可导入的 `pr_exact_20261118/foundry` 集成，在新 archive 中运行 SAVE、默认 LOAD、允许编译 LOAD。独立 `overlays/vllm-compile-probe` 只修改一个 LOAD 编译 guard，通过 `EMBER_VLLM_LOAD_COMPILE=1` 选择；原始工作目录不变，源码指纹与提交被严格检查。

SAVE 实际模式为 `save`，40 个 step 完成，四个请求的完整输出与原生编译臂一致。LOAD 日志确认导入 17 个 recorded binaries、启动 6 张归档图的后台构建，随后进入 Foundry 的加载路径；vLLM 通用日志仍写 `Graph capturing finished`，不能只凭该标签判断重新捕获或成功恢复。

默认 LOAD 完成第一个未捕获 prefill forward 后停滞。本轮原始日志没有 entry trace，不能单独确定它卡在后处理、采样还是下一步。观察到超一分钟无进展后终止本次进程，保留失败记录，不继续原来的依赖阶段。

只追加一次 **90 秒上限**的允许编译 LOAD，加入 forward 入口和 30 秒线程栈。它同样无法完成：入口记录包含纯 prefill/NONE 与首个 decode/FULL；只有 prefill 完成记录；线程栈明确落在 decode `original_forward` 返回之后的 `torch.cuda.synchronize()`。进程最终超时退出 124。这证明打开编译没有消除此单卡、同进程、新归档的恢复阻塞，**不能将失败归因到编译关闭，也没有恢复性能结论**。

不继续换 Graph bucket、调同步开关或重复启动同一归档。保留完整失败日志、归档及构建指纹；这条诊断路线在 CPU 复核或有明确修复证据前暂停 GPU 尝试。它不推翻用户先前已通过的独立 TP2/多进程配置；本轮也没有改写该旧环境或旧归档。

2026-11-29 核对 [PR #50](https://github.com/foundry-org/foundry/pull/50)仍开放、未合并。该 PR 已包含 LOAD 编译的 companion fork 方案，故这里的开关不是新的 Ember 贡献；本轮新增的是实际 mixed 执行证据、同图因果对照和新配置的失败边界。

## 结果与分配

完整逐步记录和输出：[结果目录](../../experiments/results/h20-2026-11-29-vllm-execution)。原始日志分别在 h20 与本地 `experiments/runs/vllm-execution-probe-2026-11-29a`、`vllm-execution-shared-2026-11-29a`。

- 两进程诊断，GPU 4 `c_59b718edc4034a2dae8c3a08b2ea3199`，北京时间 18:17:21–18:18:51，已释放。
- 同图诊断，GPU 4 `c_996f3e059be84aa1811ad2e53c621f75`，北京时间 18:20:55–18:21:42，已释放。
- 真实 SAVE / 默认 LOAD，GPU 4 `c_fcbd01fcaeb74209adbb164b9ccdb69d`，北京时间 18:24:12–18:28:02，已释放。
- 编译开启 LOAD 的唯一追加检查，GPU 4 `c_53b6ce47cb1b4772b3065d950cbd2af8`，北京时间 18:28:57–18:30:52，超时后已释放。

所有计时在 h20，进程退出后传回结果；没有通过 SSH 接收时间测量性能。
