# Ember 复用 vLLM 算子的启动对照

四卡补测见 [TP4 两套算子的启动拆解](2026-12-29-vllm-operators-tp4.md)。TP4 启用融合归约后，两组都需要 FlashInfer 通信依赖。下文记录 TP2。

**相同算子、相同归档下，延后等待权重让默认组提前 770 ms 就绪，vLLM 算子组提前 724 ms 就绪。** 两组都能在权重传输期间完成一部分资源准备。换用外部算子后，独立测量 Ember 这项启动优化的收益仍然可行。

## 同一算子组内比较

| SAVE 后端 | LOAD 等待点 | Ready 秒 | 首 token 秒 | 32 token 完成秒 | 稳态 token/s | 请求峰值 MiB/卡 |
|---|---|---:|---:|---:|---:|---:|
| Ember | 接管权重地址后 | 5.212 | 5.276 | 5.696 | 871.4 | 49,751.7 |
| Ember | 图交接后 | 4.442 | 4.507 | 4.926 | 874.8 | 49,753.7 |
| vLLM 算子 | 接管权重地址后 | 4.078 | 4.139 | 4.555 | 827.3 | 49,749.7 |
| vLLM 算子 | 图交接后 | 3.354 | 3.415 | 3.830 | 823.4 | 49,749.7 |

每组均与既有 TP2 参考逐条比对。69 条请求，65,696 个输出 token 及文本全部一致。有效并发 32，零抢占、零 LOAD 捕获、零纯 Decode 图外回退。两组延后等待的稳态差值分别为 +0.39% 和 −0.47%。从请求发出到首 token 分别为 64.1 和 60.2 ms。后端之间的 Ready 差距还包含依赖、图及资源布局变化。默认组与 vLLM 算子组的权重传输分别在启动后约 2.74 和 1.46 秒放行，弹性 KV 上限分别为 463 和 513 组。

## 为什么换算子后 Ready 提前了 1.088 秒

**主要差距在放行权重之前。** 默认 Worker 在 [`_initialize`](../../ember/distributed/worker_runtime.py#L216) 中先导入主机依赖、准备 CuTe 和 FlashInfer，再调用 `self.incoming.admit()`。原生线程已完成显存映射，但要等[放行信号](../../runtime/weight_transfer/bootstrap.inc#L98)才开始准备锁页缓冲区和分块传输。改用 vLLM 的两个原生扩展后，放行提前 1.280 秒。后续到 Ready 多用 0.192 秒，净提前 1.088 秒。

![两条 LOAD 路径的主线程与权重传输](../figures/2026-12-29-operator-load.svg)

[四组事件时刻 CSV](../figures/2026-12-29-operator-load.csv) 取每个事件跨 rank 的最晚时间，单位为相对创建进程前的毫秒。下表按相邻里程碑相减，正数表示换用 vLLM 算子节省时间。两组均为正常 LOAD。

| 连续区间 | Ember 默认 ms | vLLM 算子 ms | 节省 ms |
|---|---:|---:|---:|
| 创建进程到 Worker 完成 PyTorch 初始化 | 1319.0 | 1307.7 | 11.3 |
| 依赖及后端准备到权重放行 | 1422.5 | 153.7 | 1268.9 |
| 放行到提交图恢复 | 1095.9 | 1628.8 | −532.9 |
| 提交图恢复到图交接 | 283.7 | 232.6 | 51.0 |
| 图交接后尚未完成的权重传输 | 257.8 | 0.0 | 257.8 |
| 两者都完成到 Ready | 62.9 | 31.2 | 31.6 |
| **合计** | **4441.8** | **3354.1** | **1087.7** |

### 放行前的依赖

原始日志里，默认组的 `aot_host_imports` 占 1220–1221 ms。后续的 `backend_imports` 在默认组占 187–188 ms，在 vLLM 算子组占 140–146 ms。另用原归档、新进程逐项追踪导入，得到下列两卡范围。

| 默认 Worker 按调用顺序导入 | 追踪耗时 ms | vLLM 算子 Worker 的行为 |
|---|---:|---|
| `torch.fx.experimental.symbolic_shapes` | 275.5–276.3 | 推迟至[分配通信缓冲区](../../ember/distributed/collective.py#L109)，耗时 270.4–270.9 ms，已与传输重叠 |
| `cutlass` | 429.4–429.6 | 未导入 |
| `tvm_ffi` | 484.8–486.7 | 未导入 |
| `jinja2` | 16.3–16.5 | Worker 未导入，协调端两组均使用 |

默认组提前导入的四项中，CUTLASS 与 TVM FFI 合计约 915 ms。符号形状处理仍会由 PyTorch 对称显存的 `empty` 调用触发，不能把整个 1.22 秒都当作消除的依赖。两组启动期等待 CUDA 主上下文的时间均约 0.04 ms。分词器与 Worker 并行，在两组 Worker 就绪前均已完成。

### 放行后哪些工作占了时间

- **权重流水**。每卡同为 32,762,800,128 字节、489 块。放行到首次 H2D 分别为 55 和 56 ms。首次 H2D 到 DMA 结束分别为 1563 和 1383 ms。原生线程完成于 4.379 和 2.919 秒。这条流水与图准备并行。
- **图与资源准备**。放行到 Foundry 就绪多用 237 ms，随后到模型存储和 KV 就绪多用 92 ms，再到主通信就绪多用 332 ms，之后到图提交省 128 ms，合计多用 533 ms。其中 [Foundry 加载 CUDA 模块](../../ember/graphs/persistence.py#L143)的单卡调用由约 103 增至 452–454 ms，主通信首次分配由 65–71 增至 400–403 ms。后者包含推迟的符号形状导入。这些调用已包含在上面的区间中。
- **汇合点**。默认组 4.121 秒完成图交接，权重还需 258 ms。vLLM 算子组权重先到齐，404 ms 后图交接。提前等待的两组也在权重放行时拉开 1.288 秒，最终 Ready 相差 1.133 秒。

原始计时来自 `benchA / benchB / waitA / waitB` 下的 `load/{clock,marks,engine}.json`。以 `device_monotonic − device_ready` 还原 Worker 的相对计时原点。导入追踪使用 `importsA2` 与 `importsB` 的 `trace/imports-*.tsv`，仅用于拆分模块，未替换原始时间。两组均先完整 LOAD 预热退出，确认 17 片驻留，追踪时 5 条短请求均对齐，零捕获。首次准备发现 7 片各缺一页，补读后再测。2026-12-29 北京时间，H20 6–7 的准备及追踪分配均已释放。

| 目录 | 北京时间 | claim |
|---|---|---|
| importsA，缓存检查后停止 | 12:30:13–12:30:26 | `c_ab56205854c241da89e326791723a599` |
| importsA2 | 12:30:59–12:31:16 | `c_28c71af6fefd4749bddb9a74404d360a` |
| importsB | 12:31:24–12:31:38 | `c_c0a7db0d8ef4469696130cf980591116` |

## 接入方式

```bash
# 沿用 Ember 的模型、Foundry、权重传输库及设备环境
export EMBER_VLLM_OPS_DIR=/home/kanascale/Ember/experiments/runs/vllm-ops-20261229/wheel/vllm
python -m ember --mode save --model "$MODEL" --tp-size 2 --region-size 128GB \
  --max-context 4096 --max-batch 64 --device-memory-budget-mib 44032 \
  --operator-backend vllm --archive "$B" --prompt 'The capital of France is'
python -m ember --mode load --archive "$B" --load-device-memory-budget-mib 49152 \
  --prompt 'The capital of France is'
```

默认组使用另一个归档目录，SAVE 传 `--operator-backend ember` 或省略选项。两组都可省略 LOAD 的后端选项。已有 Ember 归档沿用原身份。另一个环境只需在兼容的 Ember 安装中提供下列同版本、同构建的两个扩展并设置目录。Worker 用 `torch.ops.load_library` 注册入口。

| 扩展 | 直接调用 | SHA-256 前缀 |
|---|---|---|
| `_C_stable_libtorch.abi3.so` | RMSNorm、残差加 RMSNorm、SiLU 乘法、QK Norm + RoPE、分页 KV 写入 | `45d0655ae010` |
| `vllm_flash_attn/_vllm_fa3_C.abi3.so` | [FA3 前向](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/vllm_flash_attn/flash_attn_interface.py)，用于 Prefill 和 Decode | `910d08e0edb5` |

两组共用 Ember 模型分片、调度、KV 所有权、TP 通信、投影、贪心选词和 Foundry。B 从 [vLLM 0.36.0](https://github.com/vllm-project/vllm/releases/tag/v0.36.0) 的 wheel 解出扩展，未引入其 Python 执行框架。两卡各 10 张 Decode 图、22 张 Prefill 图，每张图里 64 个 `_prepare` 均换为 64 个融合 QK Norm + RoPE 和 64 个 KV 写入内核。图外镜像保留 `candidate` 和 `select`，两份动态库摘要与六个算子签名随资源契约核对。

## 验证与复现

h20，H20 6–7，CPU 90–179，Qwen3-32B BF16 TP2，4096 上下文，16-token 页，最大批次 64，批次预算 2048。按项目启动清单准备缓存，沿用[TP2 计时方式](2026-12-14-startup-fairness.md)。四组顺序为 `benchA → benchB → waitB → waitA`。同机新进程，先完整 LOAD 跑 5 条短请求后退出，复用字节码与算子缓存，确认 17 片权重驻留。计时从父进程创建子进程前开始。首条及另 4 条各 32 token，随后 C32 跑 64 条各 1024 token，取中间 32,768 token。显存按 NVML 整卡使用量采样，SAVE / LOAD 规划预算 44,032 / 49,152 MiB。

两卡均绑定 515 份权重视图、489 块原生重叠传输、执行镜像、双阶段 InitPlan 及 22 份 Prefill 计划，LOAD 预热前向为零。B 的[算子绑定](../../ember/execution/vllm_ops.py)将 Ember 页列表转换为 FA3 固定地址的块表，图桶记录查询行数上限。FA2 特定的混合调度和 Live KV 计划只在 A 使用。TP2 使用独立通信缓冲区。提前等待组只在原生权重映射接管后立即等待传输完成，并跳过图交接后的重复等待。临时补丁已移除，源码摘要恢复。

CPU 111 项测试及 17 个子测试通过。另在 GPU 核对了跨页写入、跨层步幅、更新数据后重放和 FP32 参考。B 的两卡各 10 个 Decode 桶重放与图外 logits 选词完全一致。主负载未触发 Prefill 图，另用两条 543 token 输入关闭混合调度，重放 `256×2` 图各 4 次，两条首 token 与逐条图外计算一致。

证据在 h20 的 `/home/kanascale/Ember/experiments/runs/vllm-ops-20261229/`。工作区 `0d2268b` 加现场改动，Torch 2.14.1+cu130、Foundry v4、FlashInfer 0.7.4、Transformers 5.19.0。A/B 的 `complete.json` 摘要前缀分别为 `b710c957992d` 和 `030bde50a8fc`。各组保留 `measure.py`、环境、diff、前后身份与归档校验、`load/engine.json`、逐 token 时钟及显存采样。汇总见 `verified.json`，数值核对见 `probe1`、`diagB`、`prefillB`。各组分配和释放记录见对应目录的 `lease.json` 与 `release.json`，均已释放。

| 组别 | 北京时间 2026-12-29，GPU 6–7 | 已释放的 claim |
|---|---|---|
| benchA | 12:15:13–12:16:44 | `c_b87aba715a9f46b7a908dbdda5338959` |
| benchB | 12:16:57–12:18:31 | `c_f56e7583493e46b3bcff24986a1cf2c3` |
| waitB | 12:21:48–12:23:23 | `c_e42cc06594dd4d18b5c183bb75ea10b5` |
| waitA | 12:23:28–12:25:01 | `c_cd096c7620414af7aaaee1f49ef79c75` |

**范围与待验收项。** 每组一次热缓存测量，结论限该模型、TP2 和负载。vLLM 算子组的稳态比默认组低 5.9%，保留为可选对照。单层测试去掉 Q 复制只省约 3 µs，FA3 的 4 路拆分未见改善，额外尝试的 vLLM FA2 在本机报 PTX 工具链不兼容。两组实测整卡峰值均超过规划预算约 600 MiB。尚不能断言稳态无回退或所有启动优化均独立于算子性能。其他并行配置未做 GPU 验收。该路径要求稠密 BF16、16-token 页、128 维的头和 QK RMSNorm，量化与专家路径不在本次接入范围。
