# Ember 复用 vLLM 算子的边界与启动收益验证

**实施进展**　已接入基础算子、QKV 准备和 FA3。参见[TP2 两套算子和权重等待对照](../experiments/2026-12-29-vllm-operators.md)与[TP4 融合通信依赖拆解](../experiments/2026-12-29-vllm-operators-tp4.md)。以下保留最初的设计和验证计划。

**两套配置共用 Ember 的执行规划与调度逻辑，只切换满足算子契约的计算内核。** Ember 决定执行哪些计算、何时执行、需要哪些资源和如何恢复。vLLM 提供可独立调用的算子。第一阶段接入基础算子和 QKV 准备，第二阶段接入 vLLM 分发的 FlashAttention。

## 依赖边界

- **模型和调度器只依赖 Ember 的算子语义。** 例如注意力需要查询张量、分页 KV、有效长度和输出缓冲区。页归属、请求合批、资源生命周期和图桶选择均由 Ember 管理。
- **适配层只处理调用差异。** Ember Worker 将自己的页表和长度转换为内核要求的张量，绑定目标函数。算子允许拆分或融合，需保持计算语义、数据所有权和完成条件。vLLM 类型与配置只要进入公共接口，就会让模型、调度器或启动计划承担这个依赖。
- **按需加载原生扩展。** A 路径和协调进程不探测或导入 vLLM。B 只在需要调用内核的 Worker 加载相应动态库，图内执行沿用 Foundry 恢复，图外执行直接调用已绑定入口。若算子必须依赖 vLLM 的 Engine、ModelRunner、执行上下文、编译流程或通信组，记录原因并保留 Ember 路径。

## 两套方案

| 环节 | A · Ember 现有路径 | B · 复用 vLLM 的目标路径 |
|---|---|---|
| 投影与词嵌入 | PyTorch、cuBLAS，打包 QKV 与 Gate/Up | 保留投影布局、输出缓冲区和公共库，记录实际 GEMM 分派 |
| Q/K 归一化、RoPE、写 KV | [Triton 一次完成](../../ember/models/prefill_prepare.py) | vLLM 的 `fused_qk_norm_rope` 原地处理 QKV，再用 `reshape_and_cache_flash` 写 KV。以分开的 RMSNorm 和 RoPE 作数值对照 |
| 普通 RMSNorm、残差归一化、SiLU | FlashInfer、CuTe | 直接绑定 vLLM 的 `rms_norm`、`fused_add_rms_norm`、`silu_and_mul`。Decode 已融合到通信的归一化沿用融合路径 |
| 分页注意力 | FlashInfer，现有归档 Decode 用 FA2 | 第一阶段保留，第二阶段换为 vLLM 的 FA3 扩展，覆盖 Prefill、Decode 和图外执行 |
| TP 通信、贪心选词 | PyTorch 对称显存、FlashInfer 融合归约、[两个自研选词内核](../../ember/execution/greedy_kernels.py) | 两组都保留局部候选归并和设备 token 直连。仅当有匹配相同输入、输出和并列规则的独立算子时才替换 |

两套共用 Worker、模型分片、权重加载、调度、KV 所有权、资源规划和 Foundry 图生命周期。SAVE 按阶段记录直接复用的 vLLM 算子、共用的第三方库和保留的 Ember 内核，LOAD 报告实际绑定。避免把公共库调用或同名算子算作直接复用。

## 为什么先换这几项

在 h20 核对了 Qwen3-32B BF16 TP4 归档（本地记录 `docs/strategy/2026-12-26-archive-inventory.md`） `archive-p17a`，`complete.json` 摘要前缀为 `871db63ceddd`。rank 0 的 10 张 Decode 图和 22 张 Prefill 图每张均有 64 个 `_prepare` 节点。每张 Decode 图另有 `_local_candidate`、`_select_candidates` 各一个。图外镜像绑定 `qkv`、`kv`、`candidate`、`select` 四个 cubin。B 先核对图内外 QKV 准备的实际替换情况，选词内核单列为两组共享项。

在 Ember 的 Python 3.12、Torch 2.14.1+cu130 环境隐藏 GPU，用 `torch.ops.load_library` 加载已安装的 vLLM 0.35.0 两个扩展。基础算子和 FA3 前向均注册成功，导入的 vLLM Python 模块数为 0，CUDA 未初始化。扩展为 `_C_stable_libtorch.abi3.so` 和 `vllm_flash_attn/_vllm_fa3_C.abi3.so`，SHA-256 前缀分别为 `fe2c907442ea`、`910d08e0edb5`。

已有 TP4 请求追踪显示该次原生 vLLM 汇集完整 logits，Ember 的[贪心选词路径](../../ember/execution/score_rows.py)每行只交换局部候选。改成完整汇集会同时改变通信量、缓冲区和采样流程，干扰算子替换的归因。原版的编译图、融合策略和通信协议均不列入移植目标。

## 实施顺序

1. **先验证最难恢复的操作。** 用一个 TP4 局部分片验证 QKV 准备、写 KV 和 [FA3 前向](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/vllm_flash_attn/flash_attn_interface.py#L380-L420)的捕获、新进程 LOAD 和重放。使用真实跨层交错 KV 步幅、16-token 页、非连续页、补齐行和跨页写入。检查输出、未写页、地址、临时分配与模块重载。Ember 的补齐行在部分路径用槽 0，vLLM [写缓存时跳过负槽](https://github.com/vllm-project/vllm/blob/v0.36.0/csrc/cache_kernels.cu#L324-L334)，在构造输入包时只将无效行映射到 −1。
2. **一次选择，图内外共用。** 在 [GroupPlan](../../ember/execution/planning.py) 中记录按算子和阶段选定的实现。SAVE 根据局部形状、数据类型、布局与后端能力绑定，写入版本、扩展摘要、算子签名、资源和初始化契约。LOAD 在 Worker 绑定一次，协调端保持轻量。A 保持默认及旧归档兼容，B 单独 SAVE，显式选择不兼容时报告原因。两套都用原有 [GraphManager](../../ember/graphs/graph_manager.py)。
3. **打通第一阶段全模型。** 同时改 [模型绑定](../../ember/models/dense_tp.py)、[执行镜像](../../ember/execution/image.py)、[图外执行](../../ember/execution/image_ops.py)与[图外内核归档](../../ember/execution/image_startup.py)。将当前对准备函数身份和四个 cubin 的固定要求改为校验所选实现。保留非采样末层写 KV 后退出、双流私有缓冲区、初始化重放和权重传输重叠。为 RoPE 表、尺度张量和中间输出明确归属与恢复方式。
4. **完成 FA3 替换。** 同步调整 [启动计划](../../ember/execution/startup.py)、[初始化契约](../../ember/execution/execution_backend.py)和执行镜像对 FlashInfer 的依赖。沿用 Ember 的页分配，每步按图桶生成块表、查询起点、有效长度和需要的调度元数据，复用固定地址，逐层共享。先验证动态长度重放、弹性 KV 与图外交接，再比较端到端性能。

工程难度预计基础算子低，QKV 与镜像接入中等，FA3 全路径较高。最早的决策点是单层跨进程恢复。若 FA3 需要逐层复制 KV 或重新捕获，先保留 FlashInfer，单列阻塞原因。

## 如何验证切换算子后仍能获得启动收益

固定 H20、Qwen3-32B BF16 TP4、上下文 4096、同显存预算、同输入和 C64 稳态窗口。每个后端对应一份 SAVE，组内复用同一归档，按项目启动复现清单统一缓存，热缓存新进程 LOAD 各一次。先复用[权重等待消融](../experiments/2026-12-14-startup-fairness.md)，唯一变量为等待权重的时机。

| 算子后端 | 传输发起后即等待 | 图交接后再等待 | 组内收益 |
|---|---|---|---|
| A · Ember | A0 | A1 | A0 − A1 |
| B · vLLM 复用 | B0 | B1 | B0 − B1 |

分别计算 Ready、首 token、首条正确 32 token 的组内节省。两行节省量的差值反映这项启动优化对后端的敏感程度。每组核对图覆盖、LOAD 零捕获、首请求编译、133 条输出、请求峰值显存、有效并发、抢占和稳态输出 token/s。同后端逐 token 对照，跨后端有差异时固定前缀复核 logits 与首处分叉。若两行均提前且稳态与正确性通过，可支持“延后等待权重的收益在两种后端上均成立”。若要判断免预热的贡献，再独立复用 [InitPlan 消融](../experiments/2026-12-14-startup-counterfactual.md)。

**范围与状态。** 这是设计和 CPU 注册检查，尚无 B 的 GPU 正确性、图恢复或性能数据。结论只覆盖实际替换的算子，保留自研选词时不能声称完全移除了自研内核。核对时的[最新稳定版为 v0.36.0](https://github.com/vllm-project/vllm/releases/tag/v0.36.0)，PyPI 默认 CUDA 13.2。正式实验前重新核对稳定版并隔离验证与 Ember 已验收环境的兼容性，0.35.0 只用于已有环境的可行性检查与历史复现。首轮结论限所测稠密 TP4 配置。
