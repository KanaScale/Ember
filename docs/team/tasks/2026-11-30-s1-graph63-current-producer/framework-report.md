# 2026-11-30-s1-graph63-current-producer / Framework 结果

- 状态：CPU 当前 tensor 来源适配器完成；真实固定 fork 接入、无完整 capture 的资源准备和 GPU 行为未验证。
- 结论：在调用方已准备模型、KV pool、decode buffers、共享 logits owner 和真实 owner pin 的前提下，本适配器为 graph 63 建立当前字段 accessor 与 guarded `CurrentTensorResources`。它只证明显式 CPU 对象合同与拒绝行为，不生产完整图、不调用 forward/capture，也不宣称已有可用的无 capture 初始化路径。
- 改动：[适配器](../../../../ember/research/graph63_framework_resources.py)新增 `build_graph63_framework_resources` 与 `Graph63FrameworkResources`；[CPU 测试](../../../../tests/test_graph63_framework_resources.py)新增 fake owner、fused/separate KV、换代和缺项正反例。未改固定 fork、Runtime 或 canonical 文档。
- 验证：`python -m unittest tests.test_graph63_framework_resources tests.test_current_tensor_resources -q`，13 项通过；`python -m compileall -q ember/graph63_framework_resources.py tests/test_graph63_framework_resources.py` 通过。环境为本地 Windows Python，fake CPU tensor/storage；无 SSH/GPU/模型执行。

## 输入、输出与严格边界

入口接受当前 `BindingScope`、`runner`、`decode_owner.buffers`、外部 `pin` 和 385 个**名称**（由离线语义清单传入，不包含地址或函数/归档字节）。固定范围为 Qwen3、64 层、BF16、hidden 5120、vocab 151936、TP4。`runner.model.named_parameters()` 必须包含所列 385 名及 `model.embed_tokens.weight`；之后每个 accessor 通过当前 `runner.model.get_parameter(name)` 重读。KV 要求明确的 64 层 NHD BF16、非量化、无 layer transfer pending，accessor 读当前 `runner.token_to_kv_pool.k_buffer[i]/v_buffer[i]`，并以实际 storage 身份给 fused pair 或 tied weight 只建一个 root lease，其余显式 alias。req map 取 `runner.req_to_token_pool.req_to_token`；decode 输入取已准备 buffers 的 `input_ids/positions/req_pool_indices/seq_lens/out_cache_loc`；输出取 `buffers.next_token_logits_buffer`，要求它仍指向 `runner.graph_shared_output._logits_buffers[151936]` 的当前 storage。`output_view(scope)` 给 `[1,151936]` float32 view；当前 backing 可有更多行，但须连续、相同地址和 storage。

`pin` 是**由上层 Framework 实际提供的协议**，不是本适配器实现的锁：须有相同 `scope`、`runner`、`decode_owner`、非负 `epoch`、`live=True` 和 `require_current(scope, epoch)`。构造前、构造中及每次经 guarded catalog 查询时检查 pin 和 runner/model/KV/req/decode/output owner 身份；资源换代由 `CurrentTensorResources` 的 storage/shape/stride 检查拒绝。`pin` 必须在图销毁且 GPU 使用 drain 前禁止上述 owner 换代，output 借用内存还须保持到最后 Python output tensor 使用完；本 CPU 代码无法强制真实 fork 履行这一点。若上层没有真实 pin，则应拒绝接入生产路径。现有 `CurrentTensorResources` 每次目录查询仍全量重查所有 source，尚无性能优化或计时结论。

独立审查指出构造后 `runner.model_config.vocab_size` 换代原先不会触发 storage guard。本轮补了 `model_config`/`hf_config` 对象身份及 Qwen3 固定 model type、64 层、hidden 5120、vocab 151936、BF16 字段的每次查询复查；替换配置对象或原地改字段都拒绝，相关负例已加入测试。

输入/output 的 shape/dtype/stride、地址范围与 alias 由当前 tensor API 和 `CurrentTensorResources` 检查；权重语义形状、逐节点 ABI、FlashInfer plan/workspace、activation/VMM、当前模块函数、通信 native 回执、generator/event/allocator 均超出此适配器。它没有读取旧 rank 地址、完整节点归档、`.ert`/JSON fallback。合格 Foundry v2 身份仍以 build 记录（本地材料，未纳入 Git：`experiments/results/h20-2026-11-30-s0-binding-evidence/qualified-foundry-v2-build.json`）为准；本实现不构造 v2 sections。

## 证据、复评与下一步

- 源码依据：固定 fork `b8eab207d843333be3a5a6739678dd59fe47e89a` 的 model runner（本地材料，未纳入 Git：`experiments/runs/sglang-foundry-dep-b8eab/python/sglang/srt/model_executor/model_runner.py`）、KV pool（本地材料，未纳入 Git：`experiments/runs/sglang-foundry-dep-b8eab/python/sglang/srt/mem_cache/memory_pool.py`）、decode runner（本地材料，未纳入 Git：`experiments/runs/sglang-foundry-dep-b8eab/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py`）、buffers（本地材料，未纳入 Git：`experiments/runs/sglang-foundry-dep-b8eab/python/sglang/srt/model_executor/runner_utils/buffers.py`）、shared output（本地材料，未纳入 Git：`experiments/runs/sglang-foundry-dep-b8eab/python/sglang/srt/model_executor/graph_shared_output.py`）；上阶段[只读合同](../2026-11-30-s1-graph63-live-bridge/framework-report.md)。真实 `DecodeCudaGraphRunner.__init__` 在 graph state、static buffers、registry 建成后才执行 `with model_capture_mode(): self.capture()`；该时序提示拆分点，尚不是现成的无 capture API。FlashInfer 的 `init_forward_metadata_out_graph(..., in_capture=True)` 先做真实 indices update/plan，再安装依赖 `_cached_module` 的 `fast_decode_plan`；独立 plan 可行性未验证。
- 计划复评：CPU 合同支持继续，但本适配器只覆盖当前 tensor 的一小段。下一步由 Framework 明确无完整 capture 的静态 buffers + 本 bucket FlashInfer plan 准备入口和真正 owner pin/epoch；由 Reviewer 独立检查上层 pin 是否覆盖 model update、KV resize、decode recapture 和 output owner；然后由唯一实验负责人写固定版本/正确性/捕获文件访问观测的 GPU smoke，预约后验证这一准备路径与完整输出。若 plan 或图内临时值只能由目标完整 capture 取得，停止该接缝改显式 provider 或受控局部 lowering。
- 独立核验：本报告仅自测；请 Reviewer 核对源码路径、pin/epoch 契约与生产接线。替代解释是 CPU fake 符合协议而真实 SGLang 仍没有可在无 capture 下交付这些 owner 的生命周期点；测试通过不排除这一点。
- 契约影响：请主 Agent 将“已准备 owner + 外部真实 pin + 385 名与 64 KV 固定 gate；无 capture 资源准备未实现；output backing 与 Python tensor 生命周期”写入下一阶段接口决策。新增适配器不是通用 Framework API。
- 风险、失败尝试与已排除原因：本轮无失败重试。固定 NHD/BF16/无 pending layer transfer 是有意收窄；其他 KV layout 或运行态换代须拒绝并另订契约。CPU pin 回调可被 fake 声明，不能据此推断真实进程排他或 CUDA readiness。
- 未完成 / 阻塞：真实 fork 的 pin/epoch 与无完整 capture 静态资源准备尚无实现；需主 Agent 后续安排 Framework 集成及 GPU smoke。不阻塞本 CPU 切片交付。
- 资源清理：未启动 GPU、SSH、预约或外部进程；无本任务临时文件。
